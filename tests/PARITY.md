# MuJoCo 4.1 port: parity with mujoco-py 2.1

The goldens in `tests/golden/` were recorded with the original code (commit `f6f1c2e`)
on mujoco-py 2.1.2.14 / MuJoCo 2.1.0. The reference reproduces all of them bit for bit.
The port (this branch, `mujoco` 4.1.0) is compared with the tolerances in
`fbc_testlib/tolerances.py`. Each category's default is the target set before porting,
and the overrides there are the residuals measured below (about 2x, rounded up).

Run `python tests/parity_report.py --keys` under either interpreter for the live numbers.

## Physics modes

Each simulation runs in one of three physics modes. The environment variable
`FBC_PHYSICS` sets the default, and `MjSim(model, physics=...)` sets it per simulation:

| Mode | What it restores of MuJoCo 2.1 | env.step, 1/3/5 blocks |
|---|---|---|
| `native` (default) | nothing: plain MuJoCo 4.1 | 0.70 / 0.94 / 1.19 ms |
| `standard` | everything in the table below except the box-box collider | 2.09 / 2.35 / 2.65 ms |
| `exact` | everything in the table below | 4.44 / 6.88 / 9.14 ms |

mujoco-py 2.1 takes 1.08 / 1.52 / 2.04 ms. `FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1`, the
switch these modes replace, still selects `exact` (with a deprecation warning). The test
suite runs in the mode `FBC_PHYSICS` selects. Each mode has its own expected failures,
listed in the sections below, and `exact` has none.

## What `standard` and `exact` do to behave like 2.1

| 2.1 behaviour | Later MuJoCo | Port |
|---|---|---|
| A joint with `range` is unlimited unless `limited="true"` | `autolimits`: a range makes it limited | `limited="false"` in the `robot0:fetch` joint default (`shared.xml`) |
| Headlight on, shadow map 1024 | headlight `auto`, shadow map 4096 | set explicitly in `shared.xml` |
| Convex pairs without a dedicated collider (meshes, cylinder-box) go through libccd, one contact per pair | native convex collider, with extra contacts around the first (`multiccd`) | `MjSim` sets `mjDSBL_NATIVECCD` and `mjDSBL_MULTICCD` on its model. The flags live in the model, so a model serves either `native` or the 2.1 modes: giving it to the other raises "load the model again" |
| Weld `eq_data` = relpos(3), relquat(4) | anchor(3), relpos(3), relquat(4), torquescale, flags | `mujoco_compat.set_weld_relpose` writes the new layout |
| Weld rows regularised with the body's translational `invweight0` in all 6 directions | rotational rows use the rotational weight (about 16x softer here) | `mujoco21_constraints.restore_weld_rows` rebuilds the rotational rows |
| Weld reference acceleration `-B*vel - K*imp*pos` | extra velocity-dependent (Coriolis-like) term | rows rebuilt between `mj_step1` and `mj_step2` (`mujoco_compat.mj_step` / `mj_forward`) |
| A contact's margin is the larger of the two geoms' margins (gap likewise); the collider gets the margin alone | the sum, and the collider gets margins plus gaps | `mujoco21_constraints.restore_contacts` collides such pairs again with 2.1's margin. The robot's links have margin 1e-3: their self-contacts started at 2 mm instead of 1 mm, and since libccd grows both shapes by half the margin, contact points moved by up to 0.15 mm |
| Box-box contacts from 2.1's `mjc_BoxBox`: face contacts at **half** their depth (fixed in 3.4.0), repeated corners when faces coincide, an extra point at the larger box's far corner in some poses, other edge-edge points | full depth, other point sets | only in `exact`: `mujoco21_boxbox` is a transcription of 2.1's collider (the 2.2.0 source, identical), and `restore_contacts` replaces 4.1's box-box contacts with its output and rebuilds the constraint rows |
| The solver read `efc_R` / `efc_D` directly | it works on per-island copies of `efc_R` / `efc_D`, gathered before the rows can be patched | the patched rows are gathered again |
| `mj_forward` sets `qacc_warmstart = qacc` | does not | `mujoco_compat.mj_forward` copies it |
| `ctrl` clamped in place to `ctrlrange`, `mocap_quat` normalised in place | both done on internal copies | `mujoco_compat.mj_step` / `mj_forward` update the arrays first |
| mujoco-py API: `sim.model/data` accessors, name errors, views vs copies, `MujocoException` after the substeps on the first occurrence of a warning, `get/set_state`, offscreen `render` with depth and segmentation, `TextureModder.rand_noise` / `set_noise` with `upload_texture` | — | `mujoco_compat` (sources: mujoco-py's `mjsim.pyx`, `generated/wrappers.pxi`, `mjrendercontext.pyx`, `modder.py`) |

The weld fixes together make a free-space physics step identical to 2.1. With contacts
disabled, one `mj_step` from 80 recorded states differs by at most 2.4e-10 in `qacc` and
1e-8 in `qpos` (quaternion normalisation). Before the fixes the difference was 28 in
`qacc`. The transcribed box-box collider gives the same contacts as 2.1 bit for bit
(count, depth, position and frame) for all 1749 box pairs met while settling, in the
recorded states, under the scripted controllers and under random actions, 129 of them
through the edge-edge path. `tests/test_collision.py` checks 29 such configurations
against 2.1 to 1e-12.

## Residual differences (no setting in MuJoCo 4.1 restores them)

1. **Plane-mesh contacts.** MuJoCo 4.x rewrote the plane-mesh collider. 2.1 caps a
   plane-mesh pair at 3 contacts, and 4.1 generates 4 for the floor against
   `robot0:base_link`. The base is held by joint damping of 1e11, but its contact forces
   still reach the arm through the mass matrix. After construction, arm joints differ by
   up to 2e-4 rad, and the gripper start position and the goals by 2e-5 m. With the
   floor's collisions disabled in both versions, construction agrees to 3e-7 rad.
2. **Solver internals.** `qacc` and `qacc_warmstart` react strongly to the contact
   differences above. They are compared with wide tolerances, and positions and outcomes
   are compared tightly.
3. **Mesh processing.** Mesh-derived geom sizes and bounding boxes differ by up to 3e-8
   (float32 vertex processing). The `user="..."` values in `robot.xml` are dropped by 2.1
   and kept by 4.1 (`nuser_geom`, `nuser_actuator`). They are unused. The raw
   `exclude_signature` changed from 1-based to 0-based body ids, so the tests compare
   decoded pairs.
4. **Rendering.** RGB differs by 0.12/255 on average. Depth differs by 1.5e-7.
   Segmentation differs only at object boundaries, within one pixel (sub-pixel
   rasterisation).

## Measured parity (worst case over all probes)

Measured in `exact` physics (`FBC_PHYSICS=exact`), the closest the port gets to 2.1.
`standard` and the default, `native`, are described in the next sections.

| Category | What | Target | Measured on 4.1 | Status |
|---|---|---|---|---|
| pure | registration, XML text, rewards, goal sampling, rotations | exact | exact | met |
| model | compiled model fields | 1e-9 | 1e-9, mesh-derived 3e-8 | met (mesh: documented) |
| kinematics | poses, Jacobians, mass matrix, bias forces, accessors | 1e-9 | 6e-14 | met |
| init | state after construction / reset | 1e-6 | qpos 2.1e-4, goal and gripper 2.2e-5, obs 6.3e-5; `height_offset` 4.7e-8 | missed: residual 1 |
| step | one `mj_step` from 80 recorded states | 1e-6 | qpos 5.0e-6, qvel 2.5e-3, contact depth 1.5e-8 (contact-free: 1e-8) | missed: residual 1 |
| env_step | one `env.step` (20 substeps) | 1e-5 | qpos 5.3e-4, achieved goal 1.6e-4, observation 2.1e-3, block orientation (as matrix) 2.3e-4 | missed: residual 1 |
| rollout | open-loop, free space (23–36 steps) | 1e-3 | achieved goal 4.0e-4, qpos 1.0e-3 | met for observations |
| rollout_contact | open-loop with contacts | 1e-3 | achieved goal 2.1e-4, qpos 3.3e-4, observation 1.2e-2 | met for positions |
| task | scripted stacking, 10 cases | same outcome | 10 of 10 same (success at the same step, blocks within 0.3 mm) | met |
| collision | box-box contacts, 29 configurations | 1e-12 | 3e-16 | met |
| render | images, depth, segmentation | mean ≤ 3/255 | 0.12/255; segmentation edges only | met |
| api | mujoco-py API semantics | exact | exact; physics values 3.3e-4 | met for API |

The `step`, `env_step` and `rollout_contact` tolerances also cover `standard` physics,
so they are wider than these numbers.

Block orientations appear in observations as Euler angles, which jump by up to 2π
between nearly equal rotations. The env-step and rollout tests compare them as rotation
matrices and the rest of the observation as is.

## `standard` physics

Box-box contacts come from MuJoCo 4.1's own collider, so blocks rest at the correct
contact depth instead of 2.1's doubled one, a few tenths of a millimetre higher.
Everything else above still applies. 13 more probes then differ beyond their
tolerances. They are expected failures in that mode (`MODE_DIFFERENCES["standard"]` in
`tests/fbc_testlib/tolerances.py`, one measured explanation each):

| Probe | Differs from 2.1 by [tolerance] |
|---|---|
| `init_n1`, `init_n2`, `init_n3`, `init_n5` | `height_offset`, sampled goals and reset observation: 1.9e-4, 2.6e-4, 3.3e-4, 4.4e-4 m [1.5e-4]; settled `qpos` (3 and 5 blocks): 9.2e-4, 2.1e-3 [5e-4] |
| `collision_boxbox` | contact sets: counts by up to 5, depth by up to half of it [1e-12] |
| `step_raw_stack2`, `step_raw_stack3` | contact depth 1.5e-2, 1.1e-3 [1e-6]; after one physics step `qacc` 334, 214 [4], `qvel` 0.65, 0.42 [6e-3] and `qpos` 4.9e-4, 2.9e-4 [1.5e-5] |
| `step_raw_random3` | contact depth 3.1e-4 [1e-6]; `qpos` and `qvel` still within tolerance |
| `step_env_stack2` | achieved goal after one env step 2.9e-3 m [2.5e-3] |
| `rollout_table_press` | after 22 steps: `qpos` 2.9e-3 [1e-3], achieved goal 1.7e-3 m [1e-3], `qvel` 7.2e-3 [6e-3] |
| `rollout_random` | after 40 steps: `qpos` 6.5e-3 [1e-3], observation 3.8e-2 [2.5e-2], block orientation 2.2e-2 [1e-2] |
| `task_n3_tower_s2`, `task_n3_multi_s2` | still solved, but at step 261 and 240 instead of 228 and 224 [5 steps] |

The other stacking tasks finish within 5 steps of 2.1, with blocks within 0.4 mm.

## `native` physics (the default)

Plain MuJoCo 4.1: none of the table above is restored, apart from the scene settings in
`shared.xml` (joint limits, headlight, shadow map) and the weld layout written by
`set_weld_relpose`, which are not physics emulation. 27 probes differ beyond their
tolerances (`MODE_DIFFERENCES["native"]`):

| Probe | Differs from 2.1 by [tolerance] |
|---|---|
| `init_n1`, `init_n2`, `init_n3`, `init_n5` | arm joints settle 9.9e-4 apart [5e-4] under 4.1's weld; blocks rest higher, so goals and observation by 1.9e-4 to 4.4e-4 m [1.5e-4] |
| `collision_boxbox` | contact sets: counts by up to 5 (4.1's collider and summed margins) |
| `step_raw_stack2`, `step_raw_stack3`, `step_raw_random3` | contact depth 1.5e-2, 1.1e-3, 3.1e-4 [1e-6]; after one physics step `qacc` 396, 286, 23 [4], `qvel` 0.67, 0.49, 4.5e-2 [6e-3], `qpos` 1.3e-3, 9.8e-4, 9.0e-5 [1.5e-5] |
| `step_env_stack2`, `step_env_stack3`, `step_env_random3` | after one env step `qpos` 4.4e-2, 3.6e-2, 3.6e-2 [2e-2]; achieved goal 6.3e-3, 4.2e-3 m [2.5e-3] |
| `rollout_zero`, `rollout_axes`, `rollout_gripper`, `rollout_out_of_range` | the gripper follows its mocap target differently under 4.1's weld: it ends 1.1e-3, 1.5e-2, –, 7.9e-3 m from 2.1's [1e-3] (`qpos` 4.2e-3, 6.4e-2, 3.7e-3, 1.2e-2 [2e-3]) |
| `rollout_table_press`, `rollout_random` | `qpos` 3.1e-2, 9.4e-2 [1e-3]; observation (random) 8.0e-2 [2.5e-2] |
| `task_n2_tower_s0`, `task_n3_tower_s2`, `task_n4_tower_s0` | still solved, but at step 150, 235 and 361 instead of 135, 228 and 354 [5 steps] |
| `api_sim_state`, `api_other_envs` | stepping on from a restored state: `qpos` 1.3e-2, `qvel` 0.19 [5e-4]; FetchSlide's gripper starts 1.4e-2 m further along x [7e-3] |
| `api_reset_carries_over`, `api_forward_step_side_effects` | `ctrl` and `mocap_quat` read back as written (2.1 clipped and normalised them in place), `forward()` leaves `qacc_warmstart` alone |
| `render_env_n3_reset`, `render_env_n2_moved`, `render_sim_n3` | images match; the state alongside differs as above, depth by 2.6e-2 [1e-3] |

The env writes the gripper's target quaternion as (1, 0, 1, 0), so every recorded
`mocap_quat` reads back unnormalised in `native` (MuJoCo normalises it internally; the
motion is the same). All 10 scripted stacking tasks still succeed.

## Pinned output

The probes that differ from 2.1 in `standard` and in `native` are also pinned to the
port's own output in that mode (`tests/golden/port_standard`, `tests/golden/port_native`,
recorded with `FBC_PHYSICS=<mode> python tests/record_goldens.py --pin`;
`test_pinned.py`, tolerance 1e-6, images ±2 levels as GPU rasterisation varies from run
to run). The suite compares only the pins of the mode it runs in, so any change to that
mode's behaviour is caught.

The pins hold for the machine and MuJoCo build that recorded them (apollinaris,
`mujoco` 4.1.0). Long contact runs such as the stacking tasks amplify last-bit
floating-point differences, so another CPU or MuJoCo build may fail them although
nothing in this package changed. After confirming that, re-record them there.

## Speed

Per `env.step` (20 physics steps), 1/3/5 blocks, random actions, on apollinaris (AMD
Ryzen 5 4600H), median of three rounds that ran the four engines in turn:

- mujoco-py 2.1: 1.08 / 1.52 / 2.04 ms.
- `native`: 0.70 / 0.94 / 1.19 ms, 1.5-1.7x faster than mujoco-py 2.1. MuJoCo 4.1's own
  physics steps take about two thirds of that (30-40 µs each in these episodes,
  whichever convex collider is used); the rest is the environment's Python code and the
  mujoco-py API layer it calls.
- `standard`: 2.09 / 2.35 / 2.65 ms. The weld rows, contact margins and input updates are
  restored in Python on every physics step.
- `exact`: 4.44 / 6.88 / 9.14 ms. 2.1's box-box collider also runs in Python on every
  physics step; its cost grows with the number of touching box pairs.

Absolute times depend on the machine's state: in one of the rounds every `native`
measurement was about 1.5x slower, close to what an earlier measurement gave for all three
modes. Times measured side by side compare reliably.
