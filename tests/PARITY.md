# MuJoCo 4.1 port: parity with mujoco-py 2.1

The goldens in `tests/golden/` were recorded with the original code (commit `f6f1c2e`)
on mujoco-py 2.1.2.14 / MuJoCo 2.1.0. The reference reproduces all of them bit for bit.
The port (this branch, `mujoco` 4.1.0) is compared with the tolerances in
`fbc_testlib/tolerances.py`. Each category's default is the target set before porting,
and the overrides there are the residuals measured below (about 2x, rounded up).

Run `python tests/parity_report.py --keys` under either interpreter for the live numbers.

## What the port does to behave like 2.1

| 2.1 behaviour | Later MuJoCo | Port |
|---|---|---|
| A joint with `range` is unlimited unless `limited="true"` | `autolimits`: a range makes it limited | `limited="false"` in the `robot0:fetch` joint default (`shared.xml`) |
| Headlight on, shadow map 1024 | headlight `auto`, shadow map 4096 | set explicitly in `shared.xml` |
| Weld `eq_data` = relpos(3), relquat(4) | anchor(3), relpos(3), relquat(4), torquescale, flags | `mujoco_compat.set_weld_relpose` writes the new layout |
| Weld rows regularised with the body's translational `invweight0` in all 6 directions | rotational rows use the rotational weight (about 16x softer here) | `mujoco21_constraints.restore_weld_rows` rebuilds the rotational rows |
| Weld reference acceleration `-B*vel - K*imp*pos` | extra velocity-dependent (Coriolis-like) term | rows rebuilt between `mj_step1` and `mj_step2` (`mujoco_compat.mj_step` / `mj_forward`) |
| Box-box face contacts report **half** their depth (a 2.1 bug, fixed in 3.4.0) | full depth | `mujoco21_constraints.restore_boxbox_depth` re-runs 2.1's separating-axis choice and rebuilds those rows |
| The solver read `efc_R` / `efc_D` directly | it works on per-island copies of `efc_R` / `efc_D`, gathered before the rows can be patched | the patched rows are gathered again |
| `mj_forward` sets `qacc_warmstart = qacc` | does not | `mujoco_compat.mj_forward` copies it |
| `ctrl` clamped in place to `ctrlrange`, `mocap_quat` normalised in place | both done on internal copies | `mujoco_compat.mj_step` / `mj_forward` update the arrays first |
| mujoco-py API: `sim.model/data` accessors, name errors, views vs copies, `MujocoException` after the substeps on the first occurrence of a warning, `get/set_state`, offscreen `render` with depth and segmentation | — | `mujoco_compat` (sources: mujoco-py's `mjsim.pyx`, `generated/wrappers.pxi`, `mjrendercontext.pyx`) |

The weld fixes together make a free-space physics step identical to 2.1. With contacts
disabled, one `mj_step` from 80 recorded states differs by at most 2.4e-10 in `qacc` and
1e-8 in `qpos` (quaternion normalisation). Before the fixes the difference was 28 in
`qacc`. With box-box depth restored, every touching box pair has the same contact depth in both
versions (ratio 1.000 for all 229 pair observations in those 80 states).

## Residual differences (no setting in MuJoCo 4.1 restores them)

1. **Plane-mesh contacts.** MuJoCo 4.x rewrote the plane-mesh collider. 2.1 caps a
   plane-mesh pair at 3 contacts, and 4.1 generates 4 for the floor against
   `robot0:base_link`. The base is held by joint damping of 1e11, but its contact forces
   still reach the arm through the mass matrix. After construction, arm joints differ by
   up to 2e-4 rad, and the gripper start position and the goals by 2e-5 m. With the
   floor's collisions disabled in both versions, construction agrees to 3e-7 rad.
2. **Box-box edge-edge contacts.** When 2.1 chose an edge-edge separating axis (typically
   a finger touching a block at an angle), its points differed from 4.1's, for example 3
   points instead of 4. These are grasp contacts, so grasp dynamics differ slightly:
   `qpos` after one env step from a grasp state differs by up to 1e-2. The median is
   3e-5 to 3e-3 depending on the scenario.
3. **Cylinders (FetchSlide only).** 2.1's generic convex collider tips the puck over
   while it settles. In 4.1 it rests flat, so the puck's observed pose differs by up to
   1.57 rad.
4. **Solver internals.** `qacc` and `qacc_warmstart` react strongly to the contact
   differences above. They are compared with wide tolerances, and positions and outcomes
   are compared tightly.
5. **Mesh processing.** Mesh-derived geom sizes and bounding boxes differ by up to 3e-8
   (float32 vertex processing). The `user="..."` values in `robot.xml` are dropped by 2.1
   and kept by 4.1 (`nuser_geom`, `nuser_actuator`). They are unused. The raw
   `exclude_signature` changed from 1-based to 0-based body ids, so the tests compare
   decoded pairs.
6. **Rendering.** RGB differs by 0.12/255 on average. Depth differs by 1.5e-7.
   Segmentation differs only at object boundaries, within one pixel (sub-pixel
   rasterisation).

## Measured parity (worst case over all probes)

| Category | What | Target | Measured on 4.1 | Status |
|---|---|---|---|---|
| pure | registration, XML text, rewards, goal sampling, rotations | exact | exact | met |
| model | compiled model fields | 1e-9 | 1e-9, mesh-derived 3e-8 | met (mesh: documented) |
| kinematics | poses, Jacobians, mass matrix, bias forces, accessors | 1e-9 | 6e-14 | met |
| init | state after construction / reset | 1e-6 | qpos 2.1e-4, goal and gripper 2.2e-5, obs 6.2e-5 | missed: residual 1 |
| step | one `mj_step` from 80 recorded states | 1e-6 | qpos 2.8e-4, qvel 0.14 (contact-free: 1e-8) | missed: residuals 1, 2 |
| env_step | one `env.step` (20 substeps) | 1e-5 | qpos 1.0e-2, achieved goal 1.2e-3, observation 3.0e-2, block orientation (as matrix) 1.6e-2 | missed: residual 2 |
| rollout | open-loop, free space (23–36 steps) | 1e-3 | achieved goal 4.0e-4, qpos 1.0e-3 | met for observations |
| rollout_contact | open-loop with contacts | 1e-3 | achieved goal 2.1e-4, qpos 3.3e-4, observation 1.2e-2 | met for positions; velocities: residual 2 |
| task | scripted stacking, 10 cases | same outcome | 9 of 10 same (success step within 5, blocks within 5 mm) | `n4_tower_s0` differs |
| render | images, depth, segmentation | mean ≤ 3/255 | 0.12/255; segmentation edges only | met |
| api | mujoco-py API semantics | exact | exact; physics values 2.3e-4; FetchSlide puck 1.57 | met for API |

Block orientations appear in observations as Euler angles, which jump by up to 2π
between nearly equal rotations. The env-step and rollout tests compare them as rotation
matrices and the rest of the observation as is.

`task_n4_tower_s0` is a marginal case. 2.1 completes the tower at step 354 of its 380-step
budget, and the port runs out of steps. It is a strict expected failure
(`KNOWN_PORT_DIFFERENCES`), so the suite reports it if it ever starts to match.

## Speed

Per `env.step` (20 physics steps), 1/3/5 blocks:

- mujoco-py 2.1: 1.1 / 1.6 / 2.1 ms.
- Port: 4.7 / 5.9 / 7.1 ms.
- Port with `mujoco_compat.EMULATE_MUJOCO21_BOXBOX_DEPTH = False`: 2.1 / 2.3 / 2.4 ms.

The box-box emulation runs in Python on every physics step, which is where the time goes.
Turning it off keeps everything else and costs the box-box part of the parity: blocks
then rest at the geometrically correct depth instead of 2.1's.
