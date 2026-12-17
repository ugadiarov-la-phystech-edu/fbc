"""Comparison policy per probe category.

The reference must reproduce its own goldens bit for bit, which proves they are
deterministic. The port is compared with the tolerances below: the default of each
category is the target set before porting; overrides are the residual measured on
MuJoCo 4.1 (roughly 2x, rounded up) for quantities that cannot meet it. Every
override is explained in tests/PARITY.md.
"""
from fbc_testlib import backend
from fbc_testlib.goldens import EXACT, Policy, Tol

# Contacts differ where MuJoCo 4.1's plane-mesh collider generates other points than
# 2.1's (4 instead of 3 for the floor under the robot's base). Solver internals (qacc,
# qacc_warmstart) react to that much more strongly than positions.
_CONTACT_COUNTS = (("*/ncon", Tol(atol=2)), ("*/contacts/count", Tol(atol=2)))

PORT_POLICIES = {
    "pure": Policy(EXACT),
    # Mesh-derived numbers go through float32 vertex processing that changed after 2.1.
    "model": Policy(Tol(atol=1e-9, rtol=1e-9), overrides=(
        ("mesh_aabb/*", Tol(atol=1e-7)), ("mesh_geom_size", Tol(atol=1e-6)),
        ("vis/stat/*", Tol(atol=1e-7, rtol=1e-7)))),
    "kinematics": Policy(Tol(atol=1e-9, rtol=1e-7)),
    # box-box contacts: the emulation transcribes 2.1's collider, so only round-off remains
    "collision": Policy(Tol(atol=1e-12)),
    "init": Policy(Tol(atol=1e-6), overrides=(
        ("*qacc_warmstart", Tol(atol=2.0)),
        ("*qpos", Tol(atol=5e-4)),
        ("*qvel", Tol(atol=6e-3)),
        ("*height_offset", Tol(atol=1.5e-4)), ("*initial_gripper_xpos", Tol(atol=1.5e-4)),
        ("reset*/goal", Tol(atol=1.5e-4)), ("reset*/obs/*", Tol(atol=1.5e-4)))),
    "step": Policy(Tol(atol=1e-6), overrides=_CONTACT_COUNTS + (
        ("*/qacc", Tol(atol=4.0)),
        ("*/qpos", Tol(atol=1.5e-5)),
        ("*/qvel", Tol(atol=6e-3)))),
    "env_step": Policy(Tol(atol=1e-5), overrides=(
        ("*/qacc_warmstart", Tol(atol=300.0)),
        ("*/qpos", Tol(atol=2e-2)),
        ("*/qvel", Tol(atol=1.5)),
        ("*/obs/achieved_goal", Tol(atol=2.5e-3)),
        # observation: block orientations are compared as rotation matrices
        ("*/obs/observation", Tol(atol=6e-2)),
        ("*/obs/observation_block_rotmat", Tol(atol=3e-2)))),
    "rollout": Policy(Tol(atol=1e-3), overrides=(
        ("final_state/qacc_warmstart", Tol(atol=0.5)),
        ("final_state/qpos", Tol(atol=2e-3)),
        ("final_state/qvel", Tol(atol=5e-3)))),
    "rollout_contact": Policy(Tol(atol=1e-3), overrides=(
        ("final_state/qacc_warmstart", Tol(atol=0.5)),
        ("final_state/qvel", Tol(atol=6e-3)),
        ("observation", Tol(atol=2.5e-2)),
        ("observation_block_rotmat", Tol(atol=1e-2)))),
    "task": Policy(Tol(atol=5e-3)),     # compare_task applies its own outcome tolerances
    # compare_render applies its own image tolerances; these are for the state after rendering
    "render": Policy(Tol(atol=1e-4), overrides=(
        ("full_state_after/qacc_warmstart", Tol(atol=2.0)),
        ("full_state_after/qpos", Tol(atol=5e-4)),
        ("full_state_after/qvel", Tol(atol=5e-3)))),
    "api": Policy(EXACT, overrides=(
        # FetchSlide starts with the fingers pressed into the table (box-box contacts):
        # 3.3e-4 with the box-box emulation, 3.3e-3 without.
        ("slide/phys/*", Tol(atol=7e-3)),
        ("*phys/*", Tol(atol=5e-4)))),
}

# Probes whose 2.1 outcome the port does not reproduce, with the reason. Their tests
# are expected to fail on the port (strict: an unexpected pass fails too).
KNOWN_PORT_DIFFERENCES = {}

# Further differences per physics mode (FBC_PHYSICS); "exact" has none.
#
# standard: MuJoCo 2.1's box-box collider reported half the depth of face-to-face
# contacts, so its blocks sank twice as deep into the table and into each other, and it
# made other contact points. With MuJoCo 4.1's collider they rest at the correct depth, a
# few tenths of a millimetre higher, and contacts push back harder. The numbers are the
# measured deviations (tolerances in brackets).
_STANDARD = {
    "init_n1": "the block rests 0.19 mm higher, so height_offset, the sampled "
               "goals and the reset observation differ by 1.9e-4 m [1.5e-4]",
    "init_n2": "the blocks rest 0.26 mm higher, so height_offset, the sampled "
               "goals and the reset observation differ by 2.6e-4 m [1.5e-4]",
    "init_n3": "the blocks rest 0.33 mm higher, so height_offset, goals and the "
               "reset observation differ by 3.3e-4 m [1.5e-4] and the settled qpos by 9.2e-4 [5e-4]",
    "init_n5": "the blocks rest 0.44 mm higher, so height_offset, goals and the "
               "reset observation differ by 4.4e-4 m [1.5e-4] and the settled qpos by 2.1e-3 [5e-4]",
    "step_raw_stack2": "in states from a scripted 2-block stack the contact depths "
                       "differ (min_dist by 1.5e-2 [1e-6]), so one physics step changes qacc by "
                       "334 [4], qvel by 0.65 [6e-3] and qpos by 4.9e-4 [1.5e-5]",
    "step_raw_stack3": "in states from a scripted 3-block stack the contact depths "
                       "differ (min_dist by 1.1e-3 [1e-6]), so one physics step changes qacc by "
                       "214 [4], qvel by 0.42 [6e-3] and qpos by 2.9e-4 [1.5e-5]",
    "step_raw_random3": "blocks resting on the table report their full contact depth "
                        "(min_dist differs by 3.1e-4 [1e-6]); qpos and qvel still match",
    "step_env_stack2": "one env step from 2-block stacking states moves the blocks "
                       "differently: achieved goal differs by 2.9e-3 m [2.5e-3]",
    "rollout_table_press": "pressing the gripper on a block on the table for 22 "
                           "steps: qpos differs by 2.9e-3 [1e-3], achieved goal by 1.7e-3 m and "
                           "the mocap target by 1.3e-3 m [1e-3], qvel by 7.2e-3 [6e-3]",
    "rollout_random": "40 random actions with contacts: qpos differs by 6.5e-3 "
                      "[1e-3], the observation by 3.8e-2 [2.5e-2] and block orientations (as "
                      "matrices) by 2.2e-2 [1e-2]",
    "task_n3_tower_s2": "the scripted controller still builds the tower, but at "
                        "step 261 instead of 228 [5 steps], so rewards agree on 82% of steps [95%]",
    "task_n3_multi_s2": "the scripted controller still completes the task, but at "
                        "step 240 instead of 224 [5 steps], so rewards agree on 89% of steps [95%]",
    "collision_boxbox": "MuJoCo 4.1's own box-box collider: full depth, no repeated "
                        "corners, other edge-edge points (counts differ by up to 5)",
}

# native: plain MuJoCo 4.1. Beyond the box-box contacts of "standard", the weld that
# holds the gripper to its mocap target pulls differently, contact margins add up instead
# of taking the larger one, convex pairs get several contacts, and ctrl / mocap_quat /
# qacc_warmstart keep what the program wrote (2.1 clipped ctrl, normalised mocap_quat and
# copied qacc into the warm start in place). The env writes the gripper's quaternion as
# (1, 0, 1, 0), so mocap_quat reads back unnormalised (2.9e-1 from 2.1's) everywhere.
_NATIVE = {
    "init_n1": "the arm settles under its weld 9.9e-4 from 2.1's joint angles [5e-4] and the "
               "block rests 0.19 mm higher (height_offset, goals and observation differ by "
               "1.9e-4 m [1.5e-4]); mocap_quat reads back unnormalised",
    "init_n2": "the arm settles 9.9e-4 from 2.1's joint angles [5e-4] and the blocks rest "
               "0.26 mm higher (2.6e-4 m [1.5e-4]); mocap_quat reads back unnormalised",
    "init_n3": "the arm settles 9.9e-4 from 2.1's joint angles [5e-4] and the blocks rest "
               "higher (goals and observation differ by up to 3.3e-4 m [1.5e-4]); mocap_quat "
               "reads back unnormalised",
    "init_n5": "the arm settles 9.9e-4 from 2.1's joint angles [5e-4] and the blocks rest "
               "higher (goals and observation differ by up to 4.4e-4 m [1.5e-4]); mocap_quat "
               "reads back unnormalised",
    "step_raw_stack2": "in states from a scripted 2-block stack the contacts differ (min_dist "
                       "by 1.5e-2 [1e-6], up to 7 more or fewer [2]), so one physics step changes "
                       "qacc by 396 [4], qvel by 0.67 [6e-3] and qpos by 1.3e-3 [1.5e-5]",
    "step_raw_stack3": "in states from a scripted 3-block stack the contacts differ (min_dist "
                       "by 1.1e-3 [1e-6], up to 8 more or fewer [2]), so one physics step changes "
                       "qacc by 286 [4], qvel by 0.49 [6e-3] and qpos by 9.8e-4 [1.5e-5]",
    "step_raw_random3": "blocks resting on the table report their full depth (min_dist differs "
                        "by 3.1e-4 [1e-6]) and the weld pulls differently: one physics step "
                        "changes qacc by 23 [4], qvel by 4.5e-2 [6e-3] and qpos by 9.0e-5 [1.5e-5]",
    "step_env_stack2": "one env step from 2-block stacking states moves the blocks differently "
                       "(achieved goal by 6.3e-3 m [2.5e-3], qpos by 4.4e-2 [2e-2]); ctrl and "
                       "mocap_quat read back as written",
    "step_env_stack3": "one env step from 3-block stacking states moves the blocks differently "
                       "(achieved goal by 4.2e-3 m [2.5e-3], qpos by 3.6e-2 [2e-2]); ctrl and "
                       "mocap_quat read back as written",
    "step_env_random3": "one env step from random states changes qpos by 3.6e-2 [2e-2]; ctrl "
                        "and mocap_quat read back as written",
    "rollout_zero": "with zero actions the gripper sags differently under its weld: qpos ends "
                    "4.2e-3 [2e-3] and the gripper 1.1e-3 m [1e-3] from 2.1's",
    "rollout_axes": "the gripper follows its mocap target differently along each axis and "
                    "ends 1.5e-2 m from 2.1's [1e-3] (qpos 6.4e-2 [2e-3])",
    "rollout_gripper": "the fingers close with the commanded ctrl unclipped in the state "
                       "(ctrl differs by 0.16 [1e-3]); qpos ends 3.7e-3 [2e-3] apart",
    "rollout_out_of_range": "out-of-range actions: ctrl reads back unclipped (0.95 [1e-3]) and "
                            "the gripper ends 7.9e-3 m from 2.1's [1e-3] (qvel 0.55 [5e-3])",
    "rollout_table_press": "pressing the gripper on a block on the table ends with the "
                           "gripper 5.0e-3 m [1e-3] and qpos 3.1e-2 [1e-3] from 2.1's",
    "rollout_random": "random actions knock a block elsewhere: final qpos differs by 9.4e-2 "
                      "[1e-3], the observation by 8.0e-2 [2.5e-2] and block orientations (as "
                      "matrices) by 0.13 [1e-2]",
    "task_n2_tower_s0": "the scripted controller still builds the tower, but at step 150 "
                        "instead of 135 [5 steps], the blocks end 9.0e-3 m from 2.1's [5e-3] and "
                        "rewards agree on 84% of steps [95%]",
    "task_n3_tower_s2": "the scripted controller still builds the tower, but at step 235 "
                        "instead of 228 [5 steps]",
    "task_n4_tower_s0": "the scripted controller still builds the tower, but at step 361 "
                        "instead of 354 [5 steps]",
    "collision_boxbox": "MuJoCo 4.1's own box-box collider and summed margins: full depth, no "
                        "repeated corners, other edge-edge points and more contacts within the "
                        "margin (counts differ by up to 5)",
    "api_sim_state": "a state restored with set_state steps on with 4.1's weld and contacts: "
                     "qpos 1.3e-2 and qvel 0.19 from 2.1's [5e-4]",
    "api_reset_carries_over": "ctrl, mocap_quat and qacc_warmstart read back as written, not "
                              "as 2.1 rewrote them (ctrl by 0.98, mocap_quat by 1.0 [5e-4])",
    "api_forward_step_side_effects": "forward() does not copy qacc into qacc_warmstart and "
                                     "step() does not normalise mocap_quat in place",
    "api_other_envs": "FetchSlide's gripper is driven to its start under 4.1's weld and starts "
                      "1.4e-2 m further along x [7e-3]; a puck rotation angle in the "
                      "observation (obs[13]) differs by 1.57",
    "render_env_n3_reset": "the rendered images match; the state alongside differs as in "
                           "init_n3 (qpos 9.9e-4 [5e-4], mocap_quat unnormalised)",
    "render_env_n2_moved": "the rendered images match; after moving the gripper the state "
                           "differs (qpos 1.8e-2 [5e-4], mocap_pos 2.5e-3 [1e-4])",
    "render_sim_n3": "the blocks rest at 4.1's depth, so the depth image differs by 2.6e-2 "
                     "[1e-3]; the colour image matches",
}

MODE_DIFFERENCES = {"standard": _STANDARD, "native": _NATIVE}
_MODE_REASONS = {"standard": "2.1's box-box contacts are not emulated: ",
                 "native": "plain MuJoCo 4.1, no 2.1 emulation: "}


# The same probes, pinned to the port's own output in that mode (tests/golden/port_<mode>,
# recorded by ``FBC_PHYSICS=<mode> record_goldens.py --pin``). The port is deterministic,
# so on the recording machine (apollinaris, mujoco 4.1.0) the output matches bit for bit;
# the smallest change another mode makes is 1.7e-2. On another CPU or MuJoCo build long
# contact runs may drift further than this tolerance: re-record there (see tests/PARITY.md).
# Images are rasterised by the GPU, which rounds some pixels differently from run to run:
# they may differ by 2 levels, as 2.1's own renders do (probes_render.REF_RGB_MAX).
PINNED = Policy(Tol(atol=1e-6, rtol=1e-6), overrides=(
    ("*rgb*", Tol(atol=2)), ("*image_observation*", Tol(atol=2))))


def mode_differences():
    """Probes that differ from 2.1 in the physics mode of this run, with the reason."""
    return MODE_DIFFERENCES.get(backend.PHYSICS, {})


def known_difference(name):
    """Why probe ``name`` is expected to differ from 2.1 in this run, or None."""
    if backend.IS_REFERENCE:
        return None
    if name in KNOWN_PORT_DIFFERENCES:
        return KNOWN_PORT_DIFFERENCES[name]
    if name in mode_differences():
        return _MODE_REASONS[backend.PHYSICS] + mode_differences()[name]
    return None


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
