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

MODE_DIFFERENCES = {"standard": _STANDARD}
_MODE_REASONS = {"standard": "2.1's box-box contacts are not emulated: "}


# The same probes, pinned to the port's own output in that mode (tests/golden/port_<mode>,
# recorded by ``FBC_PHYSICS=<mode> record_goldens.py --pin``). The port is deterministic,
# so on the recording machine (apollinaris, mujoco 4.1.0) the output matches bit for bit;
# the smallest change another mode makes is 1.7e-2. On another CPU or MuJoCo build long
# contact runs may drift further than this tolerance: re-record there (see tests/PARITY.md).
PINNED = Policy(Tol(atol=1e-6, rtol=1e-6))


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
