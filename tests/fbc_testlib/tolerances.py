"""Comparison policy per probe category.

The reference must reproduce its own goldens bit for bit, which proves they are
deterministic. The port is compared with the tolerances below: the default of each
category is the target set before porting; overrides are the residual measured on
MuJoCo 4.1 (roughly 2x, rounded up) for quantities that cannot meet it. Every
override is explained in tests/PARITY.md.
"""
from fbc_testlib import backend
from fbc_testlib.goldens import EXACT, Policy, Tol

# Contacts differ where MuJoCo 4.1's colliders generate other points than 2.1's
# (plane-mesh: 4 points instead of 3; box-box edge-edge contacts). Solver internals
# (qacc, qacc_warmstart) react to that much more strongly than positions.
_CONTACT_COUNTS = (("*/ncon", Tol(atol=10)), ("*/contacts/count", Tol(atol=4)))

PORT_POLICIES = {
    "pure": Policy(EXACT),
    # Mesh-derived numbers go through float32 vertex processing that changed after 2.1.
    "model": Policy(Tol(atol=1e-9, rtol=1e-9), overrides=(
        ("mesh_aabb/*", Tol(atol=1e-7)), ("mesh_geom_size", Tol(atol=1e-6)),
        ("vis/stat/*", Tol(atol=1e-7, rtol=1e-7)))),
    "kinematics": Policy(Tol(atol=1e-9, rtol=1e-7)),
    "init": Policy(Tol(atol=1e-6), overrides=(
        ("*qacc_warmstart", Tol(atol=2.0)),
        ("*qpos", Tol(atol=5e-4)),
        ("*qvel", Tol(atol=6e-3)),
        ("*height_offset", Tol(atol=1.5e-4)), ("*initial_gripper_xpos", Tol(atol=1.5e-4)),
        ("reset*/goal", Tol(atol=1.5e-4)), ("reset*/obs/*", Tol(atol=1.5e-4)))),
    "step": Policy(Tol(atol=1e-6), overrides=_CONTACT_COUNTS + (
        ("*/qacc", Tol(atol=200.0)),
        ("*/qpos", Tol(atol=5e-4)),
        ("*/qvel", Tol(atol=0.3)))),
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
        # FetchSlide: 2.1's cylinder collider tips the puck over while settling.
        ("slide/phys/*", Tol(atol=2.0)),
        ("*phys/*", Tol(atol=5e-4)))),
}

# Probes whose 2.1 outcome the port does not reproduce, with the reason. Their tests
# are expected to fail on the port (strict: an unexpected pass fails too).
KNOWN_PORT_DIFFERENCES = {
    "task_n4_tower_s0": "2.1 completes the tower at step 354 of 380; the port's grasp "
                        "contacts (box-box edge-edge points) differ and it runs out of steps",
}

# Further differences while mujoco_compat.EMULATE_MUJOCO21_BOXBOX_DEPTH is off (the
# default; FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1 turns it on). MuJoCo 2.1 reported half
# the depth of face-to-face box contacts, so its blocks sank twice as deep into the
# table and into each other. Without the emulation they rest at MuJoCo 4.1's correct
# depth, a few tenths of a millimetre higher, and contacts push back harder. The
# numbers are the measured deviations (tolerances in brackets).
_HALF_DEPTH = "2.1's half-depth box contacts are not emulated: "
BOXBOX_DEPTH_DIFFERENCES = {
    "init_n1": _HALF_DEPTH + "the block rests 0.19 mm higher, so height_offset, the sampled "
               "goals and the reset observation differ by 1.9e-4 m [1.5e-4]",
    "init_n2": _HALF_DEPTH + "the blocks rest 0.26 mm higher, so height_offset, the sampled "
               "goals and the reset observation differ by 2.6e-4 m [1.5e-4]",
    "init_n3": _HALF_DEPTH + "the blocks rest 0.33 mm higher, so height_offset, goals and the "
               "reset observation differ by 3.3e-4 m [1.5e-4] and the settled qpos by 9.2e-4 [5e-4]",
    "init_n5": _HALF_DEPTH + "the blocks rest 0.44 mm higher, so height_offset, goals and the "
               "reset observation differ by 4.4e-4 m [1.5e-4] and the settled qpos by 2.1e-3 [5e-4]",
    "step_raw_stack2": _HALF_DEPTH + "in states from a scripted 2-block stack the contact depths "
                       "differ (min_dist by 1.5e-2 [1e-6]), so one physics step changes qacc by "
                       "334 [200] and qvel by 0.65 [0.3]",
    "step_raw_stack3": _HALF_DEPTH + "in states from a scripted 3-block stack the contact depths "
                       "differ (min_dist by 1.1e-3 [1e-6]), so one physics step changes qacc by "
                       "214 [200] and qvel by 0.42 [0.3]",
    "step_raw_random3": _HALF_DEPTH + "blocks resting on the table report their full contact depth "
                        "(min_dist differs by 3.1e-4 [1e-6]); qpos and qvel still match",
    "step_env_stack2": _HALF_DEPTH + "one env step from 2-block stacking states moves the blocks "
                       "differently: achieved goal differs by 2.9e-3 m [2.5e-3]",
    "rollout_table_press": _HALF_DEPTH + "pressing the gripper on a block on the table for 22 "
                           "steps: qpos differs by 2.9e-3 [1e-3], achieved goal by 1.7e-3 m and "
                           "the mocap target by 1.3e-3 m [1e-3], qvel by 7.2e-3 [6e-3]",
    "rollout_random": _HALF_DEPTH + "40 random actions with contacts: qpos differs by 6.5e-3 "
                      "[1e-3], the observation by 3.8e-2 [2.5e-2] and block orientations (as "
                      "matrices) by 2.2e-2 [1e-2]",
    "task_n3_tower_s2": _HALF_DEPTH + "the scripted controller still builds the tower, but at "
                        "step 260 instead of 228 [5 steps], so rewards agree on 83% of steps [95%]",
    "task_n3_multi_s2": _HALF_DEPTH + "the scripted controller still completes the task, but at "
                        "step 264 instead of 224 [5 steps], so rewards agree on 80% of steps [95%]",
}


# The same probes, pinned to the port's own output with the emulation off
# (tests/golden/port_boxbox_off, recorded by ``record_goldens.py --pin-boxbox-off``).
# The port is deterministic, so the tolerance only absorbs floating-point noise from
# another CPU or build; the smallest change the emulation makes is about 1e-4.
BOXBOX_OFF_PINNED = Policy(Tol(atol=1e-6, rtol=1e-6))


def known_difference(name):
    """Why probe ``name`` is expected to differ from 2.1 in this run, or None."""
    if backend.IS_REFERENCE:
        return None
    if name in KNOWN_PORT_DIFFERENCES:
        return KNOWN_PORT_DIFFERENCES[name]
    if not backend.boxbox_depth_emulated():
        return BOXBOX_DEPTH_DIFFERENCES.get(name)
    return None


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
