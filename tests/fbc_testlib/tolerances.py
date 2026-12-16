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


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
