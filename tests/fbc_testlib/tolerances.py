"""Comparison policy per probe category.

The reference must reproduce its own goldens bit for bit, which proves they are
deterministic. The port is compared with the tolerances below.
"""
from fbc_testlib import backend
from fbc_testlib.goldens import EXACT, Policy, Tol

PHYS = Tol(atol=1e-6, rtol=1e-6)

PORT_POLICIES = {
    "pure": Policy(EXACT),
    "model": Policy(Tol(atol=1e-9, rtol=1e-9)),
    "kinematics": Policy(Tol(atol=1e-9, rtol=1e-7)),
    "init": Policy(Tol(atol=1e-6)),
    "step": Policy(Tol(atol=1e-6)),
    "env_step": Policy(Tol(atol=1e-5)),
    "rollout": Policy(Tol(atol=1e-3)),
    "rollout_contact": Policy(Tol(atol=1e-3)),
    "task": Policy(Tol(atol=5e-3)),     # compare_task applies its own outcome tolerances
    "render": Policy(Tol(atol=3.0)),    # compare_render applies its own image tolerances
    "api": Policy(EXACT, overrides=(("*phys/*", PHYS),)),
}


def policy(category):
    if backend.IS_REFERENCE:
        return Policy(EXACT)
    return PORT_POLICIES[category]
