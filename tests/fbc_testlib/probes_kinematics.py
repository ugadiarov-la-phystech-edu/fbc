"""Probes for kinematics and smooth dynamics at fixed states (no time integration)."""
import numpy as np

from fbc_testlib import backend, scenarios
from fbc_testlib.registry import register
from fetch_block_construction.envs.robotics import rotations

CATEGORY = "kinematics"
NUM_BLOCKS = 3


def _random_states(env, count, seed):
    """Valid but varied states around the reset pose: arm joints, blocks and velocities."""
    sim = env.sim
    m, _ = backend.raw(sim)
    rng = np.random.RandomState(seed)
    base = backend.get_full_state(sim)
    jnt_type = np.array(m.jnt_type)
    states = []
    for _ in range(count):
        st = {k: np.array(v, copy=True) for k, v in base.items()}
        for j in range(m.njnt):
            adr = int(m.jnt_qposadr[j])
            if jnt_type[j] == 0:  # free joint: block somewhere above the table, random orientation
                q = rng.normal(size=4)
                st["qpos"][adr:adr + 7] = np.concatenate(
                    [[1.3 + rng.uniform(-0.2, 0.2), 0.75 + rng.uniform(-0.3, 0.3), 0.45 + rng.uniform(0, 0.3)],
                     q / np.linalg.norm(q)])
            elif jnt_type[j] == 3:  # hinge
                st["qpos"][adr] += rng.uniform(-0.4, 0.4)
            elif jnt_type[j] == 2:  # slide
                st["qpos"][adr] += rng.uniform(-0.02, 0.02)
        st["qvel"] = rng.normal(scale=0.5, size=st["qvel"].shape)
        st["ctrl"] = rng.uniform(0.0, 0.2, size=st["ctrl"].shape)
        st["mocap_pos"] = st["mocap_pos"] + rng.uniform(-0.05, 0.05, size=st["mocap_pos"].shape)
        states.append(st)
    return states


def kinematics(seed):
    env = scenarios.make_unwrapped(NUM_BLOCKS)
    scenarios.reset(env, 0)
    sim = env.sim
    m, _ = backend.raw(sim)
    geom_is_mesh = np.array(m.geom_type) == backend.GEOM_MESH
    out = {}
    site_names = [n for n in backend.names(sim, "site") if n]
    for k, st in enumerate(_random_states(env, 4, seed)):
        backend.inject_state(sim, st)
        rec = {
            "xpos": backend.data_field(sim, "xpos"),
            "xquat": backend.data_field(sim, "xquat"),
            "xipos": backend.data_field(sim, "xipos"),
            "site_xpos": backend.data_field(sim, "site_xpos"),
            "site_xmat": backend.data_field(sim, "site_xmat"),
            "geom_xpos_nonmesh": backend.data_field(sim, "geom_xpos")[~geom_is_mesh],
            "geom_xmat_nonmesh": backend.data_field(sim, "geom_xmat")[~geom_is_mesh],
            "cam_xpos": backend.data_field(sim, "cam_xpos"),
            "cam_xmat": backend.data_field(sim, "cam_xmat"),
            "light_xpos": backend.data_field(sim, "light_xpos"),
            "light_xdir": backend.data_field(sim, "light_xdir"),
            "subtree_com": backend.data_field(sim, "subtree_com"),
            "mass_matrix": backend.mass_matrix(sim),
            "qfrc_bias": backend.data_field(sim, "qfrc_bias"),
            "qfrc_passive": backend.data_field(sim, "qfrc_passive"),
            "actuator_force": backend.data_field(sim, "actuator_force"),
            "actuator_length": backend.data_field(sim, "actuator_length"),
        }
        jac = {}
        for name in ("robot0:grip", "object0", "object2"):
            jacp, jacr = backend.site_jacobian(sim, backend.name2id(sim, "site", name))
            jac[name.replace(":", "_")] = {"jacp": jacp, "jacr": jacr}
        rec["site_jac"] = jac
        # The env-facing accessors (mujoco-py API) that observations are built from.
        api = {}
        for name in site_names:
            key = name.replace(":", "_")
            api[key] = {
                "xpos": np.array(sim.data.get_site_xpos(name)),
                "xmat": np.array(sim.data.get_site_xmat(name)),
                "xvelp": np.array(sim.data.get_site_xvelp(name)),
                "xvelr": np.array(sim.data.get_site_xvelr(name)),
                "euler": rotations.mat2euler(sim.data.get_site_xmat(name)),
            }
        rec["api"] = api
        rec["api_body"] = {
            "body_xpos": np.array(sim.data.body_xpos),
            "body_xquat": np.array(sim.data.body_xquat),
            "joint_qpos": np.array([np.array(sim.data.get_joint_qpos(n), dtype=float).ravel()[0]
                                    for n in sim.model.joint_names]),
        }
        out[f"state{k}"] = rec
    return out


for _seed in (0, 1):
    register(f"kinematics_seed{_seed}", CATEGORY, lambda s=_seed: kinematics(s))
