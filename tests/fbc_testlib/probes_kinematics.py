"""Probes for kinematics and smooth dynamics at fixed states (no time integration)."""
import numpy as np

from fbc_testlib import backend, scenarios
from fbc_testlib.registry import register
from fetch_block_construction.envs.robotics import rotations

CATEGORY = "kinematics"
NUM_BLOCKS = 3


def _random_states(env, count, seed):
    """Varied states built only from model constants and a seeded RNG (no simulation),
    so both backends receive exactly the same input."""
    sim = env.sim
    m, _ = backend.raw(sim)
    rng = np.random.RandomState(seed)
    jnt_type = np.array(m.jnt_type)
    base_qpos = np.array(m.qpos0, dtype=float)
    for name, value in (("robot0:slide0", 0.405), ("robot0:slide1", 0.48), ("robot0:slide2", 0.0)):
        base_qpos[m.jnt_qposadr[backend.name2id(sim, "joint", name)]] = value
    states = []
    for _ in range(count):
        qpos = base_qpos.copy()
        for j in range(m.njnt):
            adr = int(m.jnt_qposadr[j])
            if jnt_type[j] == backend.JNT_FREE:  # a block somewhere above the table, random orientation
                q = rng.normal(size=4)
                qpos[adr:adr + 7] = np.concatenate(
                    [[1.3 + rng.uniform(-0.2, 0.2), 0.75 + rng.uniform(-0.3, 0.3), 0.45 + rng.uniform(0, 0.3)],
                     q / np.linalg.norm(q)])
            elif jnt_type[j] == backend.JNT_HINGE:
                qpos[adr] += rng.uniform(-0.6, 0.6)
            elif jnt_type[j] == backend.JNT_SLIDE:
                qpos[adr] += rng.uniform(-0.02, 0.02)
        states.append({
            "time": np.array(0.0),
            "qpos": qpos,
            "qvel": rng.normal(scale=0.5, size=m.nv),
            "act": np.zeros(m.na),
            "ctrl": rng.uniform(0.0, 0.2, size=m.nu),
            "mocap_pos": np.array([[1.3, 0.75, 0.55]]) + rng.uniform(-0.05, 0.05, size=(m.nmocap, 3)),
            "mocap_quat": np.tile([np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0], (m.nmocap, 1)),
            "qacc_warmstart": np.zeros(m.nv),
            "qfrc_applied": np.zeros(m.nv),
            "xfrc_applied": np.zeros((m.nbody, 6)),
        })
    return states


def kinematics(seed):
    env = scenarios.make_unwrapped(NUM_BLOCKS)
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
