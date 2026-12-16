"""The only module that knows both simulator APIs.

Under the reference everything goes through mujoco-py 2.1. Under the port the
probes read the raw ``mujoco.MjModel`` / ``mujoco.MjData`` behind ``env.sim``
(``sim.mj_model`` / ``sim.mj_data``), so they do not rely on the compatibility
layer they are meant to check.
"""
import sys

import numpy as np

from fbc_testlib import bootstrap  # noqa: F401  (selects the package under test)
import fetch_block_construction.envs.robotics.robot_env  # noqa: F401

IS_REFERENCE = "mujoco_py" in sys.modules
BACKEND = "mujoco_py" if IS_REFERENCE else "mujoco"

if IS_REFERENCE:
    import mujoco_py
    from mujoco_py import functions as _fn
    from mujoco_py.builder import MujocoException

    _OBJ = {
        "body": mujoco_py.const.OBJ_BODY,
        "joint": mujoco_py.const.OBJ_JOINT,
        "geom": mujoco_py.const.OBJ_GEOM,
        "site": mujoco_py.const.OBJ_SITE,
        "camera": mujoco_py.const.OBJ_CAMERA,
        "light": mujoco_py.const.OBJ_LIGHT,
        "actuator": mujoco_py.const.OBJ_ACTUATOR,
        "mesh": mujoco_py.const.OBJ_MESH,
    }
    GEOM_MESH = mujoco_py.const.GEOM_MESH
    EQ_WELD = mujoco_py.const.EQ_WELD
else:
    import mujoco
    from fetch_block_construction.envs.robotics import mujoco_compat as compat
    from fetch_block_construction.envs.robotics.mujoco_compat import MujocoException

    _OBJ = {
        "body": mujoco.mjtObj.mjOBJ_BODY,
        "joint": mujoco.mjtObj.mjOBJ_JOINT,
        "geom": mujoco.mjtObj.mjOBJ_GEOM,
        "site": mujoco.mjtObj.mjOBJ_SITE,
        "camera": mujoco.mjtObj.mjOBJ_CAMERA,
        "light": mujoco.mjtObj.mjOBJ_LIGHT,
        "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
        "mesh": mujoco.mjtObj.mjOBJ_MESH,
    }
    GEOM_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
    EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)

OBJECT_KINDS = tuple(_OBJ)

# Count fields per object kind, as named in mjModel.
COUNT_FIELD = {
    "body": "nbody", "joint": "njnt", "geom": "ngeom", "site": "nsite",
    "camera": "ncam", "light": "nlight", "actuator": "nu", "mesh": "nmesh",
}

# Fields every simulation state snapshot carries: everything mj_step reads that a
# user can set. mujoco-py's own MjSimState only has time/qpos/qvel/act.
STATE_FIELDS = ("qpos", "qvel", "act", "ctrl", "mocap_pos", "mocap_quat",
                "qacc_warmstart", "qfrc_applied", "xfrc_applied")


def raw(sim):
    """(model, data) handles with MuJoCo C field names."""
    if IS_REFERENCE:
        return sim.model, sim.data
    return sim.mj_model, sim.mj_data


def load_model(path):
    """Load a model the way the package under test does."""
    if IS_REFERENCE:
        return mujoco_py.MjSim(mujoco_py.load_model_from_path(str(path)))
    return compat.MjSim(compat.load_model_from_path(str(path)))


def _arr(value, n=None):
    if value is None:
        return np.zeros(0)
    return np.array(value, dtype=np.float64, copy=True)


def get_full_state(sim):
    _, d = raw(sim)
    state = {"time": np.array(float(d.time))}
    for name in STATE_FIELDS:
        state[name] = _arr(getattr(d, name))
    return state


def set_full_state(sim, state):
    _, d = raw(sim)
    d.time = float(state["time"])
    for name in STATE_FIELDS:
        target = getattr(d, name)
        if target is None or np.size(target) == 0:
            continue
        target[...] = np.asarray(state[name]).reshape(np.shape(target))


# One physics step / forward pass on the raw handles, bypassing MjSim's mujoco-py
# conveniences (warning check, in-place input updates, warm-start copy). On the port
# this is the compat layer's mj_step/mj_forward: the engine call plus its 2.1 weld fix.
def forward_raw(sim):
    m, d = raw(sim)
    (_fn if IS_REFERENCE else compat).mj_forward(m, d)


def step_raw(sim, n=1):
    m, d = raw(sim)
    step = (_fn if IS_REFERENCE else compat).mj_step
    for _ in range(n):
        step(m, d)


def inject_state(sim, state):
    """Set a full state and make derived quantities consistent with it.

    mj_forward in MuJoCo 2.1 overwrites qacc_warmstart and later versions do not,
    so it is restored afterwards: both backends start the next step from the
    same warm start.
    """
    set_full_state(sim, state)
    forward_raw(sim)
    _, d = raw(sim)
    d.qacc_warmstart[:] = np.asarray(state["qacc_warmstart"])


def id2name(sim, kind, idx):
    if IS_REFERENCE:
        return getattr(sim.model, f"{kind}_id2name")(idx)
    m, _ = raw(sim)
    return mujoco.mj_id2name(m, _OBJ[kind], idx)


def name2id(sim, kind, name):
    m, _ = raw(sim)
    if IS_REFERENCE:
        return _fn.mj_name2id(m, _OBJ[kind], name)
    return mujoco.mj_name2id(m, _OBJ[kind], name)


def count(sim, kind):
    m, _ = raw(sim)
    return int(getattr(m, COUNT_FIELD[kind]))


def names(sim, kind):
    """Names of all objects of a kind in id order; unnamed objects give ''."""
    return [id2name(sim, kind, i) or "" for i in range(count(sim, kind))]


def exclude_pairs(sim):
    """Excluded body pairs. The packed signature was 1-based in 2.1 and is 0-based now."""
    m, _ = raw(sim)
    sig = np.array(m.exclude_signature, dtype=np.int64).reshape(-1)
    pairs = np.stack([sig >> 16, sig & 0xFFFF], axis=1)
    if IS_REFERENCE:
        pairs = pairs - 1
    return np.sort(pairs, axis=0) if len(pairs) else pairs


def model_field(sim, name):
    m, _ = raw(sim)
    if name == "light_directional":
        if IS_REFERENCE:
            return np.array(m.light_directional, dtype=np.int64)
        return (np.array(m.light_type) == int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)).astype(np.int64)
    value = getattr(m, name)
    # mujoco-py returns None for zero-sized arrays; MuJoCo 4 returns shape (n, 0).
    if value is None or np.size(value) == 0:
        return np.zeros(0)
    return np.array(value, copy=True)


def weld_relpose(sim):
    """Relative pose (pos 3, quat 4) stored for each weld constraint.

    MuJoCo 2.1 stores it in eq_data[0:7]. Later versions store
    [anchor(3), relpos(3), relquat(4), torquescale, flag], so it is eq_data[3:10].
    """
    m, _ = raw(sim)
    data = np.array(m.eq_data, copy=True)
    if IS_REFERENCE:
        return data[:, 0:7]
    return data[:, 3:10]


def weld_extra(sim):
    """Weld settings that have no 2.1 equivalent: anchor (must be 0) and torquescale (must be 1)."""
    if IS_REFERENCE:
        m, _ = raw(sim)
        return {"anchor": np.zeros((m.neq, 3)), "torquescale": np.ones(m.neq)}
    m, _ = raw(sim)
    data = np.array(m.eq_data, copy=True)
    return {"anchor": data[:, 0:3], "torquescale": data[:, 10]}


def opt_field(sim, name):
    m, _ = raw(sim)
    return np.array(getattr(m.opt, name), copy=True)


def vis_fields(sim):
    m, _ = raw(sim)
    v = m.vis
    return {
        "global": {"offwidth": np.array(v.global_.offwidth), "offheight": np.array(v.global_.offheight),
                   "fovy": np.array(v.global_.fovy)},
        "headlight": {"active": np.array(int(v.headlight.active)),
                      "ambient": np.array(v.headlight.ambient, dtype=float),
                      "diffuse": np.array(v.headlight.diffuse, dtype=float),
                      "specular": np.array(v.headlight.specular, dtype=float)},
        "map": {"znear": np.array(v.map.znear), "zfar": np.array(v.map.zfar)},
        "quality": {"shadowsize": np.array(v.quality.shadowsize), "offsamples": np.array(v.quality.offsamples)},
        "stat": {"extent": np.array(m.stat.extent), "center": np.array(m.stat.center, dtype=float)},
    }


def site_jacobian(sim, site_id):
    m, d = raw(sim)
    nv = m.nv
    if IS_REFERENCE:
        jacp = np.zeros(3 * nv)
        jacr = np.zeros(3 * nv)
        _fn.mj_jacSite(m, d, jacp, jacr, site_id)
        return jacp.reshape(3, nv), jacr.reshape(3, nv)
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    mujoco.mj_jacSite(m, d, jacp, jacr, site_id)
    return jacp, jacr


def mass_matrix(sim):
    """Dense joint-space inertia matrix, built column by column with mj_mulM."""
    m, d = raw(sim)
    nv = m.nv
    out = np.zeros((nv, nv))
    for i in range(nv):
        vec = np.zeros(nv)
        vec[i] = 1.0
        res = np.zeros(nv)
        if IS_REFERENCE:
            _fn.mj_mulM(m, d, res, vec)
        else:
            mujoco.mj_mulM(m, d, res, vec)
        out[:, i] = res
    return out


def contacts(sim):
    """Active contacts as a list of dicts (geom ids sorted within each pair)."""
    _, d = raw(sim)
    out = []
    for i in range(d.ncon):
        if IS_REFERENCE:
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            dist, pos, frame = float(c.dist), np.array(c.pos), np.array(c.frame)
        else:
            c = d.contact[i]
            g1, g2 = (int(x) for x in c.geom[:2])
            dist, pos, frame = float(c.dist), np.array(c.pos), np.array(c.frame)
        out.append({"pair": tuple(sorted((g1, g2))), "dist": dist, "pos": pos, "normal": frame[:3]})
    return out


def contact_summary(sim):
    """Per geom pair: number of contacts and minimum distance."""
    summary = {}
    for c in contacts(sim):
        entry = summary.setdefault(c["pair"], {"count": 0, "min_dist": np.inf})
        entry["count"] += 1
        entry["min_dist"] = min(entry["min_dist"], c["dist"])
    pairs = sorted(summary)
    return {
        "pairs": np.array(pairs, dtype=np.int64).reshape(-1, 2),
        "count": np.array([summary[p]["count"] for p in pairs], dtype=np.int64),
        "min_dist": np.array([summary[p]["min_dist"] for p in pairs], dtype=float),
    }


def data_field(sim, name):
    _, d = raw(sim)
    if IS_REFERENCE and name in ("xpos", "xquat", "xmat"):
        name = "body_" + name  # mujoco-py refuses the bare C names for these
    value = getattr(d, name)
    if value is None or np.size(value) == 0:
        return np.zeros(0)
    return np.array(value, copy=True)


def body_xpos(sim):
    return data_field(sim, "xpos")


def body_xquat(sim):
    return data_field(sim, "xquat")
