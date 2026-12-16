"""A mujoco-py 2.1 compatible simulator API on top of the official ``mujoco`` bindings.

The environments in this package were written against mujoco-py. This module provides
the subset of its API they (and code built on them) use, with mujoco-py's semantics:

* ``load_model_from_path`` / ``load_model_from_xml`` and ``MjSim(model, nsubsteps=...)``
* ``sim.model`` and ``sim.data`` with name lookups (``*_name2id``, ``*_names``) and
  accessors (``get_site_xpos``, ``get_joint_qpos``, ...) returning views where
  mujoco-py returns views
* ``sim.step()`` / ``sim.forward()`` behaving like MuJoCo 2.1 where it matters:
  mocap quaternions are normalised in place, ``mj_forward`` refreshes the solver warm
  start, and MuJoCo warnings raise :class:`MujocoException` after the substeps
* ``sim.get_state()`` / ``sim.set_state()`` with :class:`MjSimState`
* offscreen ``sim.render(width, height, camera_name=..., depth=..., segmentation=...)``
  returning the same bottom-up image layout as mujoco-py

The raw ``mujoco.MjModel`` / ``mujoco.MjData`` are available as ``sim.mj_model`` and
``sim.mj_data``.
"""
import copy
import math
import os
import threading
from collections import namedtuple
from numbers import Number

import numpy as np

# Offscreen rendering needs an OpenGL backend. mujoco-py used EGL on headless Linux;
# do the same unless the caller chose a backend or a display is available.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") and os.name == "posix":
    os.environ["MUJOCO_GL"] = "egl"

import mujoco  # noqa: E402

from fetch_block_construction.envs.robotics import mujoco21_contacts  # noqa: E402

_EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)

__all__ = [
    "MujocoException", "const", "load_model_from_path", "load_model_from_xml", "MjSim",
    "MjSimState", "PyMjModel", "PyMjData", "MjRenderContextOffscreen", "MjViewer",
    "set_weld_relpose", "apply_mujoco21_weld_weights", "mj_forward", "mj_step",
]


class MujocoException(Exception):
    """Raised when MuJoCo reports a warning during a simulator call (as in mujoco-py)."""


def _build_const():
    """mujoco_py.const: enum values without the ``mj`` prefix (OBJ_BODY, EQ_WELD, ...)."""
    names = {}
    for enum_name in dir(mujoco):
        if not enum_name.startswith("mjt"):
            continue
        enum = getattr(mujoco, enum_name)
        for member in getattr(enum, "__members__", {}).values():
            key = member.name[2:] if member.name.startswith("mj") else member.name
            names.setdefault(key, int(member.value))
    names.update(FONTSCALE_150=int(mujoco.mjtFontScale.mjFONTSCALE_150))
    return type("const", (), names)


const = _build_const()

_OBJ_TYPES = {
    "body": mujoco.mjtObj.mjOBJ_BODY,
    "joint": mujoco.mjtObj.mjOBJ_JOINT,
    "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "site": mujoco.mjtObj.mjOBJ_SITE,
    "light": mujoco.mjtObj.mjOBJ_LIGHT,
    "camera": mujoco.mjtObj.mjOBJ_CAMERA,
    "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR,
    "sensor": mujoco.mjtObj.mjOBJ_SENSOR,
    "tendon": mujoco.mjtObj.mjOBJ_TENDON,
    "mesh": mujoco.mjtObj.mjOBJ_MESH,
}
_COUNTS = {
    "body": "nbody", "joint": "njnt", "geom": "ngeom", "site": "nsite", "light": "nlight",
    "camera": "ncam", "actuator": "nu", "sensor": "nsensor", "tendon": "ntendon", "mesh": "nmesh",
}

# Width of qpos / qvel per joint type (hinge and slide joints use a scalar address).
_QPOS_DIM = {int(mujoco.mjtJoint.mjJNT_FREE): 7, int(mujoco.mjtJoint.mjJNT_BALL): 4}
_QVEL_DIM = {int(mujoco.mjtJoint.mjJNT_FREE): 6, int(mujoco.mjtJoint.mjJNT_BALL): 3}

# Index of the weld eq_data slot that makes mj_setConst recompute the relative pose
# (set by the compiler for welds declared without ``relpose``).
_WELD_AUTO_RELPOSE = 11


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def apply_mujoco21_weld_weights(model):
    """Give weld constraints the softness they had in MuJoCo 2.1.

    A constraint row's regulariser is ``R = (1 - d) / d * A`` where ``A`` approximates the
    row's inverse inertia from ``body_invweight0``. MuJoCo 2.1 used the translational
    weight ``body_invweight0[:, 0]`` for all six rows of a weld; later versions use the
    rotational weight ``[:, 1]`` for the three rotational rows, which made this model's
    mocap weld about 16x softer in rotation. Copying the translational weight into the
    rotational slot of every welded body restores 2.1's rows. In MuJoCo 4.1 only weld
    rows read that slot for this model's bodies (their contacts use condim <= 4).
    """
    raw = model._model if isinstance(model, PyMjModel) else model
    for i in range(raw.neq):
        if raw.eq_type[i] != mujoco.mjtEq.mjEQ_WELD:
            continue
        for body in (raw.eq_obj1id[i], raw.eq_obj2id[i]):
            raw.body_invweight0[body, 1] = raw.body_invweight0[body, 0]


def _restore_mujoco21_weld_aref(model, data):
    """Give weld rows MuJoCo 2.1's reference acceleration; return whether any row changed.

    2.1 used ``aref = -B * vel - K * imp * pos`` for every constraint row. Later versions
    add a velocity-dependent (Coriolis-like) term to weld rows only, with no option to
    turn it off; it changes this model's mocap-driven gripper motion noticeably.
    """
    if not data.ne:   # equality rows come first in the efc arrays
        return False
    rows = np.flatnonzero(model.eq_type[data.efc_id[:data.ne]] == _EQ_WELD)
    if not rows.size:
        return False
    k, b, imp = data.efc_KBIP[rows, 0], data.efc_KBIP[rows, 1], data.efc_KBIP[rows, 2]
    data.efc_aref[rows] = -b * data.efc_vel[rows] - k * imp * (data.efc_pos[rows] - data.efc_margin[rows])
    return True


# Reproducing 2.1's box-box contact depth costs roughly 0.1 ms per physics step in
# Python. Set to False to trade that part of the parity for speed.
EMULATE_MUJOCO21_BOXBOX_DEPTH = True


def _restore_mujoco21_constraints(model, data):
    """Constraint rows as MuJoCo 2.1 built them; return whether any row changed."""
    weld = _restore_mujoco21_weld_aref(model, data)
    boxbox = EMULATE_MUJOCO21_BOXBOX_DEPTH and mujoco21_contacts.restore_boxbox_depth(model, data)
    return weld or boxbox


def mj_forward(model, data):
    """mujoco.mj_forward with MuJoCo 2.1's weld and box-box constraint rows."""
    mujoco.mj_forward(model, data)
    if _restore_mujoco21_constraints(model, data):
        mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_VEL, 0)


def mj_step(model, data):
    """mujoco.mj_step with MuJoCo 2.1's weld and box-box constraint rows.

    Constraint rows are built in mj_step1 and solved in mj_step2, so they are patched
    in between. mj_step2 cannot run RK4, which then falls back to plain mj_step.
    """
    if model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4:
        mujoco.mj_step(model, data)
        return
    mujoco.mj_step1(model, data)
    _restore_mujoco21_constraints(model, data)
    mujoco.mj_step2(model, data)


def load_model_from_path(path):
    """Load an MJCF (.xml) or binary (.mjb) model, as mujoco_py.load_model_from_path."""
    path = str(path)
    try:
        if path.endswith(".mjb"):
            model = mujoco.MjModel.from_binary_path(path)
        elif path.endswith(".xml"):
            model = mujoco.MjModel.from_xml_path(path)
        else:
            raise RuntimeError("Unrecognized extension for %s. Expected .xml or .mjb" % path)
    except ValueError as exc:
        raise Exception("Failed to load XML file: %s. mj_loadXML error: %s" % (path, exc)) from exc
    apply_mujoco21_weld_weights(model)
    return PyMjModel(model)


def load_model_from_xml(xml_string):
    """Load a model from an MJCF string, as mujoco_py.load_model_from_xml."""
    try:
        model = mujoco.MjModel.from_xml_string(xml_string)
    except ValueError as exc:
        raise Exception("Failed to load XML: %s" % exc) from exc
    apply_mujoco21_weld_weights(model)
    return PyMjModel(model)


def set_weld_relpose(model, eq_id, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
    """Set the relative pose of weld ``eq_id`` (MuJoCo 2.1's ``eq_data[eq_id, 0:7]``).

    MuJoCo 2.1 stored a weld as ``[relpos(3), relquat(4)]``. Since 3.x the layout is
    ``[anchor(3), relpos(3), relquat(4), torquescale, auto-relpose flag]``. The anchor is
    zeroed (2.1 welded the body frames), torquescale is kept, and the flag is cleared so
    a later ``mj_setConst`` does not overwrite the pose set here, which 2.1 never did.
    """
    raw = model._model if isinstance(model, PyMjModel) else model
    data = raw.eq_data[eq_id]
    data[0:3] = 0.0
    data[3:6] = pos
    data[6:10] = quat
    data[_WELD_AUTO_RELPOSE] = 0.0


# --------------------------------------------------------------------------------------
# Model and data wrappers
# --------------------------------------------------------------------------------------

def _none_if_empty(value):
    """mujoco-py returns None instead of zero-sized arrays."""
    if isinstance(value, np.ndarray) and value.size == 0:
        return None
    return value


class PyMjModel:
    """mujoco_py.PyMjModel: an MjModel with name lookups. Other attributes pass through."""

    def __init__(self, model):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_name2id", {})
        object.__setattr__(self, "_id2name", {})
        for kind, objtype in _OBJ_TYPES.items():
            n = int(getattr(model, _COUNTS[kind]))
            id2name = {i: None for i in range(n)}
            name2id = {}
            for i in range(n):
                name = mujoco.mj_id2name(model, objtype, i)
                if name:
                    name2id[name] = i
                    id2name[i] = name
            self._name2id[kind] = name2id
            self._id2name[kind] = id2name
            object.__setattr__(self, f"{kind}_names",
                               tuple(id2name[i] for i in sorted(name2id.values())))

    @property
    def ptr(self):
        return self._model

    def __getattr__(self, name):
        # Only reached when normal lookup fails: name lookups, then the raw model.
        for kind in _OBJ_TYPES:
            if name == f"{kind}_name2id":
                return lambda obj_name, k=kind: self._lookup_id(k, obj_name)
            if name == f"{kind}_id2name":
                return lambda obj_id, k=kind: self._lookup_name(k, obj_id)
        return _none_if_empty(getattr(self._model, name))

    def __setattr__(self, name, value):
        setattr(self._model, name, value)

    def __dir__(self):
        return sorted(set(object.__dir__(self)) | set(dir(self._model)))

    def _lookup_id(self, kind, name):
        if name not in self._name2id[kind]:
            raise ValueError('No "%s" with name %s exists. Available "%s" names = %s.'
                             % (kind, name, kind, getattr(self, f"{kind}_names")))
        return self._name2id[kind][name]

    def _lookup_name(self, kind, obj_id):
        if obj_id not in self._id2name[kind]:
            raise ValueError("No %s with id %d exists." % (kind, obj_id))
        return self._id2name[kind][obj_id]

    def get_joint_qpos_addr(self, name):
        """Int address for 1-dof joints, else a (start, end) tuple, as in mujoco-py."""
        joint_id = self.joint_name2id(name)
        addr = int(self._model.jnt_qposadr[joint_id])
        ndim = _QPOS_DIM.get(int(self._model.jnt_type[joint_id]), 1)
        return addr if ndim == 1 else (addr, addr + ndim)

    def get_joint_qvel_addr(self, name):
        joint_id = self.joint_name2id(name)
        addr = int(self._model.jnt_dofadr[joint_id])
        ndim = _QVEL_DIM.get(int(self._model.jnt_type[joint_id]), 1)
        return addr if ndim == 1 else (addr, addr + ndim)

    def get_xml(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            filename = os.path.join(td, "model.xml")
            mujoco.mj_saveLastXML(filename, self._model)
            with open(filename) as f:
                return f.read()


_DATA_ALIASES = {"body_xpos": "xpos", "body_xquat": "xquat", "body_xmat": "xmat"}


class PyMjData:
    """mujoco_py.PyMjData: an MjData with mujoco-py's named accessors."""

    def __init__(self, data, model):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_model", model)  # PyMjModel

    @property
    def ptr(self):
        return self._data

    def __getattr__(self, name):
        return _none_if_empty(getattr(self._data, _DATA_ALIASES.get(name, name)))

    def __setattr__(self, name, value):
        setattr(self._data, _DATA_ALIASES.get(name, name), value)

    def __dir__(self):
        return sorted(set(object.__dir__(self)) | set(dir(self._data)) | set(_DATA_ALIASES))

    @property
    def active_contacts_efc_pos(self):
        return self._data.efc_pos[self._data.ne:self._data.nefc]

    # -- Jacobians: flat (3 * nv,) arrays, as mujoco-py returns them ----------------------
    def _jac(self, fn, obj_id, jacp=None, jacr=None):
        nv = self._model._model.nv
        p = np.zeros((3, nv)) if jacp is not None else None
        r = np.zeros((3, nv)) if jacr is not None else None
        fn(self._model._model, self._data, p, r, obj_id)
        if jacp is not None:
            jacp[:] = p.ravel()
            return jacp
        jacr[:] = r.ravel()
        return jacr

    def _jacp(self, fn, obj_id, out):
        return self._jac(fn, obj_id, jacp=np.zeros(3 * self._model._model.nv) if out is None else out)

    def _jacr(self, fn, obj_id, out):
        return self._jac(fn, obj_id, jacr=np.zeros(3 * self._model._model.nv) if out is None else out)

    def _velp(self, jacp):
        return np.dot(jacp.reshape((3, self._model._model.nv)), self._data.qvel)

    # -- bodies --------------------------------------------------------------------------
    def get_body_xpos(self, name):
        return self._data.xpos[self._model.body_name2id(name)]

    def get_body_xquat(self, name):
        return self._data.xquat[self._model.body_name2id(name)]

    def get_body_xmat(self, name):
        return self._data.xmat[self._model.body_name2id(name)].reshape((3, 3))

    def get_body_xipos(self, name):
        return self._data.xipos[self._model.body_name2id(name)]

    def get_body_ximat(self, name):
        return self._data.ximat[self._model.body_name2id(name)].reshape((3, 3))

    def get_body_jacp(self, name, jacp=None):
        return self._jacp(mujoco.mj_jacBody, self._model.body_name2id(name), jacp)

    def get_body_jacr(self, name, jacr=None):
        return self._jacr(mujoco.mj_jacBody, self._model.body_name2id(name), jacr)

    def get_body_xvelp(self, name):
        return self._velp(self.get_body_jacp(name))

    def get_body_xvelr(self, name):
        return self._velp(self.get_body_jacr(name))

    # -- joints --------------------------------------------------------------------------
    def get_joint_xanchor(self, name):
        return self._data.xanchor[self._model.joint_name2id(name)]

    def get_joint_xaxis(self, name):
        return self._data.xaxis[self._model.joint_name2id(name)]

    def get_joint_qpos(self, name):
        addr = self._model.get_joint_qpos_addr(name)
        if isinstance(addr, tuple):
            return self._data.qpos[addr[0]:addr[1]]
        return self._data.qpos[addr]

    def set_joint_qpos(self, name, value):
        addr = self._model.get_joint_qpos_addr(name)
        if isinstance(addr, tuple):
            value = np.array(value)
            assert value.shape == (addr[1] - addr[0],), (
                "Value has incorrect shape %s: %s" % (name, value))
            self._data.qpos[addr[0]:addr[1]] = value
        else:
            self._data.qpos[addr] = value

    def get_joint_qvel(self, name):
        addr = self._model.get_joint_qvel_addr(name)
        if isinstance(addr, tuple):
            return self._data.qvel[addr[0]:addr[1]]
        return self._data.qvel[addr]

    def set_joint_qvel(self, name, value):
        addr = self._model.get_joint_qvel_addr(name)
        if isinstance(addr, tuple):
            value = np.array(value)
            assert value.shape == (addr[1] - addr[0],), (
                "Value has incorrect shape %s: %s" % (name, value))
            self._data.qvel[addr[0]:addr[1]] = value
        else:
            self._data.qvel[addr] = value

    # -- geoms ---------------------------------------------------------------------------
    def get_geom_xpos(self, name):
        return self._data.geom_xpos[self._model.geom_name2id(name)]

    def get_geom_xmat(self, name):
        return self._data.geom_xmat[self._model.geom_name2id(name)].reshape((3, 3))

    def get_geom_jacp(self, name, jacp=None):
        return self._jacp(mujoco.mj_jacGeom, self._model.geom_name2id(name), jacp)

    def get_geom_jacr(self, name, jacr=None):
        return self._jacr(mujoco.mj_jacGeom, self._model.geom_name2id(name), jacr)

    def get_geom_xvelp(self, name):
        return self._velp(self.get_geom_jacp(name))

    def get_geom_xvelr(self, name):
        return self._velp(self.get_geom_jacr(name))

    # -- sites ---------------------------------------------------------------------------
    def get_site_xpos(self, name):
        return self._data.site_xpos[self._model.site_name2id(name)]

    def get_site_xmat(self, name):
        return self._data.site_xmat[self._model.site_name2id(name)].reshape((3, 3))

    def get_site_jacp(self, name, jacp=None):
        return self._jacp(mujoco.mj_jacSite, self._model.site_name2id(name), jacp)

    def get_site_jacr(self, name, jacr=None):
        return self._jacr(mujoco.mj_jacSite, self._model.site_name2id(name), jacr)

    def get_site_xvelp(self, name):
        return self._velp(self.get_site_jacp(name))

    def get_site_xvelr(self, name):
        return self._velp(self.get_site_jacr(name))

    # -- cameras, lights, sensors --------------------------------------------------------
    def get_camera_xpos(self, name):
        return self._data.cam_xpos[self._model.camera_name2id(name)]

    def get_camera_xmat(self, name):
        return self._data.cam_xmat[self._model.camera_name2id(name)].reshape((3, 3))

    def get_light_xpos(self, name):
        return self._data.light_xpos[self._model.light_name2id(name)]

    def get_light_xdir(self, name):
        return self._data.light_xdir[self._model.light_name2id(name)]

    def get_sensor(self, name):
        return self._data.sensordata[self._model.sensor_name2id(name)]

    # -- mocap ---------------------------------------------------------------------------
    def _mocap_id(self, name):
        return self._model._model.body_mocapid[self._model.body_name2id(name)]

    def get_mocap_pos(self, name):
        return self._data.mocap_pos[self._mocap_id(name)]

    def set_mocap_pos(self, name, value):
        self._data.mocap_pos[self._mocap_id(name)] = value

    def get_mocap_quat(self, name):
        return self._data.mocap_quat[self._mocap_id(name)]

    def set_mocap_quat(self, name, value):
        self._data.mocap_quat[self._mocap_id(name)] = value


# --------------------------------------------------------------------------------------
# Simulation state
# --------------------------------------------------------------------------------------

class MjSimState(namedtuple("SimStateBase", "time qpos qvel act udd_state")):
    """Snapshot of time, qpos, qvel, act and udd_state, as in mujoco-py."""
    __slots__ = ()

    def __eq__(self, other):
        if not isinstance(other, self.__class__):
            return NotImplemented
        if set(self.udd_state.keys()) != set(other.udd_state.keys()):
            return False
        for k in self.udd_state.keys():
            if isinstance(self.udd_state[k], Number) and self.udd_state[k] != other.udd_state[k]:
                return False
            elif not np.array_equal(self.udd_state[k], other.udd_state[k]):
                return False
        return (self.time == other.time and np.array_equal(self.qpos, other.qpos)
                and np.array_equal(self.qvel, other.qvel) and np.array_equal(self.act, other.act))

    def __ne__(self, other):
        return not self.__eq__(other)

    def flatten(self):
        act = np.empty(0) if self.act is None else self.act
        return np.concatenate(([self.time], self.qpos, self.qvel, act,
                               MjSimState._flatten_dict(self.udd_state)))

    @staticmethod
    def _flatten_dict(d):
        a = []
        for k in sorted(d.keys()):
            v = d[k]
            if isinstance(v, np.ndarray):
                a.extend(v.reshape(-1))
            else:
                a.append(v)
        return a

    @staticmethod
    def from_flattened(array, sim):
        idx_time, idx_qpos = 0, 1
        idx_qvel = idx_qpos + sim.model.nq
        idx_act = idx_qvel + sim.model.nv
        idx_udd = idx_act + sim.model.na
        time = array[idx_time]
        qpos = array[idx_qpos:idx_qpos + sim.model.nq]
        qvel = array[idx_qvel:idx_qvel + sim.model.nv]
        act = None if sim.model.na == 0 else array[idx_act:idx_act + sim.model.na]
        udd_state = MjSimState._unflatten_dict(array[idx_udd:], sim.udd_state)
        return MjSimState(time, qpos, qvel, act, udd_state)

    @staticmethod
    def _unflatten_dict(a, schema_example):
        d = {}
        idx = 0
        for k in sorted(schema_example.keys()):
            schema_val = schema_example[k]
            if isinstance(schema_val, np.ndarray):
                val = a[idx:idx + schema_val.size].reshape(schema_val.shape)
                idx += schema_val.size
            else:
                val = a[idx]
                idx += 1
            d[k] = val
        return d


# --------------------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------------------

_render_lock = threading.Lock()


class _WarningWatch:
    """Turn MuJoCo warnings raised during a call into MujocoException, like mujoco-py.

    MuJoCo reports a warning type through ``mju_warning`` only when its counter in
    ``data.warning`` leaves zero; mujoco-py's warning callback raised on that report and
    the exception surfaced once the wrapped call returned, carrying the last warning.
    Watching the counters for a 0 -> nonzero transition reproduces exactly that.
    """

    def __init__(self, data):
        self._warning = data.warning
        self._before = self._warning.number.copy()
        self.last = None

    def poll(self):
        now = self._warning.number.copy()
        started = np.flatnonzero((self._before == 0) & (now > 0))
        if started.size:
            self.last = (int(started[-1]), int(self._warning.lastinfo[started[-1]]))
        self._before = now

    def raise_if_warned(self):
        self.poll()
        if self.last is None:
            return
        kind, info = self.last
        text = mujoco.mju_warningText(kind, info)
        if kind == mujoco.mjtWarning.mjWARN_CNSTRFULL:
            raise MujocoException(text + "Increase njmax in mujoco XML")
        if kind == mujoco.mjtWarning.mjWARN_CONTACTFULL:
            raise MujocoException(text + "Increase njconmax in mujoco XML")
        raise MujocoException("Got MuJoCo Warning: {}".format(text))


class MjSim:
    """mujoco_py.MjSim on top of the official bindings."""

    def __init__(self, model, data=None, nsubsteps=1, udd_callback=None, substep_callback=None,
                 userdata_names=None, render_callback=None):
        if isinstance(model, mujoco.MjModel):
            model = PyMjModel(model)
        self.model = model
        if data is None:
            data = mujoco.MjData(model._model)
        self.data = data if isinstance(data, PyMjData) else PyMjData(data, model)
        self.nsubsteps = nsubsteps
        self.render_contexts = []
        self._render_context_offscreen = None
        self._render_context_window = None
        self.extras = {}
        self.render_callback = render_callback
        self.substep_callback = substep_callback
        if userdata_names is not None:
            raise NotImplementedError("userdata_names is not supported by the mujoco compat layer")
        self.udd_state = None
        self._udd_callback = None
        self.udd_callback = udd_callback

    @property
    def mj_model(self):
        return self.model._model

    @property
    def mj_data(self):
        return self.data._data

    # -- user-defined dynamics, as in mujoco-py --------------------------------------------
    @property
    def udd_callback(self):
        return self._udd_callback

    @udd_callback.setter
    def udd_callback(self, value):
        self._udd_callback = value
        self.udd_state = None
        self.step_udd()

    def step_udd(self):
        if self._udd_callback is None:
            self.udd_state = {}
            return
        schema_example = self.udd_state
        self.udd_state = self._udd_callback(self)
        if schema_example is not None:
            keys = set(schema_example.keys()) | set(self.udd_state.keys())
            for key in keys:
                assert key in schema_example, "Keys cannot be added to udd_state between steps."
                assert key in self.udd_state, "Keys cannot be dropped from udd_state between steps."
                if isinstance(schema_example[key], Number):
                    assert isinstance(self.udd_state[key], Number), \
                        "Every value in udd_state must be either a number or a numpy array"
                else:
                    assert isinstance(self.udd_state[key], np.ndarray), \
                        "Every value in udd_state must be either a number or a numpy array"
                    assert self.udd_state[key].shape == schema_example[key].shape, \
                        "Numpy array values in udd_state must keep the same dimension across steps."

    # -- simulation ------------------------------------------------------------------------
    def _apply_mujoco21_input_updates(self):
        """Input changes MuJoCo 2.1 made in place and later versions make on copies.

        2.1's mj_kinematics normalised ``mocap_quat`` and its mj_fwdActuation clipped
        ``ctrl`` to ``ctrlrange``; both now happen only internally. The simulation
        is the same either way, but code reading these arrays back sees 2.1's values.
        """
        m, d = self.mj_model, self.mj_data
        if m.nu and not m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL:
            rng = m.actuator_ctrlrange
            if m.actuator_ctrllimited.all():
                np.clip(d.ctrl, rng[:, 0], rng[:, 1], out=d.ctrl)
            elif m.actuator_ctrllimited.any():
                limited = m.actuator_ctrllimited.astype(bool)
                d.ctrl[limited] = np.clip(d.ctrl[limited], rng[limited, 0], rng[limited, 1])
        for quat in d.mocap_quat:  # mju_normalize4: near-zero quaternions become the identity
            w, x, y, z = quat.tolist()
            norm = math.sqrt(w * w + x * x + y * y + z * z)
            if norm < mujoco.mjMINVAL:
                quat[:] = (1.0, 0.0, 0.0, 0.0)
            else:
                inv = 1 / norm
                quat[:] = (w * inv, x * inv, y * inv, z * inv)

    def reset(self):
        watch = _WarningWatch(self.mj_data)
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.udd_state = None
        self.step_udd()
        watch.raise_if_warned()

    def forward(self):
        """mj_forward, then copy qacc into the warm start as MuJoCo 2.1 did."""
        watch = _WarningWatch(self.mj_data)
        self._apply_mujoco21_input_updates()
        mj_forward(self.mj_model, self.mj_data)
        if not self.mj_model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_WARMSTART:
            self.mj_data.qacc_warmstart[:] = self.mj_data.qacc
        watch.raise_if_warned()

    def set_constants(self):
        watch = _WarningWatch(self.mj_data)
        mujoco.mj_setConst(self.mj_model, self.mj_data)
        apply_mujoco21_weld_weights(self.mj_model)  # mj_setConst recomputes body_invweight0
        watch.raise_if_warned()

    def step(self, with_udd=True):
        """Advance by ``nsubsteps`` calls to mj_step; raise on MuJoCo warnings afterwards."""
        if with_udd:
            self.step_udd()
        watch = _WarningWatch(self.mj_data)
        for _ in range(self.nsubsteps):
            if self.substep_callback is not None:
                self.substep_callback(self)
            self._apply_mujoco21_input_updates()
            mj_step(self.mj_model, self.mj_data)
            watch.poll()
        watch.raise_if_warned()

    def get_state(self):
        act = None if self.mj_model.na == 0 else np.copy(self.mj_data.act)
        return MjSimState(self.mj_data.time, np.copy(self.mj_data.qpos), np.copy(self.mj_data.qvel),
                          act, copy.deepcopy(self.udd_state))

    def set_state(self, value):
        self.mj_data.time = value.time
        self.mj_data.qpos[:] = np.copy(value.qpos)
        self.mj_data.qvel[:] = np.copy(value.qvel)
        if self.mj_model.na != 0:
            self.mj_data.act[:] = np.copy(value.act)
        self.udd_state = copy.deepcopy(value.udd_state)

    def set_state_from_flattened(self, value):
        state = MjSimState.from_flattened(value, self)
        self.mj_data.time = state.time
        self.mj_data.qpos[:] = state.qpos
        self.mj_data.qvel[:] = state.qvel
        if self.mj_model.na != 0:
            self.mj_data.act[:] = state.act
        self.udd_state = state.udd_state

    # -- rendering -------------------------------------------------------------------------
    def render(self, width=None, height=None, *, camera_name=None, depth=False,
               mode="offscreen", device_id=-1, segmentation=False):
        camera_id = None if camera_name is None else self.model.camera_name2id(camera_name)
        if mode == "offscreen":
            with _render_lock:
                if self._render_context_offscreen is None:
                    render_context = MjRenderContextOffscreen(self, device_id=device_id)
                else:
                    render_context = self._render_context_offscreen
                render_context.render(width=width, height=height, camera_id=camera_id,
                                      segmentation=segmentation)
                return render_context.read_pixels(width, height, depth=depth, segmentation=segmentation)
        elif mode == "window":
            if self._render_context_window is None:
                self._render_context_window = MjViewer(self)
            self._render_context_window.render()
        else:
            raise ValueError("Mode must be either 'window' or 'offscreen'.")

    def add_render_context(self, render_context):
        self.render_contexts.append(render_context)
        if render_context.offscreen and self._render_context_offscreen is None:
            self._render_context_offscreen = render_context
        elif not render_context.offscreen and self._render_context_window is None:
            self._render_context_window = render_context


class MjRenderContextOffscreen:
    """Offscreen render context with mujoco-py's camera setup and pixel layout."""

    offscreen = True

    def __init__(self, sim, device_id=-1, max_geom=1000):
        self.sim = sim
        model = sim.mj_model
        self._gl = mujoco.GLContext(max(1, model.vis.global_.offwidth), max(1, model.vis.global_.offheight))
        self._gl.make_current()
        sim.forward()  # mujoco-py runs forward when a render context is created
        self.scn = mujoco.MjvScene(model, maxgeom=max_geom)
        self.cam = mujoco.MjvCamera()
        self.vopt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.con = None
        self._make_context()
        self._init_camera()
        sim.add_render_context(self)

    def _make_context(self):
        self.con = mujoco.MjrContext(self.sim.mj_model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        if self.con.currentBuffer != mujoco.mjtFramebuffer.mjFB_OFFSCREEN:
            raise RuntimeError("Offscreen rendering not supported")

    def _init_camera(self):
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.fixedcamid = -1
        geom_xpos = self.sim.mj_data.geom_xpos
        for i in range(3):
            self.cam.lookat[i] = np.median(geom_xpos[:, i])
        self.cam.distance = self.sim.mj_model.stat.extent

    def update_offscreen_size(self, width, height):
        if width != self.con.offWidth or height != self.con.offHeight:
            model = self.sim.mj_model
            model.vis.global_.offwidth = width
            model.vis.global_.offheight = height
            self.con.free()
            self._make_context()

    def render(self, width, height, camera_id=None, segmentation=False):
        self._gl.make_current()
        if self.sim.render_callback is not None:
            self.sim.render_callback(self.sim, self)
        model = self.sim.mj_model
        if width > self.con.offWidth or height > self.con.offHeight:
            self.update_offscreen_size(max(width, model.vis.global_.offwidth),
                                       max(height, model.vis.global_.offheight))
        if camera_id is not None:
            self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE if camera_id == -1 else mujoco.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = camera_id
        mujoco.mjv_updateScene(model, self.sim.mj_data, self.vopt, self.pert, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        if segmentation:
            self.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 1
            self.scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 1
        mujoco.mjr_render(mujoco.MjrRect(0, 0, width, height), self.scn, self.con)
        if segmentation:
            self.scn.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = 0
            self.scn.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = 0

    def read_pixels(self, width, height, depth=True, segmentation=False):
        self._gl.make_current()
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        depth_img = np.zeros((height, width), dtype=np.float32)
        mujoco.mjr_readPixels(rgb, depth_img, mujoco.MjrRect(0, 0, width, height), self.con)
        image = rgb
        if segmentation:
            seg = rgb[:, :, 0].astype(np.uint32) + rgb[:, :, 1].astype(np.uint32) * (2 ** 8) \
                + rgb[:, :, 2].astype(np.uint32) * (2 ** 16)
            seg[seg >= self.scn.ngeom + 1] = 0
            seg_ids = np.full((self.scn.ngeom + 1, 2), fill_value=-1, dtype=np.int32)
            for i in range(self.scn.ngeom):
                geom = self.scn.geoms[i]
                if geom.segid != -1:
                    seg_ids[geom.segid + 1, 0] = geom.objtype
                    seg_ids[geom.segid + 1, 1] = geom.objid
            image = seg_ids[seg]
        if depth:
            return image, depth_img
        return image


class MjViewer:
    """Minimal stand-in for mujoco_py.MjViewer, using MuJoCo's passive viewer.

    Exposes ``cam`` (an ``mujoco.MjvCamera``) and ``render()``, which is what the
    environments use. Requires a display.
    """

    offscreen = False

    def __init__(self, sim):
        import mujoco.viewer
        self.sim = sim
        self._handle = mujoco.viewer.launch_passive(sim.mj_model, sim.mj_data)
        self.cam = self._handle.cam

    def render(self):
        if self.sim.render_callback is not None:
            self.sim.render_callback(self.sim, self)
        self._handle.sync()

    def close(self):
        self._handle.close()
