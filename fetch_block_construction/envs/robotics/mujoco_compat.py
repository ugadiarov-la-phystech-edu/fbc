"""A mujoco-py 2.1 compatible simulator API on top of the official ``mujoco`` bindings.

The environments in this package were written against mujoco-py. This module provides
the subset of its API they (and code built on them) use, with mujoco-py's semantics:

* ``load_model_from_path`` / ``load_model_from_xml`` and ``MjSim(model, nsubsteps=...)``
* ``sim.model`` and ``sim.data`` with name lookups (``*_name2id``, ``*_names``) and
  accessors (``get_site_xpos``, ``get_joint_qpos``, ...) returning views where
  mujoco-py returns views
* ``sim.step()`` / ``sim.forward()`` in one of three physics modes (``PHYSICS`` below):
  plain MuJoCo 4.1, or MuJoCo 2.1's behaviour restored to two levels of detail, with
  MuJoCo warnings raised as :class:`MujocoException` after the substeps
* ``sim.get_state()`` / ``sim.set_state()`` with :class:`MjSimState`
* offscreen ``sim.render(width, height, camera_name=..., depth=..., segmentation=...)``
  returning the same bottom-up image layout as mujoco-py
* :class:`TextureModder` (part of ``mujoco_py.modder``): random noise on a texture,
  uploaded to the simulation's render contexts

The raw ``mujoco.MjModel`` / ``mujoco.MjData`` are available as ``sim.mj_model`` and
``sim.mj_data``.
"""
import copy
import functools
import math
import os
import sys
import threading
import warnings
import weakref
from collections import namedtuple
from numbers import Number

import numpy as np

# Offscreen rendering needs an OpenGL backend. mujoco-py used EGL on headless Linux;
# do the same unless the caller chose a backend or a display is available. (Other
# platforms keep MuJoCo's default: macOS, for one, has no EGL.)
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    os.environ["MUJOCO_GL"] = "egl"

import mujoco  # noqa: E402

from fetch_block_construction.envs.robotics import mujoco21_constraints  # noqa: E402

__all__ = [
    "MujocoException", "const", "load_model_from_path", "load_model_from_xml", "MjSim",
    "MjSimState", "PyMjModel", "PyMjData", "MjRenderContextOffscreen", "MjViewer",
    "TextureModder", "set_weld_relpose", "mj_forward", "mj_step", "PHYSICS", "PHYSICS_MODES",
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
# Physics modes: plain MuJoCo 4.1, or MuJoCo 2.1's mj_forward and mj_step
# --------------------------------------------------------------------------------------

# The environments were written for mujoco-py on MuJoCo 2.1, which simulated them a little
# differently. Each simulation runs in one of three physics modes:
#
# * "native": plain MuJoCo 4.1. The fastest, and the default.
# * "standard": MuJoCo 2.1's weld rows, contact margins, in-place input updates
#   (mujoco21_constraints, _update_inputs) and convex collider (libccd, one contact per
#   pair), restored in Python on every physics step. Box-box contacts are MuJoCo 4.1's.
# * "exact": "standard" plus MuJoCo 2.1's box-box collider (mujoco21_boxbox): half the
#   depth for face-to-face contacts, so blocks rest twice as deep, and other contact
#   points where faces coincide or edges cross. The closest to mujoco-py 2.1, and several
#   times slower. Use it when results must match mujoco-py 2.1, for example to evaluate
#   policies trained there.
#
# The environment variable FBC_PHYSICS sets the process default, PHYSICS, which each
# simulation takes when it is built (``MjSim(..., physics=...)`` overrides it).
# FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1, the switch this replaces, still selects "exact", and
# so does setting this module's EMULATE_MUJOCO21_BOXBOX_DEPTH = True (both deprecated).
# Setting PHYSICS in code affects only this process: workers that import the module
# afresh (spawn / forkserver, e.g. gym's AsyncVectorEnv on macOS) read the variable again.
PHYSICS_MODES = ("native", "standard", "exact")
_OLD_SWITCH = "FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH"


def _env_flag(name, environ):
    """A boolean environment variable; unset or empty means False."""
    value = environ.get(name, "").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("", "0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={environ[name]!r}: expected 1/0, true/false, yes/no or on/off")


def _default_physics(environ):
    """The physics mode the environment ``environ`` selects."""
    value = environ.get("FBC_PHYSICS", "").strip().lower()
    if value:
        if value not in PHYSICS_MODES:
            raise ValueError(f"FBC_PHYSICS={environ['FBC_PHYSICS']!r}: expected one of "
                             f"{', '.join(PHYSICS_MODES)}")
        if environ.get(_OLD_SWITCH, "").strip():
            warnings.warn(f"{_OLD_SWITCH} is ignored: FBC_PHYSICS={value} is set", FutureWarning)
        return value
    if _env_flag(_OLD_SWITCH, environ):
        warnings.warn(f"{_OLD_SWITCH}=1 is deprecated: set FBC_PHYSICS=exact instead", FutureWarning)
        return "exact"
    if environ.get(_OLD_SWITCH, "").strip():
        warnings.warn(f"{_OLD_SWITCH} is deprecated, and turned off it now gives the default, "
                      f"native physics: set FBC_PHYSICS=standard for the previous default",
                      FutureWarning)
    return "native"


PHYSICS = _default_physics(os.environ)


def _physics(physics):
    """``physics``, or the process default for None."""
    if physics is None:
        old = globals().get("EMULATE_MUJOCO21_BOXBOX_DEPTH")   # the replaced switch, if set
        if old is not None:
            warnings.warn("mujoco_compat.EMULATE_MUJOCO21_BOXBOX_DEPTH is deprecated: set "
                          "mujoco_compat.PHYSICS instead (\"exact\" for True; \"standard\" was "
                          "the previous default)", FutureWarning, stacklevel=3)
            if old:
                return "exact"
        return PHYSICS
    if physics not in PHYSICS_MODES:
        raise ValueError(f"physics={physics!r}: expected one of {', '.join(PHYSICS_MODES)}")
    return physics


# MuJoCo 2.1 collided convex pairs without a dedicated collider (meshes, cylinder-box)
# with libccd, one point per pair. 4.1 has a native collider that adds points around the
# first one, unless the model disables both. Those flags live in the model, so a model
# serves one collider: the first simulation (or mj_step / mj_forward call) decides.
_MUJOCO21_COLLIDER = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) | int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
_uses_mujoco21_collider = weakref.WeakKeyDictionary()   # MjModel -> bool
_collider_lock = threading.Lock()


def _claim(model, physics):
    """Set ``model`` up for ``physics``: MuJoCo 2.1's convex collider for standard and
    exact, the model's own for native. Refuses a model already set up for the other."""
    mujoco21 = physics != "native"
    if _uses_mujoco21_collider.get(model) is mujoco21:
        return
    with _collider_lock:
        held = _uses_mujoco21_collider.get(model)
        if held is None:
            if mujoco21:   # before the claim is visible to the check above
                model.opt.disableflags |= _MUJOCO21_COLLIDER
            _uses_mujoco21_collider[model] = mujoco21
        elif held is not mujoco21:
            raise ValueError(
                f"this model is set up for {'standard or exact' if held else 'native'} physics, "
                f"which collides convex pairs differently: load the model again for "
                f"{physics} physics")


_DSBL_CLAMPCTRL = int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)
_DSBL_WARMSTART = int(mujoco.mjtDisableBit.mjDSBL_WARMSTART)
_RK4 = int(mujoco.mjtIntegrator.mjINT_RK4)


def _update_inputs(model, data):
    """Input changes MuJoCo 2.1 made in place and later versions make on copies.

    2.1's mj_kinematics normalised ``mocap_quat`` and its mj_fwdActuation clipped
    ``ctrl`` to ``ctrlrange``; both now happen only internally. The simulation is the
    same either way, but code reading these arrays back sees 2.1's values.
    """
    if model.nu and not model.opt.disableflags & _DSBL_CLAMPCTRL:
        limited = model.actuator_ctrllimited
        rng = model.actuator_ctrlrange
        if limited.all():
            np.clip(data.ctrl, rng[:, 0], rng[:, 1], out=data.ctrl)
        elif limited.any():
            limited = limited.astype(bool)
            data.ctrl[limited] = np.clip(data.ctrl[limited], rng[limited, 0], rng[limited, 1])
    # 2.1's mju_normalize4, by hand: mujoco.mju_normalize4 now skips quaternions whose
    # norm is already within mjMINVAL of 1, which 2.1 rescaled.
    for quat in data.mocap_quat:
        w, x, y, z = quat.tolist()
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm < mujoco.mjMINVAL:
            quat[:] = (1.0, 0.0, 0.0, 0.0)
        else:
            inv = 1 / norm
            quat[:] = (w * inv, x * inv, y * inv, z * inv)


def _forward21(model, data, boxbox):
    """MuJoCo 2.1's mj_forward on MuJoCo 4.1.

    Inputs are updated in place, weld rows and contacts (margins, and box-box points if
    ``boxbox``) are restored as 2.1 made them (``mujoco21_constraints``), and the warm
    start is set to the result.
    """
    _update_inputs(model, data)
    mujoco.mj_forward(model, data)
    if mujoco21_constraints.restore(model, data, boxbox):
        mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_VEL, 0)
    if not model.opt.disableflags & _DSBL_WARMSTART:
        data.qacc_warmstart[:] = data.qacc


def _step21(model, data, boxbox):
    """MuJoCo 2.1's mj_step on MuJoCo 4.1.

    Contacts and constraint rows are made in mj_step1 and solved in mj_step2, so they are
    restored in between. mj_step2 cannot run RK4: that integrator gets plain mujoco.mj_step.
    """
    _update_inputs(model, data)
    if model.opt.integrator == _RK4:
        warnings.warn("RK4: MuJoCo 2.1's weld rows and contacts are not restored",
                      stacklevel=3)
        mujoco.mj_step(model, data)
        return
    mujoco.mj_step1(model, data)
    mujoco21_constraints.restore(model, data, boxbox)
    mujoco.mj_step2(model, data)


# (step, forward) per physics mode, called with (model, data).
_PHYSICS_FUNCTIONS = {
    "native": (mujoco.mj_step, mujoco.mj_forward),
    "standard": (functools.partial(_step21, boxbox=False), functools.partial(_forward21, boxbox=False)),
    "exact": (functools.partial(_step21, boxbox=True), functools.partial(_forward21, boxbox=True)),
}


def _functions(model, physics):
    """(physics, step, forward) for ``model`` in mode ``physics`` (None: ``PHYSICS``)."""
    physics = _physics(physics)
    _claim(model, physics)
    return (physics, *_PHYSICS_FUNCTIONS[physics])


def mj_forward(model, data, physics=None):
    """mj_forward on the raw ``model`` and ``data`` in physics mode ``physics`` (default
    ``PHYSICS``): plain MuJoCo for "native", MuJoCo 2.1's for "standard" and "exact"."""
    _functions(model, physics)[2](model, data)


def mj_step(model, data, physics=None):
    """mj_step on the raw ``model`` and ``data`` in physics mode ``physics`` (default
    ``PHYSICS``): plain MuJoCo for "native", MuJoCo 2.1's for "standard" and "exact"."""
    _functions(model, physics)[1](model, data)


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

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
    return PyMjModel(model)


def load_model_from_xml(xml_string):
    """Load a model from an MJCF string, as mujoco_py.load_model_from_xml."""
    try:
        model = mujoco.MjModel.from_xml_string(xml_string)
    except ValueError as exc:
        raise Exception("Failed to load XML: %s" % exc) from exc
    return PyMjModel(model)


def _raw(model):
    """The mujoco.MjModel behind ``model`` (a PyMjModel or already a raw model)."""
    return model._model if isinstance(model, PyMjModel) else model


def set_weld_relpose(model, eq_id, pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
    """Set the relative pose of weld ``eq_id`` (MuJoCo 2.1's ``eq_data[eq_id, 0:7]``).

    MuJoCo 2.1 stored a weld as ``[relpos(3), relquat(4)]``. Since 3.x the layout is
    ``[anchor(3), relpos(3), relquat(4), torquescale, auto-relpose flag]``. The anchor is
    zeroed (2.1 welded the body frames), torquescale is kept, and the flag is cleared so
    a later ``mj_setConst`` does not overwrite the pose set here, which 2.1 never did.
    """
    raw = _raw(model)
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
        lookups = {}
        for kind, objtype in _OBJ_TYPES.items():
            id2name = [mujoco.mj_id2name(model, objtype, i) or None
                       for i in range(int(getattr(model, _COUNTS[kind])))]
            self._id2name[kind] = id2name
            self._name2id[kind] = {name: i for i, name in enumerate(id2name) if name}
            object.__setattr__(self, f"{kind}_names", tuple(name for name in id2name if name))
            lookups[f"{kind}_name2id"] = lambda obj_name, k=kind: self._lookup_id(k, obj_name)
            lookups[f"{kind}_id2name"] = lambda obj_id, k=kind: self._lookup_name(k, obj_id)
        object.__setattr__(self, "_lookups", lookups)

    @property
    def ptr(self):
        return self._model

    def __getattr__(self, name):
        # Only reached when normal lookup fails: name lookups, then the raw model.
        lookup = self._lookups.get(name)
        if lookup is not None:
            return lookup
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
        if not 0 <= obj_id < len(self._id2name[kind]):
            raise ValueError("No %s with id %d exists." % (kind, obj_id))
        return self._id2name[kind][obj_id]

    def _joint_addr(self, name, adr_field, dims):
        joint_id = self.joint_name2id(name)
        addr = int(getattr(self._model, adr_field)[joint_id])
        ndim = dims.get(int(self._model.jnt_type[joint_id]), 1)
        return addr if ndim == 1 else (addr, addr + ndim)

    def get_joint_qpos_addr(self, name):
        """Int address for 1-dof joints, else a (start, end) tuple, as in mujoco-py."""
        return self._joint_addr(name, "jnt_qposadr", _QPOS_DIM)

    def get_joint_qvel_addr(self, name):
        return self._joint_addr(name, "jnt_dofadr", _QVEL_DIM)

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
    def _jac(self, fn, obj_id, out, rotational):
        nv = self._model._model.nv
        out = np.zeros(3 * nv) if out is None else out
        jac = out.reshape((3, nv))   # a view: MuJoCo writes straight into ``out``
        fn(self._model._model, self._data, None if rotational else jac, jac if rotational else None, obj_id)
        return out

    def _jacp(self, fn, obj_id, out):
        return self._jac(fn, obj_id, out, rotational=False)

    def _jacr(self, fn, obj_id, out):
        return self._jac(fn, obj_id, out, rotational=True)

    def _vel(self, jac):
        return np.dot(jac.reshape((3, self._model._model.nv)), self._data.qvel)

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
        return self._vel(self.get_body_jacp(name))

    def get_body_xvelr(self, name):
        return self._vel(self.get_body_jacr(name))

    # -- joints --------------------------------------------------------------------------
    def get_joint_xanchor(self, name):
        return self._data.xanchor[self._model.joint_name2id(name)]

    def get_joint_xaxis(self, name):
        return self._data.xaxis[self._model.joint_name2id(name)]

    @staticmethod
    def _index(addr):
        return slice(*addr) if isinstance(addr, tuple) else addr

    @staticmethod
    def _set_joint(array, name, addr, value):
        if isinstance(addr, tuple):
            value = np.array(value)
            assert value.shape == (addr[1] - addr[0],), (
                "Value has incorrect shape %s: %s" % (name, value))
            array[addr[0]:addr[1]] = value
        else:
            array[addr] = value

    def get_joint_qpos(self, name):
        return self._data.qpos[self._index(self._model.get_joint_qpos_addr(name))]

    def set_joint_qpos(self, name, value):
        self._set_joint(self._data.qpos, name, self._model.get_joint_qpos_addr(name), value)

    def get_joint_qvel(self, name):
        return self._data.qvel[self._index(self._model.get_joint_qvel_addr(name))]

    def set_joint_qvel(self, name, value):
        self._set_joint(self._data.qvel, name, self._model.get_joint_qvel_addr(name), value)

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
        return self._vel(self.get_geom_jacp(name))

    def get_geom_xvelr(self, name):
        return self._vel(self.get_geom_jacr(name))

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
        return self._vel(self.get_site_jacp(name))

    def get_site_xvelr(self, name):
        return self._vel(self.get_site_jacr(name))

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
        self._before = self._warning.number.tolist()
        self.last = None

    def poll(self):
        now = self._warning.number.tolist()
        if now != self._before:
            for kind, (old, new) in enumerate(zip(self._before, now)):
                if old == 0 and new > 0:
                    self.last = (kind, int(self._warning.lastinfo[kind]))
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
    """mujoco_py.MjSim on top of the official bindings.

    ``physics`` is the physics mode of ``step`` and ``forward``: "native", "standard" or
    "exact" (see ``PHYSICS``); None takes the process default. It is fixed once built.
    """

    def __init__(self, model, data=None, nsubsteps=1, udd_callback=None, substep_callback=None,
                 userdata_names=None, render_callback=None, physics=None):
        if userdata_names is not None:
            raise NotImplementedError("userdata_names is not supported by the mujoco compat layer")
        if isinstance(model, mujoco.MjModel):
            model = PyMjModel(model)
        self._physics, self._step_once, self._forward = _functions(model._model, physics)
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
        self.udd_state = None
        self.udd_callback = udd_callback

    @property
    def physics(self):
        """The physics mode: "native", "standard" or "exact"."""
        return self._physics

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
    def reset(self):
        watch = _WarningWatch(self.mj_data)
        mujoco.mj_resetData(self.mj_model, self.mj_data)
        self.udd_state = None
        self.step_udd()
        watch.raise_if_warned()

    def forward(self):
        watch = _WarningWatch(self.mj_data)
        self._forward(self.mj_model, self.mj_data)
        watch.raise_if_warned()

    def set_constants(self):
        watch = _WarningWatch(self.mj_data)
        mujoco.mj_setConst(self.mj_model, self.mj_data)
        watch.raise_if_warned()

    def step(self, with_udd=True):
        """Advance by ``nsubsteps`` calls to mj_step; raise on MuJoCo warnings afterwards."""
        if with_udd:
            self.step_udd()
        watch = _WarningWatch(self.mj_data)
        model, data, step_once = self.mj_model, self.mj_data, self._step_once
        for _ in range(self.nsubsteps):
            if self.substep_callback is not None:
                self.substep_callback(self)
            step_once(model, data)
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
        self.set_state(MjSimState.from_flattened(value, self))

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


class _GLResources:
    """A render context's GL context and mjrContext, freed together.

    mjr_freeContext deletes GL objects by id in whichever GL context is current, and every
    GL context numbers its objects from 1: freed anywhere but in its own context, an
    mjrContext deletes another simulation's framebuffer and textures, and that simulation
    then renders black. Held by a weakref.finalize, these outlive the render context and
    its simulation in a garbage collection, so they are freed in order, in their context.
    """

    def __init__(self, gl):
        self.gl, self.con = gl, None

    def free(self):
        if self.gl is None:
            return
        if self.con is not None:
            self.gl.make_current()
            self.con.free()   # resets the struct, so its own destructor frees nothing
        self.gl.free()
        self.gl = self.con = None


class MjRenderContextOffscreen:
    """Offscreen render context with mujoco-py's camera setup and pixel layout."""

    offscreen = True

    def __init__(self, sim, device_id=-1, max_geom=1000):
        self.sim = sim
        model = sim.mj_model
        self._gl = mujoco.GLContext(max(1, model.vis.global_.offwidth), max(1, model.vis.global_.offheight))
        self._resources = _GLResources(self._gl)
        self._finalizer = weakref.finalize(self, self._resources.free)
        self._finalizer.atexit = False   # the process exit frees them; EGL may be gone by then
        self._gl.make_current()
        sim.forward()  # mujoco-py runs forward when a render context is created
        self.scn = mujoco.MjvScene(model, maxgeom=max_geom)
        self.cam = mujoco.MjvCamera()
        self.vopt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self._make_context()
        self._init_camera()
        sim.add_render_context(self)

    def free(self):
        """Free the GL context and its objects now (garbage collection does it otherwise)."""
        self._finalizer()

    def _make_context(self):
        self.con = self._resources.con = mujoco.MjrContext(self.sim.mj_model, mujoco.mjtFontScale.mjFONTSCALE_150)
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
            self._gl.make_current()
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
        depth_img = np.zeros((height, width), dtype=np.float32) if depth else None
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

    def upload_texture(self, tex_id):
        """Upload texture ``tex_id`` to the GPU (after its texels changed)."""
        self._gl.make_current()
        mujoco.mjr_uploadTexture(self.sim.mj_model, self.con, tex_id)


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


# --------------------------------------------------------------------------------------
# Texture modder (the part of mujoco_py.modder that randomises texture colours)
# --------------------------------------------------------------------------------------

_TEXTURE_TYPES = ("2d", "cube", "skybox")  # mjtTexture


class Texture:
    """A texture's texels as a writable view, as mujoco_py.modder.Texture.

    MuJoCo 2.1 stored RGB texels in ``tex_rgb``; they are now in ``tex_data`` with
    ``tex_nchannel`` channels per texel. ``bitmap`` is the RGB part, (height, width, 3).
    """

    __slots__ = ("id", "type", "height", "width", "tex_adr", "nchannel", "_data")

    def __init__(self, model, tex_id):
        raw = _raw(model)
        self.id = tex_id
        self.type = _TEXTURE_TYPES[raw.tex_type[tex_id]]
        self.height = int(raw.tex_height[tex_id])
        self.width = int(raw.tex_width[tex_id])
        self.tex_adr = int(raw.tex_adr[tex_id])
        self.nchannel = int(raw.tex_nchannel[tex_id])
        self._data = raw.tex_data

    @property
    def bitmap(self):
        size = self.height * self.width * self.nchannel
        texels = self._data[self.tex_adr:self.tex_adr + size]
        return texels.reshape((self.height, self.width, self.nchannel))[..., :3]


class TextureModder:
    """mujoco_py.modder.TextureModder, limited to random noise (``rand_noise`` /
    ``set_noise``) and what it needs. Changed textures are uploaded to every render
    context of the simulation; as in mujoco-py, an offscreen context is created first if
    the simulation has none.
    """

    def __init__(self, sim, random_state=None):
        self.sim = sim
        if random_state is None:
            self.random_state = np.random.RandomState()
        elif isinstance(random_state, int):
            self.random_state = np.random.RandomState(random_state)
        else:
            self.random_state = random_state
        self.textures = [Texture(sim.model, i) for i in range(sim.model.ntex)]

    @property
    def model(self):
        return self.sim.model

    def get_texture(self, name):
        """The skybox texture for ``'skybox'``, otherwise the texture of geom ``name``."""
        if name == "skybox":
            tex_id = -1
            for i, texture in enumerate(self.textures):
                if texture.type == "skybox":
                    tex_id = i
            assert tex_id >= 0, "Model has no skybox"
        else:
            geom_id = self.model.geom_name2id(name)
            mat_id = self.model.geom_matid[geom_id]
            assert mat_id >= 0, "Geom has no assigned material"
            tex_id = _material_texture(self.model, mat_id)
            assert tex_id >= 0, "Material has no assigned texture"
        return self.textures[tex_id]

    def set_noise(self, name, rgb1, rgb2, fraction=0.9):
        """Fill with ``rgb1``, then paint a random ``fraction`` of the texels ``rgb2``."""
        bitmap = self.get_texture(name).bitmap
        h, w = bitmap.shape[:2]
        mask = self.random_state.uniform(size=(h, w)) < fraction
        bitmap[..., :] = np.asarray(rgb1)
        bitmap[mask, :] = np.asarray(rgb2)
        self.upload_texture(name)
        return bitmap

    def rand_noise(self, name):
        fraction = 0.1 + self.random_state.uniform() * 0.8
        rgb1, rgb2 = self.get_rand_rgb(2)
        return self.set_noise(name, rgb1, rgb2, fraction)

    def get_rand_rgb(self, n=1):
        def _rand_rgb():
            return np.array(self.random_state.uniform(size=3) * 255, dtype=np.uint8)

        if n == 1:
            return _rand_rgb()
        return tuple(_rand_rgb() for _ in range(n))

    def upload_texture(self, name):
        """Upload the texture to the GPU so that rendering shows the change."""
        texture = self.get_texture(name)
        if not self.sim.render_contexts:
            MjRenderContextOffscreen(self.sim)
        for render_context in self.sim.render_contexts:
            render_context.upload_texture(texture.id)


def _material_texture(model, mat_id):
    """The material's texture id (2.1's ``mat_texid``; now its RGB texture slot)."""
    raw = _raw(model)
    return int(raw.mat_texid[mat_id, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
