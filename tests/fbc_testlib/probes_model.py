"""Probes for the compiled model: sizes, names, physical parameters, options, visuals."""
import os
import tempfile

import numpy as np

from fbc_testlib import backend, scenarios
from fbc_testlib.bootstrap import FETCH_ASSETS_DIR
from fbc_testlib.registry import register
from fetch_block_construction.envs.robotics.fetch.xml import generate_xml

CATEGORY = "model"

# nuser_geom / nuser_actuator are left out: MuJoCo 2.1.0 dropped the (unused) user="..."
# values of this model, later versions size them automatically and keep them.
SIZE_FIELDS = ("nq", "nv", "nu", "na", "nbody", "njnt", "ngeom", "nsite", "ncam", "nlight",
               "nmesh", "neq", "nmocap", "nmat", "ntex", "nexclude")

OPT_FIELDS = ("timestep", "impratio", "tolerance", "gravity", "wind", "magnetic", "density",
              "viscosity", "integrator", "cone", "jacobian", "solver", "iterations", "noslip_iterations",
              "o_margin", "o_solref", "o_solimp")

MODEL_FIELDS = (
    # bodies
    "body_parentid", "body_rootid", "body_mocapid", "body_jntnum", "body_jntadr", "body_dofnum",
    "body_dofadr", "body_geomnum", "body_geomadr", "body_pos", "body_quat", "body_ipos", "body_iquat",
    "body_mass", "body_subtreemass", "body_inertia",
    # joints and dofs
    "jnt_type", "jnt_qposadr", "jnt_dofadr", "jnt_bodyid", "jnt_limited", "jnt_range", "jnt_pos",
    "jnt_axis", "jnt_stiffness", "jnt_solref", "jnt_solimp", "jnt_margin",
    "dof_bodyid", "dof_jntid", "dof_parentid", "dof_damping", "dof_armature", "dof_frictionloss",
    "dof_invweight0", "qpos0", "qpos_spring",
    # geoms (pose fields of mesh geoms are compared separately, in body frame)
    "geom_type", "geom_bodyid", "geom_dataid", "geom_matid", "geom_group", "geom_contype",
    "geom_conaffinity", "geom_condim", "geom_priority", "geom_friction", "geom_solref",
    "geom_solimp", "geom_margin", "geom_gap", "geom_rgba",
    # sites, cameras, lights
    "site_type", "site_bodyid", "site_pos", "site_quat", "site_size", "site_rgba",
    "cam_mode", "cam_bodyid", "cam_pos", "cam_quat", "cam_fovy", "cam_ipd",
    "light_directional", "light_castshadow", "light_active", "light_pos", "light_dir",
    "light_ambient", "light_diffuse", "light_specular", "light_attenuation", "light_cutoff",
    "light_exponent",
    # materials
    "mat_rgba", "mat_specular", "mat_shininess", "mat_reflectance", "mat_emission",
    # actuators
    "actuator_trntype", "actuator_dyntype", "actuator_gaintype", "actuator_biastype",
    "actuator_trnid", "actuator_gear", "actuator_ctrllimited", "actuator_ctrlrange",
    "actuator_forcelimited", "actuator_length0", "actuator_acc0",
    # equality constraints
    "eq_type", "eq_obj1id", "eq_obj2id", "eq_solref", "eq_solimp",
    "tex_type", "tex_height", "tex_width",
)

# MuJoCo 4 keeps more gain/bias parameters; the first three are the 2.1 ones.
PRM_FIELDS = ("actuator_gainprm", "actuator_biasprm", "actuator_dynprm")


def _mesh_geom_aabb(sim):
    """Body-frame bounding box of each mesh geom: independent of how the mesh frame is chosen."""
    m, _ = backend.raw(sim)
    geom_type = np.array(m.geom_type)
    out = {}
    from fetch_block_construction.envs.robotics import rotations
    for gid in np.nonzero(geom_type == backend.GEOM_MESH)[0]:
        mesh = int(m.geom_dataid[gid])
        adr, num = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
        verts = np.array(m.mesh_vert[adr:adr + num], dtype=float)
        rot = rotations.quat2mat(np.array(m.geom_quat[gid], dtype=float))
        body = verts @ rot.T + np.array(m.geom_pos[gid])
        out[f"g{gid}"] = np.concatenate([body.min(axis=0), body.max(axis=0)])
    return out


def dump_model(sim):
    m, _ = backend.raw(sim)
    out = {"size": {f: np.array(int(getattr(m, f))) for f in SIZE_FIELDS}}
    out["opt"] = {f: backend.opt_field(sim, f) for f in OPT_FIELDS}
    out["vis"] = backend.vis_fields(sim)
    out["names"] = {kind: np.array(backend.names(sim, kind)) for kind in backend.OBJECT_KINDS}
    fields = {}
    geom_is_mesh = np.array(m.geom_type) == backend.GEOM_MESH
    for f in MODEL_FIELDS:
        fields[f] = backend.model_field(sim, f)
    for f in PRM_FIELDS:
        fields[f] = backend.model_field(sim, f)[:, :3]
    # The port deliberately gives welded bodies their translational weight as rotational
    # weight too (MuJoCo 2.1's weld regularisation); the step tests check the effect.
    invweight = backend.model_field(sim, "body_invweight0")
    welded = np.zeros(len(invweight), dtype=bool)
    eq_type = backend.model_field(sim, "eq_type")
    for i in np.nonzero(eq_type == 1)[0]:  # mjEQ_WELD
        welded[[backend.model_field(sim, "eq_obj1id")[i], backend.model_field(sim, "eq_obj2id")[i]]] = True
    fields["body_invweight0_trans"] = invweight[:, 0]
    fields["body_invweight0_rot_unwelded"] = invweight[~welded, 1]
    fields["geom_pos_nonmesh"] = backend.model_field(sim, "geom_pos")[~geom_is_mesh]
    fields["geom_quat_nonmesh"] = backend.model_field(sim, "geom_quat")[~geom_is_mesh]
    fields["geom_size_nonmesh"] = backend.model_field(sim, "geom_size")[~geom_is_mesh]
    fields["exclude_pairs"] = backend.exclude_pairs(sim)
    out["fields"] = fields
    # Derived from mesh vertices: compared with a float32-level tolerance.
    out["mesh_aabb"] = _mesh_geom_aabb(sim)
    out["mesh_geom_size"] = backend.model_field(sim, "geom_size")[geom_is_mesh]
    out["weld_relpose"] = backend.weld_relpose(sim)
    out["weld_extra"] = backend.weld_extra(sim)
    return out


def env_model(num_blocks):
    """The model as the env leaves it after construction (mocap geoms hidden, welds reset)."""
    env = scenarios.make_unwrapped(num_blocks)
    out = dump_model(env.sim)
    out["extras"] = {
        "keys": np.array(sorted(env.sim.extras)),
        "values": np.array([env.sim.extras[k] for k in sorted(env.sim.extras)], dtype=float),
    }
    out["dt"] = np.array(env.dt)
    out["nsubsteps"] = np.array(env.sim.nsubsteps)
    out["fps"] = np.array(env.metadata["video.frames_per_second"])
    return out


def _load_variant(xml_text):
    """Write XML into the fetch assets dir (includes are relative) and load it."""
    fd, path = tempfile.mkstemp(suffix=".xml", prefix="_probe_", dir=FETCH_ASSETS_DIR)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(xml_text)
        return backend.load_model(path)
    finally:
        os.remove(path)


def simplified_robot_model():
    xml = generate_xml(2).replace('file="robot.xml"', 'file="simplified_robot.xml"')
    return dump_model(_load_variant(xml))


def static_xml_outcomes():
    out = {}
    for name in ("reach", "slide", "push", "pick_and_place", "stack1", "stack2", "stack3", "stack6"):
        try:
            sim = backend.load_model(FETCH_ASSETS_DIR / f"{name}.xml")
        except Exception as exc:  # noqa: BLE001
            out[name] = {"loaded": np.array(False), "error": np.array(type(exc).__name__)}
            continue
        m, _ = backend.raw(sim)
        out[name] = {"loaded": np.array(True), "nbody": np.array(m.nbody), "ngeom": np.array(m.ngeom),
                     "nq": np.array(m.nq), "jnt_limited": backend.model_field(sim, "jnt_limited")}
    return out


for _n in (1, 2, 3, 6, 7, 17):
    register(f"model_env_n{_n}", CATEGORY, lambda n=_n: env_model(n))
register("model_simplified_robot", CATEGORY, simplified_robot_model)
register("model_static_xml", CATEGORY, static_xml_outcomes)
