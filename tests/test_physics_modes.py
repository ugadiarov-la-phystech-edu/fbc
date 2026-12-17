"""Port only: the compat layer's physics modes.

* ``native``: plain MuJoCo 4.1 (the default).
* ``standard``: MuJoCo 2.1's weld rows, contact margins, in-place input updates and
  convex collider (libccd, one contact per pair).
* ``exact``: ``standard`` plus MuJoCo 2.1's box-box collider.

``FBC_PHYSICS`` sets the process default, which each simulation takes when it is built.
Every test here names the mode it needs, so none depends on how the suite was started.
"""
import gc
import os
import subprocess
import sys
import warnings
import xml.etree.ElementTree as ElementTree

import numpy as np
import pytest

from fbc_testlib import backend, bootstrap

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="tests the MuJoCo 4.1 compat layer")

if not backend.IS_REFERENCE:
    import mujoco
    from fetch_block_construction.envs.robotics import mujoco21_constraints, mujoco_compat as compat

    COLLIDER_BITS = int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD) | int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)

MODES = ("native", "standard", "exact")
OLD_VARIABLE = "FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH"

PENDULUM = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 1"><joint type="hinge" axis="0 1 0" damping=".1"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
      <body pos=".3 0 0"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size=".05"/></body>
    </body>
  </worldbody>
</mujoco>"""

BOX_ON_TABLE = """
<mujoco>
  <worldbody>
    <geom name="table" type="box" size=".5 .5 .2" pos="0 0 .2"/>
    <body name="block" pos="0 0 .424"><freejoint/><geom name="block" type="box" size=".025 .025 .025"/></body>
  </worldbody>
</mujoco>"""

# Two equal blocks created 3 cm inside each other, as the environments create theirs.
STACKED = """
<mujoco>
  <worldbody>
    <body pos="0 0 0"><freejoint/><geom type="box" size=".045 .045 .045"/></body>
    <body pos="0 0 .06"><freejoint/><geom type="box" size=".045 .045 .045"/></body>
  </worldbody>
</mujoco>"""

# A gripper held by a mocap weld (as the Fetch robot's), a motor with a control range,
# and a block under the gripper.
CONTROLLED = """
<mujoco>
  <worldbody>
    <geom type="box" size=".5 .5 .2" pos="0 0 .2"/>
    <body name="target" mocap="true" pos="0 0 .5"/>
    <body name="gripper" pos="0 0 .5"><freejoint/>
      <geom type="box" size=".03 .03 .03"/>
      <body pos=".05 0 0"><joint name="finger" type="slide" axis="1 0 0"/>
        <geom type="box" size=".01 .02 .02"/></body>
    </body>
    <body name="block" pos=".2 0 .426"><freejoint/><geom type="box" size=".025 .025 .025"/></body>
  </worldbody>
  <equality><weld body1="target" body2="gripper" solref=".02 1"/></equality>
  <actuator><motor joint="finger" ctrllimited="true" ctrlrange="-1 1"/></actuator>
</mujoco>"""

# Two mesh cubes face to face: 4.1's own collider finds several points, 2.1's one.
_CUBE = ("-.1 -.1 -.1  .1 -.1 -.1  -.1 .1 -.1  .1 .1 -.1  "
         "-.1 -.1 .1  .1 -.1 .1  -.1 .1 .1  .1 .1 .1")
MESH_PAIR = f"""
<mujoco>
  <asset><mesh name="cube" vertex="{_CUBE}"/></asset>
  <worldbody>
    <geom type="mesh" mesh="cube"/>
    <body pos="0 0 .199"><freejoint/><geom type="mesh" mesh="cube"/></body>
  </worldbody>
</mujoco>"""

# Two capsules with a 1 mm margin each: 4.1 adds margins (2 mm), 2.1 took the larger (1 mm).
CAPSULES = """
<mujoco>
  <worldbody>
    <body><freejoint/><geom type="capsule" size=".02" fromto="0 -.1 0 0 .1 0" margin=".001"/></body>
    <body><freejoint/><geom type="capsule" size=".02" fromto="-.1 0 .04 .1 0 .04" margin=".001"/></body>
  </worldbody>
</mujoco>"""

SCENES = {"pendulum": PENDULUM, "box_on_table": BOX_ON_TABLE, "controlled": CONTROLLED,
          "mesh_pair": MESH_PAIR, "stacked": STACKED}


def _sim(xml, physics, **kwargs):
    return compat.MjSim(compat.load_model_from_xml(xml), physics=physics, **kwargs)


def _plain_copy(sim):
    """An MjData of the simulation's model in the simulation's current state."""
    data = mujoco.MjData(sim.mj_model)
    mujoco.mj_copyData(data, sim.mj_model, sim.mj_data)
    return data


def _assert_same_data(actual, expected):
    for field in ("time", "qpos", "qvel", "qacc", "qacc_warmstart", "act", "ctrl", "mocap_pos",
                  "mocap_quat", "xpos", "xquat", "qfrc_constraint"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field), err_msg=field)
    assert (actual.ncon, actual.nefc) == (expected.ncon, expected.nefc)
    np.testing.assert_array_equal(actual.efc_force[:actual.nefc], expected.efc_force[:expected.nefc])


def _model_arrays(model):
    """Every array of an MjModel and every field of its options, copied."""
    arrays = {name: np.array(getattr(model, name)) for name in dir(model)
              if not name.startswith("_") and isinstance(getattr(model, name), np.ndarray)}
    options = {name: np.array(getattr(model.opt, name)) for name in dir(model.opt)
               if not name.startswith("_") and not callable(getattr(model.opt, name))}
    return arrays, options


def _assert_same_model(before, after, ignore_options=()):
    for name in before[0]:
        np.testing.assert_array_equal(after[0][name], before[0][name], err_msg=name)
    for name in before[1]:
        if name not in ignore_options:
            np.testing.assert_array_equal(after[1][name], before[1][name], err_msg=f"opt.{name}")


# --------------------------------------------------------------------------------------
# The process default: FBC_PHYSICS, and the old variable
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("environ, mode", [
    ({}, "native"),
    ({"FBC_PHYSICS": ""}, "native"),
    ({"FBC_PHYSICS": "  "}, "native"),
    ({"FBC_PHYSICS": "native"}, "native"),
    ({"FBC_PHYSICS": "standard"}, "standard"),
    ({"FBC_PHYSICS": "exact"}, "exact"),
    ({"FBC_PHYSICS": "STANDARD"}, "standard"),
    ({"FBC_PHYSICS": " Exact\n"}, "exact"),
    ({OLD_VARIABLE: "0"}, "native"),
    ({OLD_VARIABLE: ""}, "native"),
    ({OLD_VARIABLE: "off"}, "native"),
])
def test_mode_from_the_environment(environ, mode):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert compat._default_physics(environ) == mode


@pytest.mark.parametrize("value", ["fast", "2.1", "exactly", "nat ive", "true", "1"])
def test_an_unknown_mode_in_the_environment_is_refused(value):
    with pytest.raises(ValueError, match=r"FBC_PHYSICS.*native, standard, exact"):
        compat._default_physics({"FBC_PHYSICS": value})


@pytest.mark.parametrize("value", ["1", "true", " Yes ", "ON"])
def test_the_old_variable_still_selects_exact_with_a_warning(value):
    with pytest.warns(FutureWarning, match="FBC_PHYSICS=exact"):
        assert compat._default_physics({OLD_VARIABLE: value}) == "exact"


def test_an_invalid_old_variable_is_refused():
    with pytest.raises(ValueError, match=OLD_VARIABLE):
        compat._default_physics({OLD_VARIABLE: "maybe"})


@pytest.mark.parametrize("old", ["1", "0", "maybe"])
def test_fbc_physics_wins_over_the_old_variable(old):
    with pytest.warns(FutureWarning, match=f"{OLD_VARIABLE}.*ignored"):
        assert compat._default_physics({"FBC_PHYSICS": "standard", OLD_VARIABLE: old}) == "standard"


@pytest.mark.parametrize("environ, mode", [
    ({}, "native"),
    ({"FBC_PHYSICS": "standard"}, "standard"),
    ({"FBC_PHYSICS": "exact"}, "exact"),
    ({OLD_VARIABLE: "1"}, "exact"),
])
def test_a_new_process_reads_the_environment(environ, mode):
    env = {k: v for k, v in os.environ.items() if k not in ("FBC_PHYSICS", OLD_VARIABLE)}
    env.update(environ, PYTHONPATH=str(bootstrap.PACKAGE_ROOT))
    code = "from fetch_block_construction.envs.robotics import mujoco_compat; print(mujoco_compat.PHYSICS)"
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split()[-1] == mode


def test_an_invalid_environment_stops_the_import():
    env = dict(os.environ, FBC_PHYSICS="fast", PYTHONPATH=str(bootstrap.PACKAGE_ROOT))
    code = "from fetch_block_construction.envs.robotics import mujoco_compat"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode != 0 and "FBC_PHYSICS" in done.stderr


# --------------------------------------------------------------------------------------
# One mode per simulation
# --------------------------------------------------------------------------------------

def test_a_simulation_takes_the_default_when_it_is_built(monkeypatch):
    monkeypatch.setattr(compat, "PHYSICS", "standard")
    sim = compat.MjSim(compat.load_model_from_xml(PENDULUM))
    monkeypatch.setattr(compat, "PHYSICS", "exact")
    assert sim.physics == "standard"
    assert compat.MjSim(compat.load_model_from_xml(PENDULUM)).physics == "exact"


@pytest.mark.parametrize("mode", MODES)
def test_the_physics_argument_overrides_the_default(monkeypatch, mode):
    monkeypatch.setattr(compat, "PHYSICS", "exact" if mode == "native" else "native")
    assert _sim(PENDULUM, mode).physics == mode


@pytest.mark.parametrize("value", ["Native", " exact", "fast", "", 1, True])
def test_an_unknown_physics_argument_is_refused(value):
    model = compat.load_model_from_xml(PENDULUM)
    with pytest.raises(ValueError, match="native, standard, exact"):
        compat.MjSim(model, physics=value)
    # the refused simulation did not claim the model for a collider
    assert compat.MjSim(model, physics="native").physics == "native"


def test_the_mode_of_a_simulation_cannot_be_changed():
    sim = _sim(PENDULUM, "standard")
    with pytest.raises(AttributeError):
        sim.physics = "native"
    assert sim.physics == "standard"


def test_a_raw_mujoco_model_takes_a_mode_too():
    sim = compat.MjSim(mujoco.MjModel.from_xml_string(MESH_PAIR), physics="standard")
    assert sim.physics == "standard"
    assert sim.mj_model.opt.disableflags & COLLIDER_BITS == COLLIDER_BITS


def test_simulations_in_different_modes_do_not_affect_each_other():
    """A native and an exact simulation stepped in turn each match one stepped alone."""
    alone = {}
    for mode in ("native", "exact"):
        sim = _sim(STACKED, mode)
        for _ in range(60):
            sim.step()
        alone[mode] = np.array(sim.mj_data.qpos)
    native, exact = _sim(STACKED, "native"), _sim(STACKED, "exact")
    for _ in range(60):
        native.step()
        exact.step()
    np.testing.assert_array_equal(native.mj_data.qpos, alone["native"])
    np.testing.assert_array_equal(exact.mj_data.qpos, alone["exact"])
    assert not np.array_equal(alone["native"], alone["exact"])


@pytest.mark.parametrize("mode", MODES)
def test_an_environment_uses_the_process_default(monkeypatch, mode):
    from fbc_testlib import scenarios
    monkeypatch.setattr(compat, "PHYSICS", mode)
    env = scenarios.make_unwrapped(1)
    assert env.sim.physics == mode
    bits = env.sim.mj_model.opt.disableflags & COLLIDER_BITS
    assert bits == (0 if mode == "native" else COLLIDER_BITS)


# --------------------------------------------------------------------------------------
# native is plain MuJoCo
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("scene", sorted(SCENES))
def test_native_steps_exactly_like_plain_mujoco(scene):
    sim = _sim(SCENES[scene], "native", nsubsteps=5)
    data = sim.mj_data
    if sim.mj_model.nu:
        data.ctrl[:] = 0.7
    if sim.mj_model.nmocap:
        data.mocap_pos[0] += (0.05, -0.02, 0.03)
    plain = _plain_copy(sim)
    for _ in range(30):
        sim.step()
        for _ in range(5):
            mujoco.mj_step(sim.mj_model, plain)
    _assert_same_data(data, plain)
    sim.forward()
    mujoco.mj_forward(sim.mj_model, plain)
    _assert_same_data(data, plain)


def test_native_steps_an_environment_exactly_like_plain_mujoco(monkeypatch):
    from fbc_testlib import scenarios
    monkeypatch.setattr(compat, "PHYSICS", "native")
    env = scenarios.make_unwrapped(2)
    scenarios.reset(env, 0)
    actions = np.random.RandomState(0).uniform(-1, 1, (10, 4))
    for action in actions:
        env._set_action(action)   # sets ctrl and the mocap target, as env.step does
        plain = _plain_copy(env.sim)
        env.sim.step()
        for _ in range(env.sim.nsubsteps):
            mujoco.mj_step(env.sim.mj_model, plain)
        _assert_same_data(env.sim.mj_data, plain)


def test_native_forward_leaves_the_warm_start_alone():
    sim = _sim(PENDULUM, "native")
    sim.mj_data.qpos[:] = (0.7, -0.4)
    sim.mj_data.qacc_warmstart[:] = 123.0
    sim.forward()
    assert (sim.mj_data.qacc_warmstart == 123.0).all()
    assert not (sim.mj_data.qacc == 0).all()


@pytest.mark.parametrize("mode", ["standard", "exact"])
def test_mujoco21_forward_sets_the_warm_start_to_the_result(mode):
    sim = _sim(PENDULUM, mode)
    sim.mj_data.qpos[:] = (0.7, -0.4)
    sim.mj_data.qacc_warmstart[:] = 123.0
    sim.forward()
    np.testing.assert_array_equal(sim.mj_data.qacc_warmstart, sim.mj_data.qacc)


@pytest.mark.parametrize("mode, cleaned", [("native", False), ("standard", True), ("exact", True)])
def test_inputs_are_cleaned_in_place_only_in_the_mujoco21_modes(mode, cleaned):
    """2.1 clipped ctrl to its range and normalised mocap_quat in the arrays themselves;
    4.1 does both on internal copies and leaves what the program wrote."""
    sim = _sim(CONTROLLED, mode)
    sim.mj_data.ctrl[:] = 5.0
    sim.mj_data.mocap_quat[0] = (2.0, 0.0, 0.0, 0.0)
    sim.step()
    if cleaned:
        np.testing.assert_array_equal(sim.mj_data.ctrl, [1.0])
        np.testing.assert_array_equal(sim.mj_data.mocap_quat[0], [1.0, 0.0, 0.0, 0.0])
    else:
        np.testing.assert_array_equal(sim.mj_data.ctrl, [5.0])
        np.testing.assert_array_equal(sim.mj_data.mocap_quat[0], [2.0, 0.0, 0.0, 0.0])


def test_native_never_runs_the_mujoco21_code(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("MuJoCo 2.1 emulation ran in native mode")
    for name in ("restore", "restore_contacts", "restore_weld_rows"):
        monkeypatch.setattr(mujoco21_constraints, name, refuse)
    monkeypatch.setattr(compat, "_update_inputs", refuse)
    sim = _sim(CONTROLLED, "native", nsubsteps=3)
    sim.mj_data.ctrl[:] = 5.0
    for _ in range(5):
        sim.step()
    sim.forward()
    compat.mj_step(sim.mj_model, sim.mj_data, physics="native")
    compat.mj_forward(sim.mj_model, sim.mj_data, physics="native")


@pytest.mark.parametrize("scene", sorted(SCENES))
def test_native_leaves_the_model_as_written(scene):
    model = compat.load_model_from_xml(SCENES[scene])
    before = _model_arrays(model._model)
    sim = compat.MjSim(model, physics="native")
    sim.mj_data.ctrl[:] = 5.0
    for _ in range(20):
        sim.step()
    sim.forward()
    _assert_same_model(before, _model_arrays(model._model))


@pytest.mark.parametrize("scene", sorted(SCENES))
@pytest.mark.parametrize("mode", ["standard", "exact"])
def test_mujoco21_modes_change_only_the_collider_flags_of_the_model(mode, scene):
    model = compat.load_model_from_xml(SCENES[scene])
    before = _model_arrays(model._model)
    sim = compat.MjSim(model, physics=mode)
    sim.mj_data.ctrl[:] = 5.0
    for _ in range(20):
        sim.step()
    sim.forward()
    after = _model_arrays(model._model)
    _assert_same_model(before, after, ignore_options=("disableflags",))
    assert after[1]["disableflags"] == before[1]["disableflags"] | COLLIDER_BITS


def test_native_runs_rk4_like_plain_mujoco_without_a_warning():
    sim = _sim(PENDULUM.replace("<mujoco>", '<mujoco><option integrator="RK4"/>', 1), "native")
    sim.mj_data.qpos[:] = (0.7, -0.4)
    plain = _plain_copy(sim)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sim.step()
    mujoco.mj_step(sim.mj_model, plain)
    _assert_same_data(sim.mj_data, plain)


@pytest.mark.parametrize("mode", ["standard", "exact"])
def test_mujoco21_modes_warn_that_rk4_is_not_emulated(mode):
    sim = _sim(PENDULUM.replace("<mujoco>", '<mujoco><option integrator="RK4"/>', 1), mode)
    with pytest.warns(UserWarning, match="RK4"):
        sim.step()


# --------------------------------------------------------------------------------------
# The simulator API works the same in every mode
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_the_substep_callback_runs_before_every_substep(mode):
    times = []
    sim = _sim(PENDULUM, mode, nsubsteps=4, substep_callback=lambda s: times.append(s.mj_data.time))
    sim.step()
    sim.step()
    step = sim.mj_model.opt.timestep
    np.testing.assert_allclose(times, np.arange(8) * step, atol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_the_udd_callback_runs_every_step(mode):
    calls = []

    def udd(sim):
        calls.append(sim.mj_data.time)
        return {"calls": float(len(calls))}
    sim = _sim(PENDULUM, mode, udd_callback=udd)   # the setter runs it once
    sim.step()
    sim.step()
    assert sim.udd_state == {"calls": 3.0}


@pytest.mark.parametrize("mode", MODES)
def test_a_diverging_simulation_raises(mode):
    sim = _sim(PENDULUM, mode, nsubsteps=2)
    sim.mj_data.qvel[0] = np.nan
    with pytest.raises(compat.MujocoException):
        sim.step()


@pytest.mark.parametrize("mode", MODES)
def test_state_round_trip(mode):
    sim = _sim(BOX_ON_TABLE, mode)
    for _ in range(10):
        sim.step()
    state = sim.get_state()
    for _ in range(10):
        sim.step()
    sim.set_state(state)
    again = sim.get_state()
    assert again.time == state.time
    np.testing.assert_array_equal(again.qpos, state.qpos)
    np.testing.assert_array_equal(again.qvel, state.qvel)


@pytest.mark.parametrize("mode", MODES)
def test_offscreen_rendering(mode):
    sim = _sim(BOX_ON_TABLE.replace("<worldbody>", '<worldbody><light pos="0 0 2"/>', 1), mode)
    image = np.array(sim.render(32, 24))
    assert image.shape == (24, 32, 3) and image.mean() > 5


# --------------------------------------------------------------------------------------
# What each mode changes
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_convex_collider_per_mode(mode):
    sim = _sim(MESH_PAIR, mode)
    sim.forward()
    if mode == "native":
        assert sim.mj_data.ncon > 1
    else:
        assert sim.mj_data.ncon == 1


@pytest.mark.parametrize("mode", ["standard", "exact"])
def test_mujoco21_modes_set_both_collider_bits(mode):
    sim = _sim(MESH_PAIR, mode)
    assert sim.mj_model.opt.disableflags & COLLIDER_BITS == COLLIDER_BITS


def test_native_keeps_collider_flags_the_model_sets_itself():
    xml = MESH_PAIR.replace("<mujoco>", '<mujoco><option><flag nativeccd="disable"/></option>', 1)
    sim = _sim(xml, "native")
    sim.forward()
    assert sim.mj_model.opt.disableflags & COLLIDER_BITS == int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)


def test_shared_assets_leave_the_convex_collider_to_the_mode():
    root = ElementTree.parse(bootstrap.FETCH_ASSETS_DIR / "shared.xml").getroot()
    assert [f.attrib for f in root.iter("flag") if {"nativeccd", "multiccd"} & set(f.attrib)] == []
    # scene settings pinned to MuJoCo 2.1's defaults stay: they are not physics
    assert root.find("visual/headlight").get("active") == "1"
    assert root.find("visual/quality").get("shadowsize") == "1024"


@pytest.mark.parametrize("mode, depth", [("native", -0.03), ("standard", -0.03), ("exact", -0.015)])
def test_only_exact_uses_mujoco21_boxbox_collider(mode, depth):
    sim = _sim(STACKED, mode)
    sim.forward()
    ncon = sim.mj_data.ncon
    if mode == "exact":
        assert ncon > 4   # 2.1's collider repeats corners of coinciding faces
    else:
        assert ncon == 4
    np.testing.assert_allclose(sim.mj_data.contact.dist[:ncon], depth, atol=1e-12)


@pytest.mark.parametrize("mode, margin", [("native", 0.002), ("standard", 0.001), ("exact", 0.001)])
def test_contact_margin_per_mode(mode, margin):
    """MuJoCo 4.1 adds the two geoms' margins, 2.1 took the larger."""
    sim = _sim(CAPSULES, mode)
    sim.mj_data.qpos[9] += 0.0005   # the upper capsule's z: surfaces 0.5 mm apart
    sim.forward()
    assert sim.mj_data.ncon == 1
    assert sim.mj_data.contact.includemargin[0] == margin


# --------------------------------------------------------------------------------------
# A model serves one collider
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("first, second", [("native", "standard"), ("native", "exact"),
                                           ("standard", "native"), ("exact", "native")])
def test_one_model_cannot_serve_both_colliders(first, second):
    model = compat.load_model_from_xml(MESH_PAIR)
    compat.MjSim(model, physics=first)
    with pytest.raises(ValueError, match="load the model again"):
        compat.MjSim(model, physics=second)


def test_the_claim_outlives_the_first_simulation():
    model = compat.load_model_from_xml(MESH_PAIR)
    sim = compat.MjSim(model, physics="standard")
    del sim
    gc.collect()
    with pytest.raises(ValueError, match="load the model again"):
        compat.MjSim(model, physics="native")


def test_standard_and_exact_share_a_model():
    model = compat.load_model_from_xml(STACKED)
    standard, exact = compat.MjSim(model, physics="standard"), compat.MjSim(model, physics="exact")
    standard.step()
    exact.step()
    assert not np.array_equal(standard.mj_data.qpos, exact.mj_data.qpos)


def test_a_model_loaded_again_takes_any_mode():
    compat.MjSim(compat.load_model_from_xml(MESH_PAIR), physics="standard").forward()
    sim = compat.MjSim(compat.load_model_from_xml(MESH_PAIR), physics="native")
    sim.forward()
    assert sim.mj_data.ncon > 1


def test_module_functions_respect_the_claim():
    sim = _sim(MESH_PAIR, "standard")
    with pytest.raises(ValueError, match="load the model again"):
        compat.mj_step(sim.mj_model, sim.mj_data, physics="native")
    with pytest.raises(ValueError, match="load the model again"):
        compat.mj_forward(sim.mj_model, sim.mj_data, physics="native")


# --------------------------------------------------------------------------------------
# mj_step / mj_forward
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", MODES)
def test_module_functions_follow_their_argument(mode):
    sim = _sim(CONTROLLED, mode)
    model = mujoco.MjModel.from_xml_string(CONTROLLED)
    data = mujoco.MjData(model)
    for d in (sim.mj_data, data):
        d.ctrl[:] = 0.7
        d.mocap_pos[0] += (0.05, -0.02, 0.03)
    for _ in range(50):
        sim.step()
        compat.mj_step(model, data, physics=mode)
    sim.forward()
    compat.mj_forward(model, data, physics=mode)
    _assert_same_data(sim.mj_data, data)


@pytest.mark.parametrize("mode", MODES)
def test_module_functions_default_to_the_process_mode(monkeypatch, mode):
    monkeypatch.setattr(compat, "PHYSICS", mode)
    sim = compat.MjSim(compat.load_model_from_xml(STACKED), physics=mode)
    model = mujoco.MjModel.from_xml_string(STACKED)
    data = mujoco.MjData(model)
    for _ in range(30):
        sim.step()
        compat.mj_step(model, data)
    sim.forward()
    compat.mj_forward(model, data)
    _assert_same_data(sim.mj_data, data)


@pytest.mark.parametrize("value", ["fast", "Exact", ""])
def test_module_functions_refuse_an_unknown_mode(value):
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    data = mujoco.MjData(model)
    with pytest.raises(ValueError, match="native, standard, exact"):
        compat.mj_step(model, data, physics=value)
    with pytest.raises(ValueError, match="native, standard, exact"):
        compat.mj_forward(model, data, physics=value)
