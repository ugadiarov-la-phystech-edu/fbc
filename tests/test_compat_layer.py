"""Port only: the compat layer's MuJoCo 2.1 emulation on small models of its own."""
import numpy as np
import pytest

from fbc_testlib import backend

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="tests the MuJoCo 4.1 compat layer")

if not backend.IS_REFERENCE:
    import mujoco
    from fetch_block_construction.envs.robotics import mujoco21_contacts, mujoco_compat as compat

BOX_ON_TABLE = """
<mujoco>
  <worldbody>
    <geom name="table" type="box" size=".5 .5 .2" pos="0 0 .2"/>
    <body name="block" pos="0 0 .424"><freejoint/><geom name="block" type="box" size=".025 .025 .025"/></body>
  </worldbody>
</mujoco>"""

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


def _settled(xml, steps=200):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(steps):
        compat.mj_step(model, data)
    return model, data


def test_split_step_equals_mj_step_when_nothing_is_patched():
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    a, b = mujoco.MjData(model), mujoco.MjData(model)
    a.qpos[:] = b.qpos[:] = (0.7, -0.4)
    for _ in range(300):
        mujoco.mj_step(model, a)
        compat.mj_step(model, b)
    assert np.array_equal(a.qpos, b.qpos) and np.array_equal(a.qvel, b.qvel)


def test_resting_box_reports_half_depth_like_mujoco21():
    model, data = _settled(BOX_ON_TABLE)
    compat.mj_forward(model, data)
    lowest = data.geom_xpos[1][2] - 0.025 - 0.4   # face-to-face: penetration of the block
    assert data.ncon == 4
    np.testing.assert_allclose(data.contact.dist[:4], 0.5 * lowest, rtol=1e-6)


def test_boxbox_emulation_switch(monkeypatch):
    on = _settled(BOX_ON_TABLE)[1].qpos[2]
    monkeypatch.setattr(compat, "EMULATE_MUJOCO21_BOXBOX_DEPTH", False)
    off = _settled(BOX_ON_TABLE)[1].qpos[2]
    assert on < off   # half the reported depth: the block settles twice as deep


def test_rebuilt_contact_rows_follow_mujoco_formulas():
    model, data = _settled(BOX_ON_TABLE)
    mujoco.mj_forward(model, data)
    assert mujoco21_contacts.restore_boxbox_depth(model, data)
    rows = slice(0, data.nefc)
    k, b, imp = data.efc_KBIP[rows, 0], data.efc_KBIP[rows, 1], data.efc_KBIP[rows, 2]
    expected_imp = [mujoco21_contacts._impedance(model.geom_solimp[0], p - m)[0]
                    for p, m in zip(data.efc_pos[rows], data.efc_margin[rows])]
    np.testing.assert_allclose(imp, expected_imp, rtol=1e-12)
    np.testing.assert_allclose(data.efc_D[rows], 1 / data.efc_R[rows], rtol=1e-12)
    np.testing.assert_allclose(data.efc_aref[rows],
                               -b * data.efc_vel[rows] - k * imp * (data.efc_pos[rows] - data.efc_margin[rows]),
                               rtol=1e-12, atol=1e-12)


def test_weld_rows_use_the_plain_reference_acceleration():
    from fbc_testlib import scenarios
    env = scenarios.make_unwrapped(1)
    env.step(np.array([0.5, -0.5, 0.3, 1.0]))   # moving gripper: non-zero weld velocity
    model, data = env.sim.mj_model, env.sim.mj_data
    compat.mj_forward(model, data)
    rows = np.flatnonzero(model.eq_type[data.efc_id[:data.ne]] == mujoco.mjtEq.mjEQ_WELD)
    assert rows.size == 6
    k, b, imp = (data.efc_KBIP[rows, i] for i in range(3))
    np.testing.assert_allclose(data.efc_aref[rows], -b * data.efc_vel[rows] - k * imp * data.efc_pos[rows],
                               rtol=1e-12, atol=1e-12)
