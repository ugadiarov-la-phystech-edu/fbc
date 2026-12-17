"""Port only: the compat layer's MuJoCo 2.1 emulation (``standard`` and ``exact`` physics)
on small models of its own. Each test names the mode it checks."""
import numpy as np
import pytest

from fbc_testlib import backend

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="tests the MuJoCo 4.1 compat layer")

if not backend.IS_REFERENCE:
    import mujoco
    from fetch_block_construction.envs.robotics import mujoco21_constraints, mujoco_compat as compat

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


def _settled(xml, physics, steps=200):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(steps):
        compat.mj_step(model, data, physics=physics)
    return model, data


def _env(monkeypatch, physics, num_blocks=1):
    from fbc_testlib import scenarios
    monkeypatch.setattr(compat, "PHYSICS", physics)
    return scenarios.make_unwrapped(num_blocks)


def test_split_step_equals_mj_step_when_nothing_is_patched():
    model = mujoco.MjModel.from_xml_string(PENDULUM)
    a, b = mujoco.MjData(model), mujoco.MjData(model)
    a.qpos[:] = b.qpos[:] = (0.7, -0.4)
    for _ in range(300):
        mujoco.mj_step(model, a)
        compat.mj_step(model, b, physics="standard")
    assert np.array_equal(a.qpos, b.qpos) and np.array_equal(a.qvel, b.qvel)


def test_resting_box_reports_half_depth_like_mujoco21():
    model, data = _settled(BOX_ON_TABLE, "exact")
    compat.mj_forward(model, data, physics="exact")
    lowest = data.geom_xpos[1][2] - 0.025 - 0.4   # face-to-face: penetration of the block
    # 4 corners, and depending on rounding a 5th at the table's corner (as on 2.1)
    assert data.ncon in (4, 5)
    np.testing.assert_allclose(data.contact.dist[:data.ncon], 0.5 * lowest, rtol=0, atol=1e-9)


def test_exact_settles_a_box_deeper_than_standard():
    exact = _settled(BOX_ON_TABLE, "exact")[1].qpos[2]
    standard = _settled(BOX_ON_TABLE, "standard")[1].qpos[2]
    assert exact < standard   # half the reported depth: the block settles twice as deep


def test_rows_for_restored_contacts_match_mujoco_for_the_same_depth():
    """Rows MuJoCo builds for the restored half depth equal its rows for a box at that depth."""
    model, data = _settled(BOX_ON_TABLE, "standard")   # settle flat
    mujoco.mj_forward(model, data)
    assert mujoco21_constraints.restore_contacts(model, data)
    rebuilt = {f: getattr(data, f)[:data.nefc].copy() for f in ("efc_pos", "efc_KBIP", "efc_R", "efc_D", "efc_aref")}
    # Lift the block by the depth the emulation removed: MuJoCo then builds rows of that depth.
    data.qpos[2] -= data.contact.dist[0]
    mujoco.mj_forward(model, data)
    np.testing.assert_allclose(data.efc_pos[:data.nefc], rebuilt["efc_pos"], rtol=1e-9, atol=1e-12)
    for f in ("efc_KBIP", "efc_R", "efc_D", "efc_aref"):
        np.testing.assert_allclose(getattr(data, f)[:data.nefc], rebuilt[f], rtol=1e-6, err_msg=f)


STACKED = """
<mujoco>
  <worldbody>
    <body pos="0 0 0"><freejoint/><geom type="box" size=".045 .045 .045"/></body>
    <body pos="0 0 .06"><freejoint/><geom type="box" size=".045 .045 .045"/></body>
  </worldbody>
</mujoco>"""


@pytest.mark.parametrize("physics", ["exact", "standard"])
def test_coinciding_faces_repeat_corners_like_mujoco21(physics):
    """2.1's collider repeats corners of two equal blocks stacked into each other (which
    ones depends on rounding: tests/fbc_testlib/probes_collision.py has 2.1's sets)."""
    emulate = physics == "exact"
    model, data = _settled(STACKED, physics, steps=0)
    compat.mj_forward(model, data, physics=physics)
    assert data.ncon > 4 if emulate else data.ncon == 4
    assert len({tuple(p) for p in data.contact.pos[:data.ncon].round(12)}) == 4
    assert data.nefc == 4 * data.ncon   # condim 3, pyramidal: 4 rows per contact
    np.testing.assert_allclose(data.contact.dist[:data.ncon], -0.03 / (2 if emulate else 1), atol=1e-12)


CAPSULES = """
<mujoco>
  <worldbody>
    <body><freejoint/><geom type="capsule" size=".02" fromto="0 -.1 0 0 .1 0" margin=".001"/></body>
    <body><freejoint/><geom type="capsule" size=".02" fromto="-.1 0 .04 .1 0 .04" margin=".001"/></body>
  </worldbody>
</mujoco>"""


@pytest.mark.parametrize("physics", ["standard", "exact"])
@pytest.mark.parametrize("gap, contacts", [(0.0015, 0), (0.0005, 1)])
def test_contact_margin_is_the_larger_geom_margin_like_mujoco21(physics, gap, contacts):
    """4.1 adds the two margins (contacts from 2 mm here); 2.1 took the larger (1 mm)."""
    model, data = _settled(CAPSULES, physics, steps=0)
    data.qpos[9] += gap    # the upper capsule's z: surfaces this far apart
    mujoco.mj_forward(model, data)
    assert data.ncon == 1 and data.contact.includemargin[0] == 0.002   # MuJoCo 4.1 alone
    compat.mj_forward(model, data, physics=physics)
    assert data.ncon == contacts
    if contacts:
        np.testing.assert_allclose(data.contact.dist[0], gap)
        assert data.contact.includemargin[0] == 0.001 and data.contact.exclude[0] == 0
        assert data.nefc == 4


CONVEX = """
<mujoco>
  <worldbody>
    <body><freejoint/><geom type="box" size=".05 .05 .05" margin="{}"/></body>
    <body pos="0 0 .095"><freejoint/><geom type="ellipsoid" size=".03 .04 .05" euler="20 30 0" margin="{}"/></body>
    <body pos=".06 0 .1"><freejoint/><geom type="ellipsoid" size=".03 .04 .05" euler="0 30 50" margin="{}"/></body>
  </worldbody>
</mujoco>"""


@pytest.mark.parametrize("margins", [(.001, .001, .001), (.002, .001, .001)])
def test_convex_contacts_are_found_with_the_larger_margin_like_mujoco21(margins):
    """The libccd collider grows both shapes by half the pair's margin, so the margin moves
    contact points too: each pair's contacts equal those MuJoCo finds for 2.1's margin."""
    model, data = _settled(CONVEX.format(*margins), "standard", steps=0)
    compat.mj_forward(model, data, physics="standard")
    found = {}
    for i in range(data.ncon):
        found.setdefault(tuple(data.contact.geom[i]), []).append(data.contact[i])
    assert len(found) >= 2   # box-ellipsoid and ellipsoid-ellipsoid
    for (g1, g2), contacts in found.items():
        alone = mujoco.MjModel.from_xml_string(CONVEX.format(*margins))
        alone.geom_margin[:] = 0
        alone.geom_margin[g1] = max(margins[g1], margins[g2])   # the pair's sum is 2.1's margin
        alone.opt.disableflags = model.opt.disableflags   # the same (2.1's) convex collider
        expect = mujoco.MjData(alone)
        mujoco.mj_forward(alone, expect)
        rows = [expect.contact[i] for i in range(expect.ncon) if tuple(expect.contact.geom[i]) == (g1, g2)]
        assert len(rows) == len(contacts)
        for got, want in zip(contacts, rows):
            for field in ("dist", "pos", "frame", "includemargin"):
                np.testing.assert_allclose(getattr(got, field), getattr(want, field), rtol=0, atol=1e-12)


def test_recollision_never_writes_the_simulated_model(monkeypatch):
    """The second collision pass runs on a private copy, so other simulations sharing the
    model (in other threads too) never see its adjusted margins or collision bits."""
    model, data = _settled(CONVEX.format(.001, .001, .001), "standard", steps=0)
    before = [np.array(getattr(model, f)) for f in ("geom_margin", "geom_gap", "geom_contype", "body_contype")]
    calls = []
    real = mujoco.mj_collision

    def watch(m, d):
        after = [getattr(model, f) for f in ("geom_margin", "geom_gap", "geom_contype", "body_contype")]
        calls.append((m is model, all(np.array_equal(a, b) for a, b in zip(after, before))))
        real(m, d)
    monkeypatch.setattr(mujoco, "mj_collision", watch)
    compat.mj_forward(model, data, physics="standard")
    assert calls and all(not same and unchanged for same, unchanged in calls)


def test_weld_rows_regularised_with_the_translational_weight(monkeypatch):
    """Patching the weld rows steps exactly like a model whose welded bodies have their
    translational invweight0 as rotational weight too (where the patch changes nothing)."""
    env = _env(monkeypatch, "standard")
    model, start = env.sim.mj_model, env.sim.mj_data

    def run():
        d = mujoco.MjData(model)
        for f in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "qacc_warmstart"):
            getattr(d, f)[:] = getattr(start, f)
        for _ in range(100):   # the gripper settles under its weld
            compat.mj_step(model, d, physics="standard")
        return d

    patched = run()
    weights = model.body_invweight0.copy()
    for eq in np.flatnonzero(model.eq_type == mujoco.mjtEq.mjEQ_WELD):
        for body in (model.eq_obj1id[eq], model.eq_obj2id[eq]):
            model.body_invweight0[body, 1] = model.body_invweight0[body, 0]
    try:
        reweighted = run()
    finally:
        model.body_invweight0[:] = weights
    assert np.abs(patched.qpos - start.qpos).max() > 1e-6   # it did move
    np.testing.assert_array_equal(patched.qpos, reweighted.qpos)
    np.testing.assert_array_equal(patched.qvel, reweighted.qvel)


def test_weld_rows_use_the_plain_reference_acceleration(monkeypatch):
    env = _env(monkeypatch, "standard")
    env.step(np.array([0.5, -0.5, 0.3, 1.0]))   # moving gripper: non-zero weld velocity
    model, data = env.sim.mj_model, env.sim.mj_data
    compat.mj_forward(model, data, physics="standard")
    rows = np.flatnonzero(model.eq_type[data.efc_id[:data.ne]] == mujoco.mjtEq.mjEQ_WELD)
    assert rows.size == 6
    k, b, imp = (data.efc_KBIP[rows, i] for i in range(3))
    np.testing.assert_allclose(data.efc_aref[rows], -b * data.efc_vel[rows] - k * imp * data.efc_pos[rows],
                               rtol=1e-12, atol=1e-12)


def test_texture_bitmap_is_a_view_of_the_rgb_channels(tmp_path):
    """MuJoCo 4 textures may have 4 channels: the bitmap writes RGB and keeps alpha."""
    from PIL import Image
    alpha = np.arange(8, dtype=np.uint8).reshape(2, 4) * 30
    pixels = np.dstack([np.full((2, 4, 3), 200, dtype=np.uint8), alpha])
    Image.fromarray(pixels, "RGBA").save(tmp_path / "rgba.png")
    model = mujoco.MjModel.from_xml_string(f"""
<mujoco><asset>
  <texture name="rgba" type="2d" file="{tmp_path / 'rgba.png'}" nchannel="4"/>
  <texture name="sky" type="skybox" builtin="flat" rgb1="0 1 0" width="4" height="4"/>
</asset></mujoco>""")
    sim = compat.MjSim(model, physics="native")
    rgba = compat.Texture(sim.model, 0)
    assert (rgba.nchannel, rgba.type, rgba.bitmap.shape) == (4, "2d", (2, 4, 3))
    rgba.bitmap[...] = (1, 2, 3)
    texels = model.tex_data[:32].reshape(2, 4, 4)
    assert (texels[..., :3] == (1, 2, 3)).all()
    np.testing.assert_array_equal(texels[..., 3], alpha)
    modder = compat.TextureModder(sim, random_state=0)
    assert modder.get_texture("skybox").id == 1
