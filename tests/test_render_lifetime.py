"""Offscreen render contexts: freeing one simulation leaves the others' rendering intact."""
import gc

import numpy as np
import pytest

from fbc_testlib import backend

SCENE = """
<mujoco>
  <visual><global offwidth="64" offheight="64"/></visual>
  <worldbody>
    <light pos="0 0 2"/>
    <geom type="box" size=".1 .1 .1" rgba=".8 .2 .2 1"/>
  </worldbody>
</mujoco>"""


def test_collecting_a_simulation_keeps_another_rendering():
    """A collected simulation's GL objects (framebuffers, textures) share their ids with
    the live one's: they must be freed in their own GL context, not the current one."""
    first = backend.load_xml(SCENE)
    first.render(32, 32)
    second = backend.load_xml(SCENE)
    before = np.array(second.render(32, 32))
    del first
    gc.collect()   # the simulation and its render context reference each other
    after = np.array(second.render(32, 32))
    assert before.mean() > 5
    np.testing.assert_array_equal(after, before)


def test_a_simulation_renders_after_many_were_collected():
    sims = [backend.load_xml(SCENE) for _ in range(3)]
    images = [np.array(sim.render(32, 32)) for sim in sims]
    del sims[:2]
    gc.collect()
    np.testing.assert_array_equal(np.array(sims[0].render(32, 32)), images[2])


@pytest.mark.skipif(backend.IS_REFERENCE, reason="mujoco-py 2.1 shares one GL context among simulations "
                    "and draws into the framebuffer bound last (multi-object-fetch rebinds its own)")
def test_resizing_one_context_keeps_another_rendering():
    first, second = backend.load_xml(SCENE), backend.load_xml(SCENE)
    first.render(32, 32)
    before = np.array(second.render(32, 32))   # second's context is now current
    first.render(128, 128)                     # grows first's offscreen buffers
    np.testing.assert_array_equal(np.array(second.render(32, 32)), before)
