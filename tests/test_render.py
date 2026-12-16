"""Offscreen rendering: env.render, sim.render, depth and segmentation."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("render"))
def test_matches_reference(name):
    harness.check(name)
