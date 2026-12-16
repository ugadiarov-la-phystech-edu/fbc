"""Kinematics, Jacobians, mass matrix and smooth forces at fixed states."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("kinematics"))
def test_matches_reference(name):
    harness.check(name)
