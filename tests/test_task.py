"""Closed-loop scripted stacking: same outcome, not the same trajectory."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("task"))
def test_matches_reference(name):
    harness.check(name)
