"""Registration, XML text, colours, rotations, rewards and goal sampling: exact on both backends."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("pure"))
def test_matches_reference(name):
    harness.check(name)
