"""State after env construction (10 settling steps) and after seeded resets."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("init"))
def test_matches_reference(name):
    harness.check(name)
