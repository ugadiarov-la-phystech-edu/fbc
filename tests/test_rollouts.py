"""Open-loop rollouts that stay in free space."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("rollout"))
def test_matches_reference(name):
    harness.check(name)
