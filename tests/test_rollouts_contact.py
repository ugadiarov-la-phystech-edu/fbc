"""Open-loop rollouts with contact (table, blocks)."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("rollout_contact"))
def test_matches_reference(name):
    harness.check(name)
