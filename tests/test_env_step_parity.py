"""One env.step (20 substeps, observation, reward) from recorded states."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("env_step"))
def test_matches_reference(name):
    harness.check(name)
