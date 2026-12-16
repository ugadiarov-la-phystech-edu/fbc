"""One mj_step from states recorded in reference episodes, outside the env logic."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("step"))
def test_matches_reference(name):
    harness.check(name)
