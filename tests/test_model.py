"""The compiled model: sizes, names, physical parameters, options and visual settings."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("model"))
def test_matches_reference(name):
    harness.check(name)
