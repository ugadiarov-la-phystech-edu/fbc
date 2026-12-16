"""Box-box contacts of single forward passes."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("collision"))
def test_matches_reference(name):
    harness.check(name)
