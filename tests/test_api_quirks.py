"""API behaviour and quirks downstream code relies on."""
import pytest

from fbc_testlib import harness, registry


@pytest.mark.parametrize("name", registry.names("api"))
def test_matches_reference(name):
    harness.check(name)
