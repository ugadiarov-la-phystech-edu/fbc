"""Run a probe and check it against its golden."""
from fbc_testlib import goldens, registry, tolerances


def evaluate(name):
    """Run probe ``name``; return (probe, results) without asserting."""
    probe = registry.PROBES[name]
    actual = goldens.flatten(probe.fn())
    golden = goldens.load(name)
    policy = tolerances.policy(probe.category)
    compare = probe.compare or goldens.compare
    return probe, compare(actual, golden, policy)


def check(name):
    import pytest
    from fbc_testlib import backend
    if not goldens.exists(name):
        pytest.fail(f"no golden for {name}: run tests/record_goldens.py under the reference")
    _, results = evaluate(name)
    bad = [r for r in results if not r.ok]
    known = None if backend.IS_REFERENCE else tolerances.KNOWN_PORT_DIFFERENCES.get(name)
    if known and bad:
        pytest.xfail(f"known difference from MuJoCo 2.1: {known}")
    if known:
        pytest.fail(f"{name} now matches the reference: remove it from KNOWN_PORT_DIFFERENCES",
                    pytrace=False)
    if bad:
        pytest.fail(goldens.failure_report(name, results), pytrace=False)
