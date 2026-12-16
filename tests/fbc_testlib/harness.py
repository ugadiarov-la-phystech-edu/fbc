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


def check_pinned(name, subdir, policy, hint=""):
    """Compare probe ``name`` with output the port recorded earlier in ``golden/<subdir>``."""
    import pytest
    if not goldens.exists(name, subdir):
        pytest.fail(f"no pinned output for {name}: run tests/record_goldens.py --pin-boxbox-off")
    actual = goldens.flatten(registry.PROBES[name].fn())
    results = goldens.compare(actual, goldens.load(name, subdir), policy)
    if not all(r.ok for r in results):
        pytest.fail(goldens.failure_report(name, results) + hint, pytrace=False)


def check(name):
    import pytest
    if not goldens.exists(name):
        pytest.fail(f"no golden for {name}: run tests/record_goldens.py under the reference")
    _, results = evaluate(name)
    bad = [r for r in results if not r.ok]
    known = tolerances.known_difference(name)
    if known and bad:
        pytest.xfail(f"known difference from MuJoCo 2.1: {known}")
    if known:
        pytest.fail(f"{name} now matches the reference: remove it from the expected "
                    "differences in tolerances.py", pytrace=False)
    if bad:
        pytest.fail(goldens.failure_report(name, results), pytrace=False)
