"""Run a probe and check it against its golden."""
import functools

from fbc_testlib import goldens, registry, tolerances


@functools.lru_cache(maxsize=None)
def _output(name):
    """Probe output, run once per session: probes are deterministic and several tests
    compare the same output with different goldens. Callers must not modify it."""
    return goldens.flatten(registry.PROBES[name].fn())


def evaluate(name, golden_name=None, policy=None, compare=None):
    """Run probe ``name`` and compare it with a golden; return (probe, results).

    By default the golden is the 2.1 one of the same name, with the probe's category
    policy and its own comparison."""
    probe = registry.PROBES[name]
    golden = goldens.load(golden_name or name)
    policy = policy or tolerances.policy(probe.category)
    compare = compare or probe.compare or goldens.compare
    return probe, compare(_output(name), golden, policy)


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


def check_pinned(name):
    """Compare probe ``name`` with the port's own output recorded in the physics mode of
    this run. Every recorded value is compared as is (no outcome-level task or
    observation comparison): a pin should catch any change. Only images may vary as much
    as the renderer varies between runs (the probe's ``compare_pinned``)."""
    import pytest
    from fbc_testlib import backend
    record = f"FBC_PHYSICS={backend.PHYSICS} python tests/record_goldens.py --pin"
    golden_name = goldens.pinned_name(backend.PHYSICS, name)
    if not goldens.exists(golden_name):
        pytest.fail(f"no pinned output for {name} in {backend.PHYSICS} physics: run {record}")
    compare = registry.PROBES[name].compare_pinned or goldens.compare
    _, results = evaluate(name, golden_name, tolerances.PINNED, compare)
    if not all(r.ok for r in results):
        hint = ("\nThe pinned output is valid for the machine and MuJoCo build that recorded it; "
                "on another one, long contact runs can drift in the last bits. If nothing here "
                f"changed, re-record: {record}")
        pytest.fail(goldens.failure_report(name, results) + hint, pytrace=False)
