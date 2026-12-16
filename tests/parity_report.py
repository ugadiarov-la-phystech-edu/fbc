"""Print how far the package under test is from the mujoco-py 2.1 goldens.

Unlike the test suite this never stops at the first failure: it runs every probe and
reports, per probe and per key group, the largest deviation and whether it is within
the tolerance the tests apply.

    python tests/parity_report.py [--keys] [name-substring ...]
"""
import argparse
import collections
import pathlib
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fbc_testlib import backend, goldens, harness, registry, tolerances  # noqa: E402


def group_of(key, depth):
    parts = key.split(goldens.SEP)
    # Drop per-state / per-step indices such as s012 or state3 so groups aggregate.
    parts = [p for p in parts if not (p[:1] in "s" and p[1:].isdigit())
             and not (p.startswith("state") and p[5:].isdigit())]
    return goldens.SEP.join(parts[:depth]) or key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filters", nargs="*")
    parser.add_argument("--keys", action="store_true", help="show one line per key group")
    parser.add_argument("--depth", type=int, default=2)
    args = parser.parse_args()
    registry.load_all()
    print(f"backend: {backend.BACKEND}, 2.1 box-box depth emulated: {backend.boxbox_depth_emulated()}")
    print(f"{'probe':<40} {'category':<16} {'status':<6} {'worst key':<44} {'max|diff|':>10}")
    totals = collections.Counter()
    for name, probe in registry.PROBES.items():
        if args.filters and not any(f in name for f in args.filters):
            continue
        try:
            _, results = harness.evaluate(name)
        except Exception as exc:  # noqa: BLE001
            totals["error"] += 1
            print(f"{name:<40} {probe.category:<16} ERROR  {type(exc).__name__}: {exc}")
            if args.keys:
                traceback.print_exc()
            continue
        ok = all(r.ok for r in results)
        totals["pass" if ok else ("expected fail" if tolerances.known_difference(name) else "fail")] += 1
        worst = max(results, key=lambda r: (not r.ok, r.max_abs if r.max_abs != float("inf") else 1e300))
        print(f"{name:<40} {probe.category:<16} {'ok' if ok else 'FAIL':<6} {worst.key[:44]:<44} {worst.max_abs:10.3e}")
        if args.keys:
            groups = collections.OrderedDict()
            for r in results:
                g = groups.setdefault(group_of(r.key, args.depth), [0.0, True, r.tol])
                g[0] = max(g[0], r.max_abs)
                g[1] = g[1] and r.ok
            for g, (mx, gok, tol) in groups.items():
                print(f"    {'  ' if gok else '!!'} {g:<60} {mx:10.3e}  [{tol.describe()}]")
    print(f"\n{dict(totals)}")


if __name__ == "__main__":
    main()
