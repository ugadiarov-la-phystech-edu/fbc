"""Record golden data: under the mujoco-py 2.1 reference, or with --pin under the port.

Usage (on the machine with the reference environment)::

    FBC_PACKAGE_ROOT=<reference checkout> python tests/record_goldens.py [name-substring ...]

Inputs (simulator states that only the reference can produce) are generated first,
then every probe is run and its output stored in ``tests/golden``.

With ``--pin`` it runs under the MuJoCo 4.1 port instead, in the physics mode FBC_PHYSICS
selects, and stores the output of the probes that differ from 2.1 in that mode
(``tolerances.MODE_DIFFERENCES``) in ``tests/golden/port_<mode>``, which
``test_pinned.py`` compares against.
"""
import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fbc_testlib import backend, goldens, registry, tolerances  # noqa: E402


def _record(items):
    """Run each (golden name, function) and store its output."""
    for name, fn in items:
        t0 = time.time()
        flat = goldens.save(name, fn())
        size = goldens.path_for(name).stat().st_size
        print(f"{name:<46} {len(flat):5d} keys {size / 1024:8.1f} KiB {time.time() - t0:6.2f}s")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("filters", nargs="*", help="record only names containing one of these")
    parser.add_argument("--pin", action="store_true",
                        help="record the port's own output in the physics mode FBC_PHYSICS selects")
    args = parser.parse_args(argv)
    registry.load_all()

    def wanted(name):
        return not args.filters or any(f in name for f in args.filters)

    if args.pin:
        if backend.IS_REFERENCE:
            sys.exit("--pin records the MuJoCo 4.1 port's own output: run it under the port")
        if not tolerances.mode_differences():
            sys.exit(f"nothing to pin: no probe differs from 2.1 in {backend.PHYSICS} physics")
        _record((goldens.pinned_name(backend.PHYSICS, name), registry.PROBES[name].fn)
                for name in sorted(tolerances.mode_differences()) if wanted(name))
        return
    if not backend.IS_REFERENCE:
        sys.exit("goldens can only be recorded under the mujoco-py 2.1 reference")
    _record((f"inputs__{name}", fn) for name, fn in registry.INPUT_GENERATORS.items() if wanted(name))
    _record((name, probe.fn) for name, probe in registry.PROBES.items() if wanted(name))


if __name__ == "__main__":
    main(sys.argv[1:])
