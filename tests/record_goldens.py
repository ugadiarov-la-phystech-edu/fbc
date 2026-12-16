"""Record golden data. Runs under the mujoco-py 2.1 reference only.

Usage (on the machine with the reference environment)::

    FBC_PACKAGE_ROOT=<reference checkout> python tests/record_goldens.py [name-substring ...]

Inputs (simulator states that only the reference can produce) are generated first,
then every probe is run and its output stored in ``tests/golden``.

With ``--pin-boxbox-off`` it runs under the MuJoCo 4.1 port instead, with the box-box
depth emulation off, and stores the output of the probes that then differ from 2.1
(``tolerances.BOXBOX_DEPTH_DIFFERENCES``) in ``tests/golden/port_boxbox_off``, which
``test_boxbox_off_pinned.py`` compares against.
"""
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fbc_testlib import backend, goldens, registry, tolerances  # noqa: E402


def main(filters):
    if not backend.IS_REFERENCE:
        sys.exit("goldens can only be recorded under the mujoco-py 2.1 reference")
    registry.load_all()

    def wanted(name):
        return not filters or any(f in name for f in filters)

    for name, fn in registry.INPUT_GENERATORS.items():
        if wanted(name):
            t0 = time.time()
            goldens.save(f"inputs__{name}", fn())
            print(f"inputs__{name:<38} {time.time() - t0:6.2f}s")
    for name, probe in registry.PROBES.items():
        if not wanted(name):
            continue
        t0 = time.time()
        flat = goldens.save(name, probe.fn())
        size = goldens.path_for(name).stat().st_size
        print(f"{name:<46} {len(flat):5d} keys {size / 1024:8.1f} KiB {time.time() - t0:6.2f}s")


def pin_boxbox_off():
    if backend.IS_REFERENCE or backend.boxbox_depth_emulated():
        sys.exit("--pin-boxbox-off records the port with FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH unset or 0")
    registry.load_all()
    for name in sorted(tolerances.BOXBOX_DEPTH_DIFFERENCES):
        t0 = time.time()
        flat = goldens.save(name, registry.PROBES[name].fn(), goldens.BOXBOX_OFF)
        print(f"{goldens.BOXBOX_OFF}/{name:<30} {len(flat):5d} keys {time.time() - t0:6.2f}s")


if __name__ == "__main__":
    if sys.argv[1:] == ["--pin-boxbox-off"]:
        pin_boxbox_off()
    else:
        main(sys.argv[1:])
