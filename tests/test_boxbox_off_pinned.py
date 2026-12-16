"""Port only: the current behaviour with the box-box depth emulation off (the default).

Without the emulation, 12 probes differ from MuJoCo 2.1 (their expected failures and
reasons are in ``tolerances.BOXBOX_DEPTH_DIFFERENCES``). Here the same probes are
compared with the port's own output, recorded with the emulation off
(``record_goldens.py --pin-boxbox-off``), so any change to that behaviour fails.

They fail with FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1 by design: the emulation changes
exactly this behaviour.
"""
import pytest

from fbc_testlib import backend, goldens, harness, tolerances

pytestmark = pytest.mark.skipif(backend.IS_REFERENCE, reason="pins the MuJoCo 4.1 port's own output")

_EMULATION_ON = ("\nThe box-box depth emulation is on (FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1); "
                 "it changes this behaviour by design.")


@pytest.mark.parametrize("name", sorted(tolerances.BOXBOX_DEPTH_DIFFERENCES))
def test_matches_pinned_port_output(name):
    harness.check_pinned(name, goldens.BOXBOX_OFF, tolerances.BOXBOX_OFF_PINNED,
                         hint=_EMULATION_ON if backend.boxbox_depth_emulated() else "")
