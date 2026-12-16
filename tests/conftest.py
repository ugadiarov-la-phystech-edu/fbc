import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from fbc_testlib import backend, registry  # noqa: E402

registry.load_all()


def pytest_report_header(config):
    from fbc_testlib.bootstrap import PACKAGE_ROOT
    return [f"fetch_block_construction under test: {PACKAGE_ROOT}",
            f"simulator backend: {backend.BACKEND}"]
