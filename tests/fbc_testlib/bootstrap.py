"""Select which copy of the package is under test.

``FBC_PACKAGE_ROOT`` names a directory that contains the package: the port, ``fbc``, or
the mujoco-py 2.1 reference, which keeps the original name ``fetch_block_construction``.
It defaults to the repository that holds this test suite. The tests import the package
as ``fbc``; under the reference, ``fbc`` and its modules are the reference's.
"""
import importlib
import os
import pathlib
import pkgutil
import sys
import warnings

TESTS_DIR = pathlib.Path(__file__).resolve().parent.parent
REPO_ROOT = TESTS_DIR.parent
PACKAGE_ROOT = pathlib.Path(os.environ.get("FBC_PACKAGE_ROOT", REPO_ROOT)).resolve()
PACKAGE_NAME = "fbc" if (PACKAGE_ROOT / "fbc").is_dir() else "fetch_block_construction"

# gym 0.17 and old numpy idioms emit deprecation noise that hides real output.
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*Box bound precision lowered.*")

if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(1, str(TESTS_DIR))


def _import_as_fbc(name):
    """Import package ``name`` (registering the gym envs) and make it and its modules
    importable as ``fbc``."""
    package = importlib.import_module(name)
    if name != "fbc":
        sys.modules["fbc"] = package
        for module in pkgutil.walk_packages(package.__path__, name + "."):
            try:
                sys.modules["fbc" + module.name[len(name):]] = importlib.import_module(module.name)
            except Exception:  # noqa: BLE001  (modules the tests never import, such as hand/*)
                pass
    return package


_imported_from = pathlib.Path(_import_as_fbc(PACKAGE_NAME).__file__).resolve()
if PACKAGE_ROOT not in _imported_from.parents:
    raise RuntimeError(
        f"{PACKAGE_NAME} was imported from {_imported_from}, not from FBC_PACKAGE_ROOT={PACKAGE_ROOT}")

ASSETS_DIR = PACKAGE_ROOT / PACKAGE_NAME / "envs" / "robotics" / "assets"
FETCH_ASSETS_DIR = ASSETS_DIR / "fetch"
