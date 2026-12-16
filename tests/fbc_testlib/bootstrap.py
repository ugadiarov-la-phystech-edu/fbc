"""Select which copy of ``fetch_block_construction`` is under test.

``FBC_PACKAGE_ROOT`` names a directory that contains the ``fetch_block_construction``
package (the reference checkout or the port). It defaults to the repository that
holds this test suite.
"""
import os
import pathlib
import sys
import warnings

TESTS_DIR = pathlib.Path(__file__).resolve().parent.parent
REPO_ROOT = TESTS_DIR.parent
PACKAGE_ROOT = pathlib.Path(os.environ.get("FBC_PACKAGE_ROOT", REPO_ROOT)).resolve()

# gym 0.17 and old numpy idioms emit deprecation noise that hides real output.
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*Box bound precision lowered.*")

if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(1, str(TESTS_DIR))

import fetch_block_construction  # noqa: E402  (registers the gym envs)

_imported_from = pathlib.Path(fetch_block_construction.__file__).resolve()
if PACKAGE_ROOT not in _imported_from.parents:
    raise RuntimeError(
        f"fetch_block_construction was imported from {_imported_from}, "
        f"not from FBC_PACKAGE_ROOT={PACKAGE_ROOT}")

ASSETS_DIR = PACKAGE_ROOT / "fetch_block_construction" / "envs" / "robotics" / "assets"
FETCH_ASSETS_DIR = ASSETS_DIR / "fetch"
