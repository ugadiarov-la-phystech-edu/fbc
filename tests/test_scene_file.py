"""FetchBlockConstructionEnv writes the scene it generates into the Fetch assets folder,
where the scene's includes resolve, and must delete it however construction ends."""
import pytest

from fbc_testlib import backend, scenarios
from fbc_testlib.bootstrap import FETCH_ASSETS_DIR

pytestmark = pytest.mark.skipif(
    backend.IS_REFERENCE, reason="the reference copy is the original code, which leaves the "
                                 "scene file behind when construction fails")

if not backend.IS_REFERENCE:
    from fetch_block_construction.envs.robotics import fetch_env
    from fetch_block_construction.envs.robotics.fetch import construction


class Sentinel(Exception):
    pass


def _raise_sentinel(*args, **kwargs):
    raise Sentinel


@pytest.fixture
def new_scene_files():
    """Returns the names of the XML files created in the Fetch assets folder since the test
    started; deletes them afterwards, so a failing test leaves the folder as it found it."""
    before = set(FETCH_ASSETS_DIR.glob("*.xml"))

    def created():
        return sorted(p.name for p in set(FETCH_ASSETS_DIR.glob("*.xml")) - before)

    yield created
    for name in created():
        (FETCH_ASSETS_DIR / name).unlink()


def test_a_constructed_env_leaves_no_scene_file(new_scene_files):
    env = scenarios.make(2)
    env.reset()
    assert new_scene_files() == []


def test_a_failure_in_the_env_setup_leaves_no_scene_file(new_scene_files):
    """The registered Np observation type fails in RobotEnv.__init__ (as with mujoco-py)."""
    with pytest.raises(AttributeError, match="shape"):
        scenarios.make(1, obs_type="np")
    assert new_scene_files() == []


def test_a_model_that_fails_to_load_leaves_no_scene_file(new_scene_files, monkeypatch):
    monkeypatch.setattr(construction, "generate_xml", lambda num_blocks: "<mujoco><worldbody>")
    with pytest.raises(Exception, match="XML parse error"):
        scenarios.make(1)
    assert new_scene_files() == []


def test_a_failure_in_generating_the_scene_leaves_no_scene_file(new_scene_files, monkeypatch):
    monkeypatch.setattr(construction, "generate_xml", _raise_sentinel)
    with pytest.raises(Sentinel):
        scenarios.make(1)
    assert new_scene_files() == []


def test_the_original_error_reaches_the_caller(new_scene_files, monkeypatch):
    monkeypatch.setattr(fetch_env.FetchEnv, "__init__", _raise_sentinel)
    with pytest.raises(Sentinel):
        scenarios.make(1)
    assert new_scene_files() == []
