# Fetch Block Construction
Gym environments in which a Fetch robot arm arranges cubic blocks on a table into a goal
configuration. This is a port of
[maltemosbach/fetch-block-construction](https://github.com/maltemosbach/fetch-block-construction),
which runs on mujoco-py 2.1, to MuJoCo 4.1.

- 1 to 17 blocks, placed at random collision-free positions on the table at every reset.
- A goal is a target position for every block.
- Preset goal configurations: a single tower, a pyramid, several towers, or a random
  choice among the three for each episode.

## Installation
From the project root: `pip install -e .`

This installs `gym` 0.17.3, with its `obs, reward, done, info` step API, and `mujoco` 4.1.
It is tested with Python 3.11.

This branch runs on the official MuJoCo Python bindings (`mujoco` 4.1) instead of
mujoco-py 2.1; no MuJoCo binaries or licence key are needed. `env.sim` keeps the
mujoco-py interface (`sim.model`, `sim.data.get_site_xpos(...)`, `sim.get_state()`, ...)
through `fetch_block_construction/envs/robotics/mujoco_compat.py`, which also reproduces
MuJoCo 2.1 behaviour that later versions changed. It also provides the random-noise part
of `mujoco_py.modder.TextureModder` (`mujoco_compat.TextureModder`). On Linux without a display, rendering
uses EGL by default (set `MUJOCO_GL` to choose another backend). The unused
`envs/robotics/hand` modules, which built on `gym.envs.robotics` and therefore on
mujoco-py, have been removed.

How close the port is to mujoco-py 2.1, and what still differs, is measured by the test
suite and summarised in [tests/PARITY.md](tests/PARITY.md).

MuJoCo 4.1 simulates the environments a little differently from 2.1. Each simulation
runs in one of three physics modes:

- `native` (default): plain MuJoCo 4.1, the fastest. Scripted tasks still succeed, but
  trajectories drift from 2.1's (the gripper's weld pulls differently, for example).
- `standard`: MuJoCo 2.1's weld rows, contact margins, convex collider and in-place
  input updates are restored on every physics step, but box-box contacts come from
  MuJoCo 4.1. Blocks rest at the correct depth instead of 2.1's doubled one (a 2.1 bug
  fixed in MuJoCo 3.4.0), a few tenths of a millimetre higher.
- `exact`: `standard` plus MuJoCo 2.1's box-box collider. It is the closest to mujoco-py
  2.1 and the slowest. Use it when results must match mujoco-py 2.1, for example to
  evaluate policies trained with it.

Choose with the environment variable `FBC_PHYSICS=native|standard|exact`, set before
starting Python so that subprocesses inherit it, or per simulation with
`MjSim(model, physics=...)`. Setting `mujoco_compat.PHYSICS` in code changes the default
only in that process, not in workers that re-import the module.
`FBC_EMULATE_MUJOCO21_BOXBOX_DEPTH=1` and `mujoco_compat.EMULATE_MUJOCO21_BOXBOX_DEPTH = True`,
the switches these modes replace, still select `exact`, with a deprecation warning; turned
off they give the new default, `native` (the previous default is `standard`).
A model serves one of `native` or the 2.1 modes, because the convex collider is a flag
of the model: load it again to simulate it in the other.

## Usage
```python
import gym
import fetch_block_construction  # registers the environments

env = gym.make("FetchBlockConstruction_3Blocks_SparseReward_DictstateObs_42Rendersize_TrueStackonly_SingletowerCase-v1")
obs = env.reset()
obs, reward, done, info = env.step(env.action_space.sample())
```

Environment IDs have the form
`FetchBlockConstruction_{N}Blocks_{Reward}Reward_{Obs}Obs_{Size}Rendersize_{StackOnly}Stackonly_{Case}Case-v1`:

| Part | Values | Meaning |
|---|---|---|
| `N` | 1–17 | Number of blocks; an episode lasts 50 × `N` steps. IDs up to 24 are registered, but more than 17 blocks fail on `reset()`. |
| `Reward` | `Sparse`, `Incremental`, `Dense`, `Block1Only` | See below. |
| `Obs` | `Dictstate` | A dict of `observation`, `achieved_goal` and `desired_goal`. `Dictimage` (the dict with a camera image in `observation`) and `Np` (one array of gripper state and image) are registered too, but they come from the single-object Fetch environments and fail here, as they did with mujoco-py. |
| `Size` | 42, 84 | Meant for the image observations; no effect, since `env.render(mode="rgb_array")` always returns 800×800. |
| `StackOnly` | `True`, `False` | Single tower only: `True` builds every block into one tower on the table. `False` places the blocks at random, stacking those that land within 7.1 cm of each other, and in half of the episodes lifts the first block up to 0.45 m above the table. |
| `Case` | `Singletower`, `Pyramid`, `Multitower`, `All` | The goal configuration. `All` picks one of the three for each episode with NumPy's global random generator, so `env.seed()` does not fix it. |

The action is four numbers in [-1, 1]: the gripper's displacement along x, y and z (up to
5 cm per step) and the opening of its fingers; the gripper's orientation is fixed.
`observation` holds the gripper's position, velocity and finger state, then for every block
its position, position relative to the gripper, rotation, and linear and angular velocity
(10 + 15 × `N` numbers). `achieved_goal` holds the block positions and the gripper position,
`desired_goal` the block targets followed by three zeros.

A block is placed when it is within 5 cm of its target; `info["is_success"]` is true when
every block is placed. The rewards:

- `Sparse`: -1 until every block is placed, then 1 if the gripper is more than 10 cm from
  every target and 0 otherwise.
- `Incremental`: minus the number of blocks not yet placed, then as `Sparse`.
- `Dense`: `Incremental` minus 0.01 times the distance from the gripper to the target of the
  next block to place.
- `Block1Only`: -1 until the first block is placed, then 0.

## Tests
`pip install -e .[test]`, then `python -m pytest`. The goldens in `tests/golden/` were
recorded with mujoco-py 2.1 (`tests/record_goldens.py`, run under the original code);
`python tests/parity_report.py --keys` prints the measured differences. Tests that
differ from 2.1 for a known reason are reported as expected failures, with the reason;
which ones depends on the physics mode `FBC_PHYSICS` selects (see
`tests/fbc_testlib/tolerances.py`). `tests/test_pinned.py` pins those probes to the
port's own recorded output in that mode.

### Credits
Initial stack environment code based on
[gym-fetch-stack](https://github.com/CDMCH/gym-fetch-stack).


### Citation
If you find this code useful, please cite:

    @inproceedings{li19relationalrl,
      Author = {Li, Richard and
      Jabri, Allan and Darrell, Trevor and Agrawal, Pulkit},
      Title = {Towards Practical Multi-object Manipulation using Relational Reinforcement Learning},
      Booktitle = {ICRA},
      Year = {2020}
    }
