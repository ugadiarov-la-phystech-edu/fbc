# Fetch Block Construction
- Produce up to 25 blocks, which is the max number supported by Mujoco 1.5
    - Max 17 blocks with uniform sampling of collision-free init positions on the table
- Set novel goal configurations with a goal position vector for each block
- Preset goal configurations
    - Single tower
    - Multiple towers
    - Pyramid
- Randomize block lengths to produce cuboids
- Optional rotational control for action space

## Installation
1. From the project root: 
`pip install -e .`

This branch runs on the official MuJoCo Python bindings (`mujoco` 4.1) instead of
mujoco-py 2.1; no MuJoCo binaries or licence key are needed. `env.sim` keeps the
mujoco-py interface (`sim.model`, `sim.data.get_site_xpos(...)`, `sim.get_state()`, ...)
through `fetch_block_construction/envs/robotics/mujoco_compat.py`, which also reproduces
MuJoCo 2.1 behaviour that later versions changed. On Linux without a display, rendering
uses EGL by default (set `MUJOCO_GL` to choose another backend). The unused
`envs/robotics/hand` modules, which build on `gym.envs.robotics` and therefore on
mujoco-py, are not ported.

How close the port is to mujoco-py 2.1, and what still differs, is measured by the test
suite and summarised in [tests/PARITY.md](tests/PARITY.md). For faster simulation at a
small cost in parity, set
`fetch_block_construction.envs.robotics.mujoco_compat.EMULATE_MUJOCO21_BOXBOX_DEPTH = False`.

## Tests
`pip install -e .[test]`, then `python -m pytest`. The goldens in `tests/golden/` were
recorded with mujoco-py 2.1 (`tests/record_goldens.py`, run under the original code);
`python tests/parity_report.py --keys` prints the measured differences.

## Docker Build
Building the Docker image is optional, but makes it much easier to continuously deploy to EC2, GCP, etc. The Docker image is designed to support `rlkit-relational`. The example scripts there will ask you to input the name of your Docker image.

1. You need a mujoco license file. Move the text license into the root `fetch-block-construction` directory, and rename it as `mjkey.txt`
2. From the project root, run: 
`docker build -t <docker_username>/<image_name>:<image_tag> .`
3. `docker push <docker_username>/<image_name>:<image_tag>`

### Credits
Initial stack environment code based on
[gym-fetch-stack](https://github.com/CDMCH/gym-fetch-stack


### Citation
If you find this code useful, please cite:

    @inproceedings{li19relationalrl,
      Author = {Li, Richard and
      Jabri, Allan and Darrell, Trevor and Agrawal, Pulkit},
      Title = {Towards Practical Multi-object Manipulation using Relational Reinforcement Learning},
      Booktitle = {ICRA},
      Year = {2020}
    }
