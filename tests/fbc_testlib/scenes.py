"""Small MuJoCo scenes and helpers shared by the compat-layer tests (port only)."""

PENDULUM = """
<mujoco>
  <worldbody>
    <geom type="plane" size="1 1 .1"/>
    <body pos="0 0 1"><joint type="hinge" axis="0 1 0" damping=".1"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".02"/>
      <body pos=".3 0 0"><joint type="hinge" axis="0 1 0"/><geom type="sphere" size=".05"/></body>
    </body>
  </worldbody>
</mujoco>"""

RK4_PENDULUM = PENDULUM.replace("<mujoco>", '<mujoco><option integrator="RK4"/>', 1)

BOX_ON_TABLE = """
<mujoco>
  <worldbody>
    <geom name="table" type="box" size=".5 .5 .2" pos="0 0 .2"/>
    <body name="block" pos="0 0 .424"><freejoint/><geom name="block" type="box" size=".025 .025 .025"/></body>
  </worldbody>
</mujoco>"""

# Two equal blocks created 3 cm inside each other, as the environments create theirs.
STACKED = """
<mujoco>
  <worldbody>
    <body pos="0 0 0"><freejoint/><geom type="box" size=".045 .045 .045"/></body>
    <body pos="0 0 .06"><freejoint/><geom type="box" size=".045 .045 .045"/></body>
  </worldbody>
</mujoco>"""

# A gripper held by a mocap weld (as the Fetch robot's), a motor with a control range,
# and a block under the gripper.
CONTROLLED = """
<mujoco>
  <worldbody>
    <geom type="box" size=".5 .5 .2" pos="0 0 .2"/>
    <body name="target" mocap="true" pos="0 0 .5"/>
    <body name="gripper" pos="0 0 .5"><freejoint/>
      <geom type="box" size=".03 .03 .03"/>
      <body pos=".05 0 0"><joint name="finger" type="slide" axis="1 0 0"/>
        <geom type="box" size=".01 .02 .02"/></body>
    </body>
    <body name="block" pos=".2 0 .426"><freejoint/><geom type="box" size=".025 .025 .025"/></body>
  </worldbody>
  <equality><weld body1="target" body2="gripper" solref=".02 1"/></equality>
  <actuator><motor joint="finger" ctrllimited="true" ctrlrange="-1 1"/></actuator>
</mujoco>"""

# Two mesh cubes face to face: 4.1's own collider finds several points, 2.1's one.
_CUBE = ("-.1 -.1 -.1  .1 -.1 -.1  -.1 .1 -.1  .1 .1 -.1  "
         "-.1 -.1 .1  .1 -.1 .1  -.1 .1 .1  .1 .1 .1")
MESH_PAIR = f"""
<mujoco>
  <asset><mesh name="cube" vertex="{_CUBE}"/></asset>
  <worldbody>
    <geom type="mesh" mesh="cube"/>
    <body pos="0 0 .199"><freejoint/><geom type="mesh" mesh="cube"/></body>
  </worldbody>
</mujoco>"""

# Two capsules with a 1 mm margin each: 4.1 adds margins (2 mm), 2.1 took the larger (1 mm).
CAPSULES = """
<mujoco>
  <worldbody>
    <body><freejoint/><geom type="capsule" size=".02" fromto="0 -.1 0 0 .1 0" margin=".001"/></body>
    <body><freejoint/><geom type="capsule" size=".02" fromto="-.1 0 .04 .1 0 .04" margin=".001"/></body>
  </worldbody>
</mujoco>"""


def env_in_mode(monkeypatch, physics, num_blocks=1):
    """A block-construction env (unwrapped) whose simulation runs in mode ``physics``."""
    from fbc_testlib import scenarios
    from fetch_block_construction.envs.robotics import mujoco_compat
    monkeypatch.setattr(mujoco_compat, "PHYSICS", physics)
    return scenarios.make_unwrapped(num_blocks)
