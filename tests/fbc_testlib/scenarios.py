"""Environment factories, open-loop action scripts and a scripted stacking controller."""
import numpy as np

from fbc_testlib import bootstrap  # noqa: F401
import gym

REWARD_TYPES = ("sparse", "dense", "incremental", "block1only")
OBS_TYPES = ("dictimage", "np", "dictstate")
CASES = ("Singletower", "Pyramid", "Multitower", "All")


def env_id(num_blocks, reward_type="sparse", obs_type="dictstate", render_size=42,
           stack_only=False, case="Singletower"):
    parts = [num_blocks, reward_type, obs_type, render_size, stack_only, case]
    parts = [p.title() if isinstance(p, str) else p for p in parts]
    return ("FetchBlockConstruction_{}Blocks_{}Reward_{}Obs_{}Rendersize_{}Stackonly_{}Case-v1"
            .format(*parts))


def make(num_blocks, **kwargs):
    """gym.make, so the TimeLimit wrapper and registered kwargs are exercised."""
    return gym.make(env_id(num_blocks, **kwargs))


def make_unwrapped(num_blocks, **kwargs):
    return make(num_blocks, **kwargs).unwrapped


def reset(env, seed):
    env.seed(seed)
    return env.reset()


# --------------------------------------------------------------------------------------
# Open-loop action scripts. Each returns an (n, 4) float array.
# --------------------------------------------------------------------------------------

def script_zero(n=30):
    return np.zeros((n, 4))


def script_axes(steps=6):
    actions = []
    for axis in range(3):
        for sign in (1.0, -1.0):
            a = np.zeros(4)
            a[axis] = sign
            actions += [a] * steps
    return np.array(actions)


def script_gripper():
    open_, close = np.array([0, 0, 0, 1.0]), np.array([0, 0, 0, -1.0])
    return np.array([open_] * 5 + [close] * 10 + [open_] * 5 + [np.array([0, 0, 0, 0.3])] * 3)


def script_table_press():
    down = np.array([0, 0, -1.0, -1.0])
    side = np.array([0.5, -0.5, -1.0, -1.0])
    return np.array([down] * 12 + [side] * 6 + [np.array([0, 0, 1.0, 1.0])] * 4)


def script_random(seed, n=40, scale=1.0):
    rng = np.random.RandomState(seed)
    return rng.uniform(-scale, scale, size=(n, 4))


def script_out_of_range(seed=0, n=12):
    """Actions outside [-1, 1]; the env clips them."""
    rng = np.random.RandomState(seed)
    return rng.uniform(-3.0, 3.0, size=(n, 4))


# --------------------------------------------------------------------------------------
# Closed-loop controller.
# --------------------------------------------------------------------------------------

OBS_ROBOT = 10   # grip_pos(3), gripper_state(2), grip_velp(3), gripper_vel(2)
OBS_BLOCK = 15   # pos(3), rel_pos(3), rot(3), velp(3), velr(3)


def grip_pos(obs):
    return np.asarray(obs["observation"][0:3])


def block_pos(obs, i):
    start = OBS_ROBOT + OBS_BLOCK * i
    return np.asarray(obs["observation"][start:start + 3])


def block_goal(obs, i):
    return np.asarray(obs["desired_goal"][3 * i:3 * i + 3])


class StackingController:
    """Pick each block in index order and put it on its goal, then move the gripper away.

    Index order works for every goal layout the env generates: lower blocks always
    come before the blocks that rest on them.
    """

    GAIN = 10.0
    OPEN, CLOSE = 1.0, -1.0

    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.block = 0
        self.phase = "above_block"
        self.timer = 0
        self.safe_z = None

    def _move(self, current, target, gripper):
        action = np.zeros(4)
        action[:3] = np.clip(self.GAIN * (target - current), -1.0, 1.0)
        action[3] = gripper
        return action

    def _next(self, phase):
        self.phase = phase
        self.timer = 0

    def __call__(self, obs):
        self.timer += 1
        g = grip_pos(obs)
        if self.block >= self.num_blocks:
            goals = np.array([block_goal(obs, i) for i in range(self.num_blocks)])
            park = goals.mean(axis=0) + np.array([-0.12, 0.0, 0.22])
            return self._move(g, park, self.OPEN)

        b = block_pos(obs, self.block)
        goal = block_goal(obs, self.block)
        if self.safe_z is None:
            # Fixed per block: clear of every goal and every block before the pick.
            heights = [block_goal(obs, i)[2] for i in range(self.num_blocks)]
            heights += [block_pos(obs, i)[2] for i in range(self.num_blocks)]
            self.safe_z = max(heights) + 0.12
        safe_z = self.safe_z

        if self.phase == "above_block":
            target = np.array([b[0], b[1], safe_z])
            if np.linalg.norm(target - g) < 0.01 or self.timer > 25:
                self._next("descend")
            return self._move(g, target, self.OPEN)
        if self.phase == "descend":
            target = np.array([b[0], b[1], b[2]])
            if np.linalg.norm(target - g) < 0.006 or self.timer > 20:
                self._next("grasp")
            return self._move(g, target, self.OPEN)
        if self.phase == "grasp":
            if self.timer > 6:
                self._next("lift")
            return self._move(g, g, self.CLOSE)
        if self.phase == "lift":
            target = np.array([g[0], g[1], safe_z])
            if abs(target[2] - g[2]) < 0.01 or self.timer > 20:
                self._next("carry")
            return self._move(g, target, self.CLOSE)
        if self.phase == "carry":
            offset = b - g  # where the held block sits relative to the grip
            target = np.array([goal[0], goal[1], safe_z]) - np.array([offset[0], offset[1], 0.0])
            if np.linalg.norm((target - g)[:2]) < 0.004 or self.timer > 30:
                self._next("lower")
            return self._move(g, target, self.CLOSE)
        if self.phase == "lower":
            offset = b - g
            target = goal - offset + np.array([0, 0, 0.004])
            if abs(target[2] - g[2]) < 0.004 or self.timer > 25:
                self._next("release")
            return self._move(g, target, self.CLOSE)
        if self.phase == "release":
            if self.timer > 5:
                self._next("retreat")
            return self._move(g, g, self.OPEN)
        if self.phase == "retreat":
            target = np.array([g[0], g[1], safe_z])
            if abs(target[2] - g[2]) < 0.01 or self.timer > 15:
                self.block += 1
                self.safe_z = None
                self._next("above_block")
            return self._move(g, target, self.OPEN)
        raise AssertionError(self.phase)


def run_controller(env, obs, max_steps, record_states=None):
    """Run the stacking controller on an unwrapped env.

    ``record_states`` is an optional callback ``(step_index, obs, action)`` called
    before each env.step.
    """
    controller = StackingController(env.num_blocks)
    trace = {"reward": [], "is_success": [], "achieved_goal": [], "grip": [], "action": []}
    for t in range(max_steps):
        action = controller(obs)
        if record_states is not None:
            record_states(t, obs, action, controller.phase)
        obs, reward, done, info = env.step(action)
        trace["reward"].append(float(reward))
        trace["is_success"].append(bool(info["is_success"]))
        trace["achieved_goal"].append(np.array(obs["achieved_goal"]))
        trace["grip"].append(grip_pos(obs))
        trace["action"].append(action)
    return obs, {k: np.array(v) for k, v in trace.items()}
