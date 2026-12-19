"""Probes for code that does not touch the simulator: registration, XML generation,
colours, rotations, rewards and goal sampling. They must match exactly on both backends."""
import json

import numpy as np

from fbc_testlib import bootstrap  # noqa: F401
from fbc_testlib.registry import register
from gym.envs.registration import registry as gym_registry
from gym.utils import seeding

from fbc.envs.robotics import rotations, fetch_env
from fbc.envs.robotics.fetch import colors
from fbc.envs.robotics.fetch.xml import generate_xml
from fbc.envs.robotics.fetch.construction import FetchBlockConstructionEnv

CATEGORY = "pure"

# A representative gripper start pose and table height (values from the reference env);
# goal sampling is tested with these injected so it does not depend on physics.
GRIPPER_XPOS = np.array([1.34193265, 0.74910037, 0.53472272])
HEIGHT_OFFSET = 0.42469975


def capture(fn, *args, **kwargs):
    """Run fn and return its value, or the exception class name if it raises."""
    try:
        value = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001  (the exception type is the observation)
        return {"error": type(exc).__name__}
    if isinstance(value, tuple):
        return {f"item{i}": np.asarray(v, dtype=float) for i, v in enumerate(value)}
    return {"value": np.asarray(value)}


# --------------------------------------------------------------------------------------
def registration():
    specs = sorted((s for s in gym_registry.all() if s.id.startswith("FetchBlockConstruction_")),
                   key=lambda s: s.id)
    return {
        "ids": np.array([s.id for s in specs]),
        "kwargs": np.array([json.dumps(s._kwargs, sort_keys=True) for s in specs]),
        "max_episode_steps": np.array([s.max_episode_steps for s in specs]),
        # without the package name, which the port changed (fetch_block_construction -> fbc)
        "entry_points": np.array(sorted({s.entry_point.split(".", 1)[1] for s in specs})),
        "count": np.array(len(specs)),
    }


def xml_text():
    return {f"n{n}": np.array(generate_xml(n)) for n in range(1, 25)}


def color_lists():
    return {f"n{n}": np.array(colors.get_colors(n)) for n in (1, 2, 6, 7, 17, 24, 100)}


# --------------------------------------------------------------------------------------
def _rotation_inputs():
    rng = np.random.RandomState(0)
    eulers = rng.uniform(-np.pi, np.pi, size=(40, 3))
    edge = np.array([[0, 0, 0], [0, np.pi / 2, 0], [0, -np.pi / 2, 0], [np.pi, 0, 0],
                     [0.3, np.pi / 2, -0.2], [np.pi, np.pi, np.pi]], dtype=float)
    eulers = np.concatenate([eulers, edge])
    quats = rng.normal(size=(40, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    quats = np.concatenate([quats, [[1, 0, 0, 0], [0, 1, 0, 0], [-1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]]])
    return rng, eulers, quats


def rotation_functions():
    rng, eulers, quats = _rotation_inputs()
    mats = rotations.quat2mat(quats)
    vecs = rng.normal(size=(len(quats), 3))
    out = {
        "euler2mat": capture(rotations.euler2mat, eulers),
        "euler2quat": capture(rotations.euler2quat, eulers),
        "mat2euler": capture(rotations.mat2euler, mats),
        "mat2quat": capture(rotations.mat2quat, mats),
        "quat2euler": capture(rotations.quat2euler, quats),
        "quat2mat": capture(rotations.quat2mat, quats),
        "quat2mat_zero": capture(rotations.quat2mat, np.zeros(4)),
        "subtract_euler": capture(rotations.subtract_euler, eulers, eulers[::-1].copy()),
        "quat_conjugate": capture(rotations.quat_conjugate, quats),
        "quat_mul_batch": capture(rotations.quat_mul, quats, quats[::-1].copy()),
        "quat_mul_single": capture(rotations.quat_mul, quats[0], quats[1]),
        "quat_identity": capture(rotations.quat_identity),
        "euler2point_euler": capture(rotations.euler2point_euler, eulers),
        "euler2point_euler_single": capture(rotations.euler2point_euler, eulers[0]),
        "normalize_angles": capture(rotations.normalize_angles, eulers * 3.0),
        "normalize_angles_empty": capture(rotations.normalize_angles, np.zeros(0)),
        "round_to_straight_angles": capture(rotations.round_to_straight_angles, eulers),
        "get_parallel_rotations": capture(rotations.get_parallel_rotations),
    }
    pe = rotations.euler2point_euler(eulers)
    out["point_euler2euler"] = capture(rotations.point_euler2euler, pe)
    pq = capture(rotations.quat2point_quat, quats)
    out["quat2point_quat"] = pq
    if "value" in pq:
        out["point_quat2quat"] = capture(rotations.point_quat2quat, pq["value"][:, [0, 1, 2, 3, 4]])
    out["quat_rot_vec"] = {f"i{i}": capture(rotations.quat_rot_vec, quats[i], vecs[i]) for i in range(8)}
    out["quat2axisangle"] = {f"i{i}": capture(rotations.quat2axisangle, quats[i]) for i in range(len(quats))}
    return out


# --------------------------------------------------------------------------------------
def _stub(cls, **attrs):
    obj = cls.__new__(cls)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def _reward_inputs(num_blocks, batch, seed):
    rng = np.random.RandomState(seed)
    goal = rng.uniform(-0.3, 0.3, size=(batch, 3 * num_blocks + 3)) + np.tile([1.3, 0.75, 0.45], num_blocks + 1)
    goal[:, -3:] = 0.0
    achieved = goal.copy()
    for b in range(num_blocks):
        placed = rng.rand(batch) < 0.6
        noise = np.where(placed[:, None], rng.uniform(-0.02, 0.02, (batch, 3)), rng.uniform(0.06, 0.3, (batch, 3)))
        achieved[:, 3 * b:3 * b + 3] += noise
    # Gripper position: far from every goal, or right on one of them.
    far = rng.rand(batch) < 0.5
    near_block = rng.randint(num_blocks, size=batch)
    for i in range(batch):
        if far[i]:
            achieved[i, -3:] = goal[i, :3] + np.array([0.0, 0.0, 0.5])
        else:
            achieved[i, -3:] = goal[i, 3 * near_block[i]:3 * near_block[i] + 3] + rng.uniform(-0.02, 0.02, 3)
    # A few rows exactly at the threshold distance.
    achieved[0, 0:3] = goal[0, 0:3] + np.array([0.05, 0.0, 0.0])
    return achieved, goal


def rewards(num_blocks):
    achieved, goal = _reward_inputs(num_blocks, batch=48, seed=num_blocks)
    out = {"inputs": {"achieved": achieved, "goal": goal}}
    for reward_type in ("sparse", "dense", "incremental", "block1only", "bogus"):
        env = _stub(FetchBlockConstructionEnv, num_blocks=num_blocks, distance_threshold=0.05,
                    reward_type=reward_type)
        rows = [capture(env.compute_reward, achieved[i], goal[i], {}) for i in range(len(goal))]
        out[reward_type] = {
            "single": {f"r{i}": r for i, r in enumerate(rows)},
            "batch": capture(env.compute_reward, achieved, goal, {}),
        }
    env = _stub(FetchBlockConstructionEnv, num_blocks=num_blocks, distance_threshold=0.05, reward_type="sparse")
    out["is_success"] = np.array([env._is_success(achieved[i], goal[i]) for i in range(len(goal))])
    out["subgoal_distances"] = np.array(env.subgoal_distances(achieved, goal))
    out["gripper_far"] = np.asarray(env.gripper_pos_far_from_goals(achieved, goal))
    return out


def base_fetch_rewards():
    rng = np.random.RandomState(7)
    a = rng.uniform(-0.1, 0.1, size=(32, 3))
    g = rng.uniform(-0.1, 0.1, size=(32, 3))
    out = {"goal_distance": fetch_env.goal_distance(a, g)}
    for reward_type in ("sparse", "dense", "other"):
        env = _stub(fetch_env.FetchEnv, distance_threshold=0.05, reward_type=reward_type)
        out[reward_type] = capture(env.compute_reward, a, g, {})
        out[f"{reward_type}_success"] = capture(env._is_success, a, g)
    return out


# --------------------------------------------------------------------------------------
def goal_sampling(case, stack_only):
    out = {}
    for num_blocks in (1, 2, 3, 4, 5, 6, 7, 10, 17):
        env = _stub(FetchBlockConstructionEnv, num_blocks=num_blocks, case=case, stack_only=stack_only,
                    initial_gripper_xpos=GRIPPER_XPOS.copy(), height_offset=HEIGHT_OFFSET,
                    target_range=0.15, target_offset=0.0, target_in_the_air=True,
                    np_random=seeding.np_random(100 + num_blocks)[0])
        np.random.seed(num_blocks)  # case "All" draws the layout from the global RNG
        samples = [capture(env._sample_goal) for _ in range(12)]
        out[f"n{num_blocks}"] = {f"s{i}": s for i, s in enumerate(samples)}
        out[f"n{num_blocks}_rng_after"] = np.array(env.np_random.randint(0, 2 ** 31 - 1, size=4))
    return out


def goal_sampling_invalid_cases():
    out = {}
    for case in ("Togethertower", "PickAndPlace", "Bogus"):
        env = _stub(FetchBlockConstructionEnv, num_blocks=3, case=case, stack_only=False,
                    initial_gripper_xpos=GRIPPER_XPOS.copy(), height_offset=HEIGHT_OFFSET,
                    target_range=0.15, target_offset=0.0, target_in_the_air=True,
                    np_random=seeding.np_random(5)[0])
        out[case] = capture(env._sample_goal)
    return out


def base_fetch_goal_sampling():
    out = {}
    for has_object in (True, False):
        for in_air in (True, False):
            env = _stub(fetch_env.FetchEnv, has_object=has_object, target_in_the_air=in_air,
                        initial_gripper_xpos=GRIPPER_XPOS.copy(), height_offset=HEIGHT_OFFSET,
                        target_range=0.15, target_offset=np.array([0.4, 0.0, 0.0]),
                        np_random=seeding.np_random(3)[0])
            out[f"object{int(has_object)}_air{int(in_air)}"] = np.array([env._sample_goal() for _ in range(10)])
            out[f"object{int(has_object)}_air{int(in_air)}_batch"] = env.sample_goals(3)["desired_goal"]
    return out


register("pure_registration", CATEGORY, registration)
register("pure_xml_text", CATEGORY, xml_text)
register("pure_colors", CATEGORY, color_lists)
register("pure_rotations", CATEGORY, rotation_functions)
for _n in (1, 2, 3, 5):
    register(f"pure_rewards_n{_n}", CATEGORY, lambda n=_n: rewards(n))
register("pure_base_fetch_rewards", CATEGORY, base_fetch_rewards)
for _case in ("Singletower", "Pyramid", "Multitower", "All"):
    for _so in (False, True):
        register(f"pure_goals_{_case.lower()}_stack{int(_so)}", CATEGORY,
                 lambda c=_case, s=_so: goal_sampling(c, s))
register("pure_goals_invalid_cases", CATEGORY, goal_sampling_invalid_cases)
register("pure_base_fetch_goals", CATEGORY, base_fetch_goal_sampling)
