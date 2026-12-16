"""Probes for time integration: env construction, reset, single steps, rollouts, full tasks."""
import numpy as np

from fbc_testlib import backend, goldens, scenarios
from fbc_testlib.goldens import KeyResult, Tol
from fbc_testlib.registry import register, register_inputs
from fetch_block_construction.envs.robotics import rotations

# --------------------------------------------------------------------------------------
# Construction and reset
# --------------------------------------------------------------------------------------


def _obs_dict(obs):
    return {k: np.array(v) for k, v in obs.items()}


def init_state(num_blocks):
    env = scenarios.make_unwrapped(num_blocks)
    sim = env.sim
    out = {
        "construct": {
            "initial_gripper_xpos": np.array(env.initial_gripper_xpos),
            "height_offset": np.array(env.height_offset),
            "initial_state_qpos": np.array(env.initial_state.qpos),
            "initial_state_qvel": np.array(env.initial_state.qvel),
            "initial_state_time": np.array(env.initial_state.time),
            "full_state": backend.get_full_state(sim),
            "weld_relpose": backend.weld_relpose(sim),
        }
    }
    for seed in (0, 1, 2):
        obs = scenarios.reset(env, seed)
        out[f"reset{seed}"] = {
            "obs": _obs_dict(obs),
            "goal": np.array(env.goal),
            "full_state": backend.get_full_state(sim),
        }
    return out


for _n in (1, 2, 3, 5):
    register(f"init_n{_n}", "init", lambda n=_n: init_state(n))


# --------------------------------------------------------------------------------------
# Single steps from recorded states
# --------------------------------------------------------------------------------------

STEP_SOURCES = {
    # name: (num_blocks, kind, seed, steps, every)
    "stack2": (2, "controller", 0, 190, 5),
    "stack3": (3, "controller", 1, 285, 9),
    "random3": (3, "random", 4, 30, 3),
}


def generate_step_states(source):
    """Reference only: states visited by a real episode, captured before env.step."""
    num_blocks, kind, seed, steps, every = STEP_SOURCES[source]
    env = scenarios.make_unwrapped(num_blocks, stack_only=True)
    obs = scenarios.reset(env, seed)
    captured = {}

    def capture(t, obs, action, phase):
        if t % every == 0:
            captured[f"s{len(captured):03d}"] = {
                "state": backend.get_full_state(env.sim),
                "goal": np.array(env.goal),
                "action": np.array(action, dtype=float),
                "phase": np.array(phase),
                "t": np.array(t),
            }

    if kind == "controller":
        scenarios.run_controller(env, obs, steps, record_states=capture)
    else:
        for t, action in enumerate(scenarios.script_random(seed, steps)):
            capture(t, obs, action, "random")
            obs, _, _, _ = env.step(action)
    return {"num_blocks": np.array(num_blocks), "states": captured}


def _unflatten_states(flat):
    """Rebuild {sNNN: {state: {...}, goal, action}} from a flat inputs golden."""
    states = {}
    for key, value in flat.items():
        parts = key.split(goldens.SEP)
        if parts[0] != "states":
            continue
        node = states.setdefault(parts[1], {})
        for p in parts[2:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return dict(sorted(states.items()))


def load_step_inputs(source):
    flat = goldens.load(f"inputs__step_{source}")
    return int(flat["num_blocks"]), _unflatten_states(flat)


def step_raw(source):
    """One mj_step (one substep) from each recorded state, outside the env logic."""
    num_blocks, states = load_step_inputs(source)
    env = scenarios.make_unwrapped(num_blocks, stack_only=True)
    sim = env.sim
    out = {}
    for key, rec in states.items():
        backend.inject_state(sim, rec["state"])
        pre = backend.contact_summary(sim)
        backend.step_raw(sim, 1)
        out[key] = {
            "qpos": backend.data_field(sim, "qpos"),
            "qvel": backend.data_field(sim, "qvel"),
            "qacc": backend.data_field(sim, "qacc"),
            "contacts": pre,
            "ncon": np.array(backend.raw(sim)[1].ncon),
        }
    return out


def step_env(source):
    """One env.step (20 substeps plus observation and reward) from each recorded state."""
    num_blocks, states = load_step_inputs(source)
    env = scenarios.make_unwrapped(num_blocks, stack_only=True)
    sim = env.sim
    out = {}
    for key, rec in states.items():
        backend.inject_state(sim, rec["state"])
        env.goal = np.array(rec["goal"])
        obs, reward, done, info = env.step(np.array(rec["action"]))
        out[key] = {
            "obs": _obs_dict(obs),
            "reward": np.array(reward, dtype=float),
            "done": np.array(done),
            "is_success": np.array(bool(info["is_success"])),
            "full_state": backend.get_full_state(sim),
        }
    return out


def _split_block_rotations(flat):
    """Replace each observation by its non-rotation entries plus block rotation matrices.

    Blocks report orientation as Euler angles, which jump by up to 2*pi between nearly
    equal rotations (wrap-around, gimbal flips); as matrices they compare smoothly.
    """
    out = {}
    for key, value in flat.items():
        if not key.endswith("observation") or value.dtype.kind != "f":
            out[key] = value
            continue
        num_blocks = (value.shape[-1] - scenarios.OBS_ROBOT) // scenarios.OBS_BLOCK
        rot = np.zeros(value.shape[-1], dtype=bool)
        for i in range(num_blocks):
            start = scenarios.OBS_ROBOT + scenarios.OBS_BLOCK * i + 6
            rot[start:start + 3] = True
        out[key] = value[..., ~rot]
        euler = value[..., rot].reshape(value.shape[:-1] + (num_blocks, 3))
        out[key + "_block_rotmat"] = rotations.euler2mat(euler)
    return out


def compare_observations(actual, golden, policy):
    return goldens.compare(_split_block_rotations(actual), _split_block_rotations(golden), policy)


for _src in STEP_SOURCES:
    register_inputs(f"step_{_src}", lambda s=_src: generate_step_states(s))
    register(f"step_raw_{_src}", "step", lambda s=_src: step_raw(s))
    register(f"step_env_{_src}", "env_step", lambda s=_src: step_env(s), compare=compare_observations)


# --------------------------------------------------------------------------------------
# Open-loop rollouts
# --------------------------------------------------------------------------------------

ROLLOUTS = {
    # name: (category, num_blocks, seed, actions)
    "zero": ("rollout", 2, 0, scenarios.script_zero),
    "axes": ("rollout", 1, 1, scenarios.script_axes),
    "gripper": ("rollout", 1, 2, scenarios.script_gripper),
    "out_of_range": ("rollout", 1, 3, scenarios.script_out_of_range),
    "table_press": ("rollout_contact", 1, 0, scenarios.script_table_press),
    "random": ("rollout_contact", 2, 5, lambda: scenarios.script_random(5, 40)),
}


def rollout(name):
    _, num_blocks, seed, actions_fn = ROLLOUTS[name]
    env = scenarios.make_unwrapped(num_blocks)
    obs = scenarios.reset(env, seed)
    trace = {"observation": [obs["observation"]], "achieved_goal": [obs["achieved_goal"]],
             "reward": [], "is_success": []}
    for action in actions_fn():
        obs, reward, _, info = env.step(np.array(action, dtype=float))
        trace["observation"].append(obs["observation"])
        trace["achieved_goal"].append(obs["achieved_goal"])
        trace["reward"].append(float(reward))
        trace["is_success"].append(bool(info["is_success"]))
    out = {k: np.array(v) for k, v in trace.items()}
    out["final_state"] = backend.get_full_state(env.sim)
    return out


for _name, (_cat, *_rest) in ROLLOUTS.items():
    register(f"rollout_{_name}", _cat, lambda n=_name: rollout(n), compare=compare_observations)


# --------------------------------------------------------------------------------------
# Closed-loop task: scripted stacking
# --------------------------------------------------------------------------------------

TASKS = {
    # name: (num_blocks, case, stack_only, seed)
    "n1_tower_s0": (1, "Singletower", True, 0),
    "n1_tower_s1": (1, "Singletower", True, 1),
    "n2_tower_s0": (2, "Singletower", True, 0),
    "n2_tower_s1": (2, "Singletower", True, 1),
    "n3_tower_s0": (3, "Singletower", True, 0),
    "n3_tower_s2": (3, "Singletower", True, 2),
    "n3_multi_s0": (3, "Multitower", False, 0),
    "n3_multi_s2": (3, "Multitower", False, 2),
    "n4_tower_s0": (4, "Singletower", True, 0),
    "n4_multi_s0": (4, "Multitower", False, 0),
}
STEPS_PER_BLOCK = 95


def task(name):
    num_blocks, case, stack_only, seed = TASKS[name]
    env = scenarios.make_unwrapped(num_blocks, reward_type="sparse", stack_only=stack_only, case=case)
    obs = scenarios.reset(env, seed)
    final_obs, trace = scenarios.run_controller(env, obs, STEPS_PER_BLOCK * num_blocks)
    success = trace["is_success"]
    first = np.nonzero(success)[0]
    blocks = final_obs["achieved_goal"][:-3].reshape(-1, 3)
    goals = final_obs["desired_goal"][:-3].reshape(-1, 3)
    return {
        "goal": np.array(env.goal),
        "reward": trace["reward"],
        "is_success": success,
        "final_success": np.array(bool(success[-1])),
        "final_reward": np.array(trace["reward"][-1]),
        "first_success_step": np.array(int(first[0]) if len(first) else -1),
        "final_blocks": blocks,
        "final_block_error": np.linalg.norm(blocks - goals, axis=1),
        "grip": trace["grip"],
    }


TASK_TOL = {
    "goal": 2e-3,             # goals depend on the gripper start pose, i.e. on physics
    "final_blocks": 5e-3,     # metres
    "first_success_step": 5,  # env steps
    "reward_agreement": 0.95,  # fraction of steps with the same reward
}


def compare_task(actual, golden, policy):
    """Outcome-level comparison: the same task result, not the same trajectory."""
    if policy.default.exact:
        return goldens.compare(actual, golden, policy)
    results = []
    for key in ("final_success", "final_reward"):
        results.append(goldens.compare_key(key, actual[key], golden[key], goldens.EXACT))
    for key in ("goal", "final_blocks"):
        results.append(goldens.compare_key(key, actual[key], golden[key], Tol(atol=TASK_TOL[key])))
    a, g = int(actual["first_success_step"]), int(golden["first_success_step"])
    ok = (a == -1) == (g == -1) and abs(a - g) <= TASK_TOL["first_success_step"]
    results.append(KeyResult("first_success_step", Tol(atol=TASK_TOL["first_success_step"]), ok,
                             float(abs(a - g)), 0.0, "" if ok else f"actual {a} vs golden {g}"))
    agree = float(np.mean(actual["reward"] == golden["reward"])) if actual["reward"].shape == golden["reward"].shape else 0.0
    ok = agree >= TASK_TOL["reward_agreement"]
    results.append(KeyResult("reward_agreement", Tol(atol=1 - TASK_TOL["reward_agreement"]), ok,
                             1.0 - agree, 0.0, "" if ok else f"rewards agree on {agree:.1%} of steps"))
    return results


for _name in TASKS:
    register(f"task_{_name}", "task", lambda n=_name: task(n), compare=compare_task)
