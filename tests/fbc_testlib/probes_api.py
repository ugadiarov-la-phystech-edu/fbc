"""Probes for API behaviour and quirks that downstream code may rely on.

Keys under ``phys/`` hold simulation-derived numbers and get a physics tolerance on the
port; everything else must match exactly.
"""
import os
import pickle

import numpy as np

from fbc_testlib import backend, scenarios
from fbc_testlib.bootstrap import FETCH_ASSETS_DIR
from fbc_testlib.probes_pure import capture
from fbc_testlib.registry import register

CATEGORY = "api"


def _outcome(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return np.array(type(exc).__name__)
    return np.array("ok")


def sim_state_api():
    env = scenarios.make_unwrapped(2)
    scenarios.reset(env, 0)
    sim = env.sim
    for action in scenarios.script_axes(steps=1):
        env.step(action)
    st = sim.get_state()
    out = {
        "type": np.array(type(st).__name__),
        "fields": np.array(list(st._fields)),
        "act_is_none": np.array(st.act is None),
        "udd_state": np.array(repr(st.udd_state)),
        "phys": {"time": np.array(st.time), "qpos": np.array(st.qpos), "qvel": np.array(st.qvel)},
    }
    before = backend.get_full_state(sim)
    for action in scenarios.script_axes(steps=1)[:3]:
        env.step(action)
    sim.set_state(st)
    after = backend.get_full_state(sim)
    # set_state restores time/qpos/qvel only; ctrl, mocap and warm start keep their newer values.
    out["set_state_restores"] = {k: np.array(np.array_equal(before[k], after[k])) for k in sorted(before)}
    out["roundtrip_equal"] = np.array(sim.get_state() == st)
    out["flatten_len"] = np.array(len(st.flatten()))
    return out


def reset_carries_over():
    """reset() restores qpos/qvel but leaves ctrl and mocap from the previous episode."""
    env = scenarios.make_unwrapped(1)
    scenarios.reset(env, 0)
    for action in scenarios.script_gripper()[:8]:
        env.step(action)
    before = backend.get_full_state(env.sim)
    scenarios.reset(env, 1)
    after = backend.get_full_state(env.sim)
    return {
        "qpos_is_initial": np.array(np.array_equal(after["qpos"][:env.sim.model.nq - 7],
                                                   np.array(env.initial_state.qpos)[:env.sim.model.nq - 7])),
        "same_after_reset": {k: np.array(np.array_equal(before[k], after[k])) for k in sorted(before)},
        "phys": {"ctrl": after["ctrl"], "mocap_pos": after["mocap_pos"], "mocap_quat": after["mocap_quat"]},
    }


def forward_and_step_side_effects():
    env = scenarios.make_unwrapped(1)
    scenarios.reset(env, 0)
    sim = env.sim
    _, d = backend.raw(sim)
    env.step(np.array([0.3, -0.2, 0.1, 0.5]))
    sim.forward()
    out = {"forward_sets_warmstart": np.array(np.array_equal(d.qacc_warmstart, d.qacc))}
    env._set_action(np.array([0.3, -0.2, 0.1, 0.5]))
    raw_quat = np.array(d.mocap_quat).copy()
    sim.step()
    out["mocap_quat_was_unnormalized"] = np.array(abs(np.linalg.norm(raw_quat) - 1) > 1e-3)
    out["phys"] = {
        "mocap_quat_after_step": np.array(d.mocap_quat),
        "mocap_quat_norm_after_step": np.array(np.linalg.norm(d.mocap_quat)),
        "time_after_step": np.array(d.time),
    }
    return out


def accessor_semantics():
    env = scenarios.make_unwrapped(2)
    scenarios.reset(env, 0)
    sim = env.sim
    out = {}
    view = sim.data.get_joint_qpos("object0:joint")
    view[0] += 0.125
    out["free_joint_qpos_is_view"] = np.array(sim.data.qpos[sim.model.get_joint_qpos_addr("object0:joint")[0]]
                                              == view[0])
    hinge = sim.data.get_joint_qpos("robot0:shoulder_pan_joint")
    out["hinge_qpos_type"] = np.array(type(hinge).__name__)
    out["slide_qpos_addr"] = np.array(sim.model.get_joint_qpos_addr("robot0:slide0"))
    out["free_qpos_addr"] = np.array(sim.model.get_joint_qpos_addr("object1:joint"))
    out["free_qvel_addr"] = np.array(sim.model.get_joint_qvel_addr("object1:joint"))
    site = sim.data.get_site_xpos("robot0:grip")
    out["site_xpos_shares_memory"] = np.array(np.shares_memory(site, sim.data.site_xpos))
    out["site_xmat_shape"] = np.array(sim.data.get_site_xmat("robot0:grip").shape)
    out["body_xpos_shape"] = np.array(sim.data.body_xpos.shape)
    out["joint_names"] = np.array(sim.model.joint_names)
    out["site_names"] = np.array(sim.model.site_names)
    out["body_names"] = np.array(sim.model.body_names)
    out["geom_names"] = np.array(sim.model.geom_names)
    out["camera_names"] = np.array(sim.model.camera_names)
    out["actuator_names"] = np.array(sim.model.actuator_names)
    out["site_name2id"] = np.array(sim.model.site_name2id("object1"))
    out["body_id2name"] = np.array(sim.model.body_id2name(3))
    out["geom_id2name_unnamed"] = np.array(repr(sim.model.geom_id2name(0)))
    sim.data.set_joint_qpos("object1:joint", [1.2, 0.7, 0.5, 1, 0, 0, 0])
    out["set_joint_qpos_free"] = np.array(sim.data.get_joint_qpos("object1:joint"))
    out["set_joint_qpos_badshape"] = _outcome(lambda: sim.data.set_joint_qpos("object1:joint", [1.0, 2.0]))
    sim.data.set_mocap_pos("robot0:mocap", [1.0, 0.5, 0.6])
    out["get_mocap_pos"] = np.array(sim.data.get_mocap_pos("robot0:mocap"))
    for kind in ("site", "body", "geom", "joint", "camera"):
        try:
            getattr(sim.model, f"{kind}_name2id")("does_not_exist")
            out[f"unknown_{kind}"] = np.array("ok")
        except Exception as exc:  # noqa: BLE001
            out[f"unknown_{kind}"] = np.array(type(exc).__name__)
            out[f"unknown_{kind}_msg"] = np.array(str(exc))
    out["unknown_site_xpos"] = _outcome(lambda: sim.data.get_site_xpos("nope"))
    out["unknown_id"] = _outcome(lambda: sim.model.body_id2name(10_000))
    return out


def unstable_simulation():
    """A NaN-producing state: mujoco-py raises after the substeps; the env catches and prints."""
    env = scenarios.make_unwrapped(1)
    scenarios.reset(env, 0)
    sim = env.sim
    _, d = backend.raw(sim)
    out = {}
    d.qvel[:] = 1e30
    try:
        sim.step()
        out["sim_step"] = np.array("ok")
    except backend.MujocoException as exc:
        out["sim_step"] = np.array("MujocoException")
        out["sim_step_msg_prefix"] = np.array(str(exc)[:len("Got MuJoCo Warning: Nan, Inf or huge value in QACC")])
    out["time_after"] = np.array(d.time)
    out["qpos_is_qpos0"] = np.array(np.allclose(d.qpos, np.array(backend.raw(sim)[0].qpos0)))
    scenarios.reset(env, 0)
    d.qvel[:] = 1e30
    obs, reward, done, info = env.step(np.zeros(4))
    out["env_step_finite_obs"] = np.array(bool(np.all(np.isfinite(obs["observation"]))))
    out["env_step_reward"] = np.array(reward)
    return out


def construction_side_effects():
    before = sorted(os.listdir(FETCH_ASSETS_DIR))
    env = scenarios.make_unwrapped(3)
    after = sorted(os.listdir(FETCH_ASSETS_DIR))
    out = {"assets_unchanged": np.array(before == after)}
    out["n18_construct"] = _outcome(lambda: scenarios.make_unwrapped(18))
    big = scenarios.make_unwrapped(18)
    out["n18_reset"] = _outcome(lambda: scenarios.reset(big, 0))
    out["render_image_obs_default"] = np.array(env.render_image_obs)
    out["attributes"] = {
        "num_blocks": np.array(env.num_blocks),
        "object_names": np.array(env.object_names),
        "distance_threshold": np.array(env.distance_threshold),
        "n_substeps": np.array(env.sim.nsubsteps),
        "obj_range": np.array(env.obj_range),
        "target_range": np.array(env.target_range),
        "gripper_extra_height": np.array(env.gripper_extra_height),
        "block_gripper": np.array(env.block_gripper),
        "has_object": np.array(env.has_object),
        "grayscale": np.array(env.grayscale),
        "metadata_modes": np.array(env.metadata["render.modes"]),
    }
    return out


def spaces_and_obs():
    out = {}
    for num_blocks in (1, 2, 4):
        env = scenarios.make(num_blocks)
        obs = scenarios.reset(env, 0)
        u = env.unwrapped
        out[f"n{num_blocks}"] = {
            "action_low": u.action_space.low, "action_high": u.action_space.high,
            "action_dtype": np.array(str(u.action_space.dtype)),
            "obs_keys": np.array(sorted(obs)),
            "obs_space_keys": np.array(sorted(u.observation_space.spaces)),
            "obs_space_shapes": np.array([u.observation_space.spaces[k].shape for k in sorted(u.observation_space.spaces)]),
            "obs_shapes": np.array([np.shape(obs[k]) for k in sorted(obs)]),
            "obs_dtypes": np.array([str(np.asarray(obs[k]).dtype) for k in sorted(obs)]),
            "obs_in_space": np.array(bool(u.observation_space.contains(
                {k: np.asarray(v, dtype=np.float32) for k, v in obs.items()}))),
            "max_episode_steps": np.array(env._max_episode_steps),
        }
    return out


def obs_type_and_reward_variants():
    out = {}
    out["np_construct"] = _outcome(lambda: scenarios.make(2, obs_type="np"))
    env = scenarios.make_unwrapped(2, obs_type="dictimage")
    scenarios.reset(env, 0)
    out["dictimage_step"] = _outcome(lambda: env.step(np.zeros(4)))
    for reward_type in ("dense", "incremental", "block1only"):
        e = scenarios.make_unwrapped(2, reward_type=reward_type)
        scenarios.reset(e, 0)
        _, reward, _, info = e.step(np.array([0.2, 0.1, -0.1, 0.0]))
        out[reward_type] = {"phys": {"reward": np.array(reward, dtype=float)}, "is_success": np.array(info["is_success"])}
    env42 = scenarios.make_unwrapped(1, render_size=84)
    out["render_size_attr"] = np.array(env42.render_size)
    return out


def time_limit():
    env = scenarios.make(1)
    scenarios.reset(env, 0)
    steps, done, info = 0, False, {}
    while not done:
        _, _, done, info = env.step(np.zeros(4))
        steps += 1
    return {"steps": np.array(steps), "truncated": np.array(bool(info.get("TimeLimit.truncated", False)))}


def pickling():
    env = scenarios.make_unwrapped(2, reward_type="dense", case="Pyramid", stack_only=True)
    clone = pickle.loads(pickle.dumps(env))
    return {
        "num_blocks": np.array(clone.num_blocks),
        "reward_type": np.array(clone.reward_type),
        "case": np.array(clone.case),
        "stack_only": np.array(clone.stack_only),
        "goal_shape": np.array(clone.goal.shape),
    }


def other_fetch_envs():
    from fetch_block_construction.envs.robotics import (FetchReachEnv, FetchSlideEnv, FetchPushEnv,
                                                        FetchPickAndPlaceEnv, FetchReachFixedGoalEnv)
    from fetch_block_construction.envs.robotics.fetch.pick_and_place import FetchPickAndPlaceFixedEnv
    from fetch_block_construction.envs.robotics.fetch.fixed_goal_wrapper import FixedGoalWrapper
    out = {}
    for name, cls in (("push", FetchPushEnv), ("pick_and_place", FetchPickAndPlaceEnv),
                      ("pick_and_place_fixed", FetchPickAndPlaceFixedEnv)):
        out[name] = _outcome(lambda c=cls: c(obs_type="dictstate"))
    for name, cls in (("reach", FetchReachEnv), ("slide", FetchSlideEnv)):
        env = cls(obs_type="dictstate")
        env.seed(0)
        obs = env.reset()
        obs2, reward, done, info = env.step(np.array([0.5, -0.5, 0.2, 1.0]))
        out[name] = {
            "obs_keys": np.array(sorted(obs)),
            "phys": {"obs": obs["observation"], "goal": obs["desired_goal"], "obs2": obs2["observation"],
                     "reward": np.array(reward, dtype=float), "initial_gripper_xpos": env.initial_gripper_xpos},
            "is_success": np.array(info["is_success"]),
        }
    # The fixed goal is drawn in __init__ from an OS-entropy seed, so only its behaviour is stable.
    env = FetchReachFixedGoalEnv(obs_type="dictstate")
    env.seed(0)
    goals = [np.array(env.reset()["desired_goal"]) for _ in range(3)]
    obs2, _, _, _ = env.step(np.array([0.5, -0.5, 0.2, 1.0]))
    out["reach_fixed"] = {
        "goal_fixed_across_resets": np.array(all(np.array_equal(goals[0], g) for g in goals)),
        "phys": {"obs2": obs2["observation"]},
    }
    wrapped = FixedGoalWrapper(FetchReachEnv(obs_type="dictstate"))
    wrapped.seed(0)
    goals = [np.array(wrapped.reset()["desired_goal"]) for _ in range(3)]
    out["fixed_goal_wrapper"] = {"phys": {"goals": np.array(goals)}}
    reach_np = FetchReachEnv(obs_type="np")
    reach_np.seed(0)
    obs = reach_np.reset()
    out["reach_np"] = {"obs_shape": np.array(np.shape(obs)), "obs_space_type": np.array(type(reach_np.observation_space).__name__)}
    return out


register("api_sim_state", CATEGORY, sim_state_api)
register("api_reset_carries_over", CATEGORY, reset_carries_over)
register("api_forward_step_side_effects", CATEGORY, forward_and_step_side_effects)
register("api_accessors", CATEGORY, accessor_semantics)
register("api_unstable_sim", CATEGORY, unstable_simulation)
register("api_construction", CATEGORY, construction_side_effects)
register("api_spaces_obs", CATEGORY, spaces_and_obs)
register("api_obs_reward_variants", CATEGORY, obs_type_and_reward_variants)
register("api_time_limit", CATEGORY, time_limit)
register("api_pickling", CATEGORY, pickling)
register("api_other_envs", CATEGORY, other_fetch_envs)
