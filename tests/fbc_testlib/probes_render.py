"""Probes for offscreen rendering: env.render, raw sim.render with depth and segmentation."""
import numpy as np

from fbc_testlib import backend, goldens, scenarios
from fbc_testlib.goldens import KeyResult, Tol
from fbc_testlib.registry import register

CATEGORY = "render"
CAMERA = "external_camera_0"


def _scene(num_blocks, seed, steps):
    env = scenarios.make_unwrapped(num_blocks, stack_only=True)
    scenarios.reset(env, seed)
    for action in scenarios.script_axes(steps=2)[:steps]:
        env.step(action)
    return env


def env_render(num_blocks, seed, steps):
    env = _scene(num_blocks, seed, steps)
    m, _ = backend.raw(env.sim)
    offwidth_before = int(m.vis.global_.offwidth)
    image = env.render(mode="rgb_array")
    out = {
        "rgb": np.array(image),
        "offwidth_before": np.array(offwidth_before),
        "offwidth_after": np.array(int(m.vis.global_.offwidth)),
        "offheight_after": np.array(int(m.vis.global_.offheight)),
        "full_state_after": backend.get_full_state(env.sim),
    }
    env.render_image_obs = True
    obs = env._get_obs()
    out["image_observation"] = np.array(obs["image_observation"])
    return out


def sim_render(num_blocks, seed):
    env = _scene(num_blocks, seed, steps=0)
    sim = env.sim
    out = {
        "rgb_84": np.array(sim.render(84, 84, camera_name=CAMERA)),
        "rgb_free_64": np.array(sim.render(64, 64)),
    }
    rgb, depth = sim.render(128, 128, camera_name=CAMERA, depth=True)
    out["rgb_128"] = np.array(rgb)
    out["depth_128"] = np.array(depth)
    seg = sim.render(128, 128, camera_name=CAMERA, segmentation=True)
    out["seg_128"] = np.array(seg)
    return out


# The reference rasterises on the GPU and is not bit-exact between runs: a few pixels
# move by one intensity level. It must stay within these limits.
REF_RGB_MAX = 2
REF_RGB_CHANGED_FRACTION = 0.001

# Thresholds for the MuJoCo 4.1 port.
RGB_MEAN_ABS = 3.0      # mean |diff| over all pixels and channels, in 0..255 units
RGB_BAD_FRACTION = 0.01  # fraction of pixels whose max channel diff exceeds RGB_BAD_LEVEL
RGB_BAD_LEVEL = 40
DEPTH_ABS = 1e-3        # depth-buffer units (0..1, non-linear)
SEG_MATCH = 0.99


def _rgb_result(key, a, g):
    if a.shape != g.shape:
        return KeyResult(key, Tol(), False, np.inf, np.inf, f"shape {a.shape} != {g.shape}")
    diff = np.abs(a.astype(int) - g.astype(int))
    if backend.IS_REFERENCE:
        changed = float((diff.max(axis=-1) > 0).mean()) if diff.ndim == 3 else float((diff > 0).mean())
        ok = diff.max() <= REF_RGB_MAX and changed <= REF_RGB_CHANGED_FRACTION
        return KeyResult(key, Tol(atol=REF_RGB_MAX), ok, float(diff.max()), changed,
                         "" if ok else f"max diff {diff.max()}, {changed:.3%} of pixels changed")
    mean_abs = float(diff.mean())
    bad = float((diff.max(axis=-1) > RGB_BAD_LEVEL).mean())
    ok = mean_abs <= RGB_MEAN_ABS and bad <= RGB_BAD_FRACTION
    return KeyResult(key, Tol(atol=RGB_MEAN_ABS), ok, mean_abs, bad,
                     "" if ok else f"mean |diff| {mean_abs:.2f}, {bad:.2%} of pixels off by > {RGB_BAD_LEVEL}")


def compare_render(actual, golden, policy):
    results = []
    for key in sorted(golden):
        a, g = np.asarray(actual.get(key)), golden[key]
        if key not in actual:
            results.append(KeyResult(key, Tol(), False, np.inf, np.inf, "missing in actual"))
        elif key.startswith("rgb") or key == "image_observation":
            results.append(_rgb_result(key, a, g))
        elif backend.IS_REFERENCE:
            results.append(goldens.compare_key(key, a, g, goldens.EXACT))
        elif key.startswith("depth"):
            results.append(goldens.compare_key(key, a, g, Tol(atol=DEPTH_ABS)))
        elif key.startswith("seg"):
            match = float(np.mean(np.all(a == g, axis=-1))) if a.shape == g.shape else 0.0
            ok = match >= SEG_MATCH
            results.append(KeyResult(key, Tol(atol=1 - SEG_MATCH), ok, 1 - match, 0.0,
                                     "" if ok else f"segmentation matches on {match:.2%} of pixels"))
        elif key.startswith("full_state_after"):
            results.append(goldens.compare_key(key, a, g, Tol(atol=1e-4)))
        else:
            results.append(goldens.compare_key(key, a, g, goldens.EXACT))
    return results


register("render_env_n3_reset", CATEGORY, lambda: env_render(3, 0, 0), compare=compare_render)
register("render_env_n2_moved", CATEGORY, lambda: env_render(2, 1, 8), compare=compare_render)
register("render_sim_n3", CATEGORY, lambda: sim_render(3, 2), compare=compare_render)
