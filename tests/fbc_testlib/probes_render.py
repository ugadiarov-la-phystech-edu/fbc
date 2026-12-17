"""Probes for offscreen rendering: env.render, raw sim.render with depth and segmentation."""
import numpy as np

from fbc_testlib import backend, goldens, probes_api, scenarios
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


def texture_modder(num_blocks, seed):
    """TextureModder: noise on the skybox, uploaded to the render contexts and rendered."""
    env = _scene(num_blocks, seed, steps=0)
    sim = env.sim
    out = {"render_contexts_before": np.array(len(sim.render_contexts))}
    modder = backend.TextureModder(sim, random_state=seed)
    out["skybox_random_noise"] = np.array(modder.rand_noise("skybox"))
    out["render_contexts_after"] = np.array(len(sim.render_contexts))
    texture = modder.get_texture("skybox")
    out["skybox_texture"] = {"id": np.array(texture.id), "type": np.array(texture.type),
                             "shape": np.array(texture.bitmap.shape)}
    out["rgb_random_noise"] = np.array(sim.render(64, 64, camera_name=CAMERA))
    modder.set_noise("skybox", [255, 0, 0], [0, 0, 255], fraction=0.25)
    out["skybox_red_blue"] = np.array(texture.bitmap)
    out["rgb_red_blue"] = np.array(sim.render(64, 64, camera_name=CAMERA))
    out["geom_without_texture"] = probes_api._outcome(lambda: modder.get_texture("object0"))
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
SEG_BOUNDARY_PX = 1      # segmentation may differ only this close to an object boundary


def _rgb_result(key, a, g, own_recording=backend.IS_REFERENCE):
    """Images. Compared with the renderer's own recording (the reference's reruns, the
    port's pins) they may differ only by rasterisation noise; else by RGB_* on average."""
    if a.shape != g.shape:
        return KeyResult(key, Tol(), False, np.inf, np.inf, f"shape {a.shape} != {g.shape}")
    diff = np.abs(a.astype(int) - g.astype(int))
    if own_recording:
        changed = float((diff.max(axis=-1) > 0).mean()) if diff.ndim == 3 else float((diff > 0).mean())
        ok = diff.max() <= REF_RGB_MAX and changed <= REF_RGB_CHANGED_FRACTION
        return KeyResult(key, Tol(atol=REF_RGB_MAX), ok, float(diff.max()), changed,
                         "" if ok else f"max diff {diff.max()}, {changed:.3%} of pixels changed")
    mean_abs = float(diff.mean())
    bad = float((diff.max(axis=-1) > RGB_BAD_LEVEL).mean())
    ok = mean_abs <= RGB_MEAN_ABS and bad <= RGB_BAD_FRACTION
    return KeyResult(key, Tol(atol=RGB_MEAN_ABS), ok, mean_abs, bad,
                     "" if ok else f"mean |diff| {mean_abs:.2f}, {bad:.2%} of pixels off by > {RGB_BAD_LEVEL}")


def _seg_result(key, a, g):
    """Labels must match away from object boundaries; rasterisation may move edges."""
    if a.shape != g.shape:
        return KeyResult(key, Tol(), False, np.inf, np.inf, f"shape {a.shape} != {g.shape}")
    differ = np.any(a != g, axis=-1)
    label = g[..., 0].astype(np.int64) * (1 << 32) + g[..., 1]
    near_edge = np.zeros_like(differ)
    r = SEG_BOUNDARY_PX
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            near_edge |= np.roll(label, (dy, dx), axis=(0, 1)) != label
    off_edge = int((differ & ~near_edge).sum())
    ok = off_edge == 0
    return KeyResult(key, Tol(atol=0), ok, float(off_edge), float(differ.mean()),
                     "" if ok else f"{off_edge} pixels differ away from object boundaries")


def _is_image(key):
    return key.startswith("rgb") or key == "image_observation"


def compare_render_pinned(actual, golden, policy):
    """Against the port's own recording: images within the renderer's run-to-run noise,
    everything else with ``policy``."""
    images = sorted(k for k in golden if _is_image(k) and k in actual)
    rest = goldens.compare({k: v for k, v in actual.items() if k not in images},
                           {k: v for k, v in golden.items() if k not in images}, policy)
    return rest + [_rgb_result(k, np.asarray(actual[k]), golden[k], own_recording=True)
                   for k in images]


def compare_render(actual, golden, policy):
    results = []
    for key in sorted(golden):
        a, g = np.asarray(actual.get(key)), golden[key]
        if key not in actual:
            results.append(KeyResult(key, Tol(), False, np.inf, np.inf, "missing in actual"))
        elif _is_image(key):
            results.append(_rgb_result(key, a, g))
        elif backend.IS_REFERENCE:
            results.append(goldens.compare_key(key, a, g, goldens.EXACT))
        elif key.startswith("depth"):
            results.append(goldens.compare_key(key, a, g, Tol(atol=DEPTH_ABS)))
        elif key.startswith("seg"):
            results.append(_seg_result(key, a, g))
        elif key.startswith("full_state_after"):
            results.append(goldens.compare_key(key, a, g, policy.for_key(key)))
        else:
            results.append(goldens.compare_key(key, a, g, goldens.EXACT))
    return results


register("render_env_n3_reset", CATEGORY, lambda: env_render(3, 0, 0), compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_env_n2_moved", CATEGORY, lambda: env_render(2, 1, 8), compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_sim_n3", CATEGORY, lambda: sim_render(3, 2), compare=compare_render,
         compare_pinned=compare_render_pinned)
register("render_texture_modder", CATEGORY, lambda: texture_modder(2, 0), compare=compare_render,
         compare_pinned=compare_render_pinned)
