"""Box-box contacts for poses that show how MuJoCo 2.1's collider differs from 4.1's.

Each case puts two boxes on free bodies, alone in a scene, and records the contacts of
one forward pass in storage order: number, depth, position and frame (whose normal
points from the box of the lower body id to the other). The port matches only with the
box-box emulation, which transcribes 2.1's collider.
"""
import numpy as np

from fbc_testlib import backend
from fbc_testlib.registry import register

CATEGORY = "collision"

TABLE, BLOCK, SMALL = (0.25, 0.35, 0.2), (0.045, 0.045, 0.045), (0.025, 0.025, 0.025)
IDENTITY = (1.0, 0.0, 0.0, 0.0)


def _quat(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return (np.cos(angle / 2), *(np.sin(angle / 2) * axis))


def _random_cases(seed, n):
    rng = np.random.RandomState(seed)
    cases = []
    for _ in range(n):
        size_a, size_b = rng.uniform(0.01, 0.1, 3), rng.uniform(0.01, 0.1, 3)
        quat_a, quat_b = (q / np.linalg.norm(q) for q in rng.normal(size=(2, 4)))
        direction = rng.normal(size=3)
        offset = direction / np.linalg.norm(direction) * rng.uniform(0.3, 1.0) * (
            np.linalg.norm(size_a) + np.linalg.norm(size_b)) * 0.7
        cases.append((size_a, (0, 0, 0), quat_a, size_b, offset, quat_b))
    return cases


# (size_a, pos_a, quat_a, size_b, pos_b, quat_b)
CASES = {
    # a block sunk to its centre into the table: 2.1 adds a contact at the table's corner
    "sunk": (TABLE, (1.3, 0.75, 0.2), IDENTITY, BLOCK, (1.25, 0.53, 0.4), IDENTITY),
    # equal blocks stacked 3 cm into each other: 2.1 repeats two corners
    "stacked": (BLOCK, (0, 0, 0), IDENTITY, BLOCK, (0, 0, 0.06), IDENTITY),
    "resting": (TABLE, (0, 0, 0), IDENTITY, SMALL, (0.1, -0.2, 0.2245), IDENTITY),
    "tilted": (TABLE, (0, 0, 0), IDENTITY, SMALL, (0, 0, 0.2 + 0.025 * np.sqrt(2) - 0.002),
               _quat((1, 0, 0), np.pi / 4)),
    "edge_edge": (BLOCK, (0, 0, 0), _quat((1, 0, 0), np.pi / 4), BLOCK, (0, 0, 0.125),
                  _quat((0, 1, 0), np.pi / 4)),
    **{f"random{i:02d}": case for i, case in enumerate(_random_cases(0, 24))},
}


def contacts_of(cases):
    names = list(cases)
    bodies = "".join(
        f'<body name="{name}{k}" pos="{3 * i} 0 0"><freejoint/>'
        f'<geom type="box" size="{" ".join(map(repr, map(float, cases[name][3 * k])))}"/></body>'
        for i, name in enumerate(names) for k in (0, 1))
    sim = backend.load_xml(f"<mujoco><worldbody>{bodies}</worldbody></mujoco>")
    m, d = backend.raw(sim)
    for i, name in enumerate(names):
        for k in (0, 1):
            pos, quat = cases[name][3 * k + 1], cases[name][3 * k + 2]
            adr = 7 * (2 * i + k)
            d.qpos[adr:adr + 3] = np.add(pos, (3 * i, 0, 0))
            d.qpos[adr + 3:adr + 7] = quat
    backend.forward_raw(sim)
    out = {name: {"dist": [], "pos": [], "frame": []} for name in names}
    for i in range(d.ncon):
        c = d.contact[i]
        g1 = int(c.geom1) if backend.IS_REFERENCE else int(c.geom[0])
        entry = out[names[g1 // 2]]
        entry["dist"].append(float(c.dist))
        entry["pos"].append(np.array(c.pos) - (3 * (g1 // 2), 0, 0))
        entry["frame"].append(np.array(c.frame))
    return {name: {"count": np.array(len(v["dist"])), "dist": np.array(v["dist"]),
                   "pos": np.array(v["pos"]).reshape(-1, 3), "frame": np.array(v["frame"]).reshape(-1, 9)}
            for name, v in out.items()}


register("collision_boxbox", CATEGORY, lambda: contacts_of(CASES))
