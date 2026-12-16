"""Constraints as MuJoCo 2.1 built them, restored on MuJoCo 4.1.

``restore`` runs between MuJoCo 4.1's position and velocity stages (mj_step1 /
mj_forward) and its constraint solve (mj_step2 / mj_forwardSkip):

Welds. 2.1 approximated all six rows' inverse inertia with the bodies' translational
weight ``body_invweight0[:, 0]``; 4.1 uses the rotational weight for the three
rotational rows, which made this model's mocap weld about 16x softer in rotation.
2.1's reference acceleration was the plain ``-B * vel - K * imp * (pos - margin)``;
4.1 adds a velocity-dependent (Coriolis-like) term to weld rows only. Neither change
has an option to turn it off.

Contact margins. For a geom pair 2.1 used the larger of the two margins and gaps: its
collider looked ``margin`` far, and contacts acted within ``margin - gap``. 4.1 adds them
up: its collider looks ``margin1 + margin2 + gap1 + gap2`` far and contacts act within
``margin1 + margin2 - gap1 - gap2``. Pairs where both geoms have a margin (the robot's
links) touch from twice the distance, and since convex colliders grow both shapes by
half the margin, their contact points move too.

Box-box contacts (optional). 2.1's box-box collider made other contacts than 4.1's: half
the depth on face contacts, repeated corners where faces coincide, other edge-edge
points (see ``mujoco21_boxbox``).

``restore_contacts`` collides such pairs again with 2.1's margin and (optionally)
replaces box-box contacts with those of 2.1's collider. MuJoCo then rebuilds the
constraints from them, which it does as 2.1 did for contacts.

Weld rows keep MuJoCo 4.1's impedance (efc_KBIP) and get 2.1's R, D, diagA and plain
reference acceleration; the solver's per-island copies are refreshed. Not supported: the
"discrete" integrator (whose metric constraint model rescales R further), left
unchanged.
"""
import copy
import ctypes
import functools
import threading
import weakref

import mujoco
import numpy as np

from fetch_block_construction.envs.robotics import mujoco21_boxbox

# Plain ints: pybind11 enums do not compare equal to numpy integer scalars.
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)
_OBJ_SITE = int(mujoco.mjtObj.mjOBJ_SITE)
_DISCRETE = int(mujoco.mjtIntegrator.mjINT_DISCRETE)
_ENBL_OVERRIDE = int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)
_MINVAL = mujoco.mjMINVAL


def restore(model, data, boxbox=True):
    """Give contacts (box-box ones only if ``boxbox``) and weld rows 2.1's values.

    Returns whether anything changed, i.e. whether the constraint solve must be redone.
    """
    if model.opt.integrator == _DISCRETE:
        return False
    rebuilt = restore_contacts(model, data, boxbox)
    weld = restore_weld_rows(model, data)
    if weld:
        _regather_islands(data)
    return rebuilt or weld


def _regather_islands(data):
    """Refresh the solver's per-island copies of R and D from the patched efc rows.

    With islands on (the default since 3.3.6) they are gathered in the position stage;
    efc_aref is gathered later, at the solve.
    """
    nefc = data.nefc
    if not data.nisland or np.shares_memory(data.iefc_R, data.efc_R):
        return
    order = data.map_iefc2efc[:nefc]
    data.iefc_R[:nefc] = data.efc_R[order]
    data.iefc_D[:nefc] = data.efc_D[order]


def _bytes(address, size, n):
    """``n`` records of ``size`` bytes at ``address``, as an (n, size) uint8 array."""
    memory = (ctypes.c_uint8 * (n * size)).from_address(address)
    return np.frombuffer(memory, np.uint8).reshape(n, size)


def restore_weld_rows(model, data):
    """2.1's regularisation and reference acceleration for weld rows.

    A scene has a few welds of six rows each, so this works on Python floats: numpy's
    per-call overhead would dominate on arrays this small.
    """
    ne = data.ne   # equality rows come first in the efc arrays
    if not ne:
        return False
    ids = data.efc_id[:ne].tolist()
    eq_type = model.eq_type
    changed = False
    i = 0
    while i < ne:
        eq = ids[i]
        if eq_type[eq] != _EQ_WELD:
            i += 1
            continue
        # Six rows per weld: translation (0-2), then rotation (3-5).
        b1, b2 = int(model.eq_obj1id[eq]), int(model.eq_obj2id[eq])
        if model.eq_objtype[eq] == _OBJ_SITE:   # welds between sites act on the sites' bodies
            b1, b2 = int(model.site_bodyid[b1]), int(model.site_bodyid[b2])
        weight = model.body_invweight0
        diag = float(weight[b1, 0]) + float(weight[b2, 0])
        rows = slice(i, i + 6)
        kbip = data.efc_KBIP[rows].tolist()
        data.efc_aref[rows] = [-b * v - k * imp * (p - m) for (k, b, imp, _), v, p, m in zip(
            kbip, data.efc_vel[rows].tolist(), data.efc_pos[rows].tolist(), data.efc_margin[rows].tolist())]
        imps = [row[2] for row in kbip[3:]]
        r = [max(_MINVAL, (1 - imp) * diag / imp) for imp in imps]
        rot = slice(i + 3, i + 6)
        data.efc_R[rot] = r
        data.efc_D[rot] = [1 / x for x in r]
        data.efc_diagA[rot] = [x * imp / (1 - imp) for x, imp in zip(r, imps)]
        changed = True
        i += 6
    return changed


def restore_contacts(model, data, boxbox=True):
    """Give contacts 2.1's margins (and box-box contacts 2.1's points); rebuild if needed.

    Returns whether any contact changed. Pairs whose collider margin differs from 2.1's
    get the contacts MuJoCo's collider finds with 2.1's margin (``_recollide``), acting
    within 2.1's margin. With ``boxbox`` each touching box pair gets the contacts of
    2.1's collider (``mujoco21_boxbox``), called as 2.1 called it, with the contact
    parameters MuJoCo 4.1 gave the pair.

    Contacts sit at the start of mjData's arena, before the constraint arrays, so their
    number can change before the constraints are rebuilt (mj_makeConstraint,
    mj_island, mj_projectConstraint as in the position stage, then the constraints'
    velocities and reference accelerations).
    Contacts of explicit ``<pair>`` elements and of flexes, and box pairs 4.1 found no
    contact for, are left as they are.
    """
    ncon = data.ncon
    if not ncon:
        return False
    # Runs on every physics step: plain lists, as numpy's per-call overhead would dominate.
    contact = data.contact
    geom_l = contact.geom[:ncon].tolist()
    margin_g, gap_g = model.geom_margin.tolist(), model.geom_gap.tolist()
    geom_type = model.geom_type.tolist()
    override = model.opt.o_margin if model.opt.enableflags & _ENBL_OVERRIDE else None
    explicit = ({frozenset(p) for p in zip(model.pair_geom1.tolist(), model.pair_geom2.tolist())}
                if model.npair else ())
    plan = []       # per contact: None (as it is) or (2.1's margin, its includemargin, box pair)
    recollide = {}  # (g1, g2) -> 2.1's margin, for pairs 4.1's collider looked further for
    for g1, g2 in geom_l:
        if g1 < 0 or g2 < 0 or (explicit and frozenset((g1, g2)) in explicit):
            plan.append(None)
            continue
        m1, m2, gap1, gap2 = margin_g[g1], margin_g[g2], gap_g[g1], gap_g[g2]
        is_box = boxbox and geom_type[g1] == _BOX and geom_type[g2] == _BOX
        # max and sum differ only if both geoms have a margin (or a gap)
        if not is_box and not (gap1 or gap2 or (override is None and m1 and m2)):
            plan.append(None)
            continue
        margin = override if override is not None else max(m1, m2)
        if not is_box:
            recollide[(g1, g2)] = margin
        plan.append((margin, margin - max(gap1, gap2), is_box))
    if not any(plan):
        return False

    # Move whole mjContact structs: one copy where field by field would take twenty.
    first = contact.dist            # dist is mjContact's first member
    size, address = first.strides[0], first.ctypes.data
    rows = _bytes(address, size, ncon).copy()
    again = _recollide(model, data, recollide, margin_g, override is not None, address, size) \
        if recollide else {}
    body = model.geom_bodyid.tolist()
    xpos, xmat, size3 = data.geom_xpos, data.geom_xmat, model.geom_size
    new_rows = []
    include_at = {}  # new index -> 2.1's includemargin
    points = {}      # new index -> (dist, geoms, pos, frame) from 2.1's box-box collider
    done = set()
    for n, item in enumerate(plan):
        if item is None:
            new_rows.append(rows[n])
            continue
        margin, include, is_box = item
        g1, g2 = geom_l[n]
        if is_box and body[g1] > body[g2]:    # 2.1 passed the box of the lower body id first
            g1, g2 = g2, g1
        if (g1, g2) in done:
            continue
        done.add((g1, g2))
        if not is_box:
            for row in again.get((g1, g2), ()):
                include_at[len(new_rows)] = include
                new_rows.append(row)
            continue
        for dist, pos, frame in mujoco21_boxbox.contacts(
                xpos[g1].tolist(), xmat[g1].tolist(), size3[g1].tolist(),
                xpos[g2].tolist(), xmat[g2].tolist(), size3[g2].tolist(), margin):
            include_at[len(new_rows)] = include
            points[len(new_rows)] = (dist, (g1, g2), pos, frame)
            new_rows.append(rows[n])

    if len(new_rows) * size > data.narena - data.pstack:
        raise RuntimeError("no room in mjData's arena for MuJoCo 2.1's contacts")
    data.ncon = len(new_rows)
    if new_rows:
        _bytes(address, size, len(new_rows))[:] = new_rows
    contact = data.contact
    if points:
        idx = np.fromiter(points, int, len(points))
        dist, geoms, pos, frame = (np.array(v) for v in zip(*points.values()))
        contact.dist[idx] = dist
        contact.geom[idx] = geoms
        contact.geom1[idx], contact.geom2[idx] = geoms.T
        contact.pos[idx] = pos
        contact.frame[idx] = frame
    if include_at:
        idx = np.fromiter(include_at, int, len(include_at))
        include = np.fromiter(include_at.values(), float, len(include_at))
        contact.includemargin[idx] = include
        # as mj_setContact: in the gap unless adhesive; mu and the address come with the rows
        contact.exclude[idx] = (contact.dist[idx] >= include) & (contact.adhesion[idx] == 0)
        contact.mu[idx] = 0
        contact.efc_address[idx] = -1
    mujoco.mj_makeConstraint(model, data)
    mujoco.mj_island(model, data)
    mujoco.mj_projectConstraint(model, data)
    # the only part of the velocity stage that depends on the constraints
    mujoco.mj_referenceConstraint(model, data)
    return True


def _recollide(model, data, pairs, m, override, address, size):
    """The contacts MuJoCo finds for ``pairs`` ((g1, g2) -> 2.1's margin) with 2.1's margin.

    ``m`` is the geoms' margins as a list, ``override`` whether the margin override is on.
    Returns (g1, g2) -> mjContact structs as byte rows. 4.1's collider looks
    ``margin1 + margin2 + gap1 + gap2`` far (with the margin override, ``o_margin`` plus
    the gaps), so mj_collision runs again, on a private copy of the model, with margins
    and gaps set to make that sum 2.1's margin: gaps zeroed, margins halved on geoms
    paired with another geom that has one (the robot's links share theirs). A pair this
    does not serve gets a pass of its own. Only these geoms collide in those passes.
    mj_collision clears the constraints, which the caller rebuilds anyway.
    """
    private = _private_model(model)
    margin, gap = private.geom_margin, private.geom_gap
    geoms = sorted({g for pair in pairs for g in pair})
    others = np.ones(private.ngeom, bool)
    others[geoms] = False
    private.geom_contype[others] = 0
    private.geom_conaffinity[others] = 0
    bodies = np.ones(private.nbody, bool)
    bodies[private.geom_bodyid[geoms]] = False
    private.body_contype[bodies] = 0      # the broadphase filters by body
    private.body_conaffinity[bodies] = 0
    gap[geoms] = 0
    halve = {g for g1, g2 in pairs if m[g1] and m[g2] for g in (g1, g2)}
    margin[geoms] = [m[g] / 2 if g in halve else m[g] for g in geoms]

    def collide(wanted):
        mujoco.mj_collision(private, data)
        found = {}
        n = data.ncon
        if n:
            structs = _bytes(address, size, n)
            for i, pair in enumerate(map(tuple, data.contact.geom[:n].tolist())):
                if pair in wanted:
                    found.setdefault(pair, []).append(structs[i].copy())
        return found

    served = {pair for pair, target in pairs.items()
              if override or margin[pair[0]] + margin[pair[1]] == target}
    found = collide(served)
    for (g1, g2), target in pairs.items():
        if (g1, g2) not in served:
            margin[g1], margin[g2] = target, 0
            found.update(collide({(g1, g2)}))
    return found


_private = threading.local()   # per thread: model -> its private copy


def _private_model(model):
    """A copy of ``model`` that ``_recollide`` may change, its collision fields synced.

    The model a step runs on is never written, so other simulations sharing it, in other
    threads too, are unaffected. The fields the collider reads that a program may change
    at runtime (geoms, explicit pairs, the bodies' collision bits, the options) are
    copied from ``model`` on every use.
    """
    copies = getattr(_private, "models", None)
    if copies is None:
        copies = _private.models = weakref.WeakKeyDictionary()
    private = copies.get(model)
    if private is None:
        copies[model] = copy.copy(model)
        return copies[model]
    for name in _collision_fields():
        getattr(private, name)[...] = getattr(model, name)
    for name in _option_fields():
        setattr(private.opt, name, getattr(model.opt, name))
    return private


@functools.cache
def _collision_fields():
    """mjModel arrays the collider reads that a program may change at runtime."""
    return tuple(name for name in dir(mujoco.MjModel)
                 if name.startswith(("geom_", "pair_")) or name in ("body_contype", "body_conaffinity"))


@functools.cache
def _option_fields():
    return tuple(name for name in dir(mujoco.MjOption)
                 if not name.startswith("_") and not callable(getattr(mujoco.MjOption, name)))
