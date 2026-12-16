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
collider looked that far, and contacts acted within ``margin - gap``. 4.1 adds them up:
its collider looks ``margin1 + margin2 + gap1 + gap2`` far and contacts act within
``margin1 + margin2``. Pairs where both geoms have a margin (the robot's links) touch
from twice the distance.

Box-box contacts (optional). 2.1's box-box collider made other contacts than 4.1's: half
the depth on face contacts, repeated corners where faces coincide, other edge-edge
points (see ``mujoco21_boxbox``).

``restore_contacts`` gives contacts 2.1's margins, dropping those beyond 2.1's reach,
and (optionally) replaces box-box contacts with those of 2.1's collider. MuJoCo then
rebuilds the constraints from them, which it does as 2.1 did for contacts.

Weld rows are rebuilt as MuJoCo 4.1's mj_makeImpedance and mj_referenceConstraint
build them, and the solver's per-island copies refreshed. Not supported: the
"discrete" integrator (whose metric constraint model rescales R further), left
unchanged.
"""
import ctypes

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

    Returns whether any contact changed. A contact whose stored margin differs from 2.1's
    is dropped if 2.1's collider would not have looked that far, and otherwise acts
    within 2.1's margin. With ``boxbox`` each touching box pair gets the contacts of
    2.1's collider (``mujoco21_boxbox``), called as 2.1 called it, with the contact
    parameters MuJoCo 4.1 gave the pair.

    Contacts sit at the start of mjData's arena, before the constraint arrays, so their
    number can change before the constraints are rebuilt (mj_makeConstraint,
    mj_island, mj_projectConstraint as in the position stage, then the velocity stage).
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
    stored = None
    plan = []     # per contact: None (as it is) or (2.1's margin, its includemargin, box pair)
    for n, (g1, g2) in enumerate(geom_l):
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
        include = margin - max(gap1, gap2)
        if not is_box:
            if stored is None:
                stored = contact.includemargin[:ncon].tolist()
            if stored[n] == include:
                plan.append(None)
                continue
        plan.append((margin, include, is_box))
    if not any(plan):
        return False

    dist_l = contact.dist[:ncon].tolist()
    body = model.geom_bodyid.tolist()
    source = []   # per new contact: the old contact whose parameters it takes
    changed = {}  # new index -> (dist, includemargin)
    points = {}   # new index -> (geoms, pos, frame) from 2.1's box-box collider
    done = set()
    for n, item in enumerate(plan):
        if item is None:
            source.append(n)
            continue
        margin, include, is_box = item
        if not is_box:
            if dist_l[n] < margin:     # within reach of 2.1's collider
                changed[len(source)] = (dist_l[n], include)
                source.append(n)
            continue
        g1, g2 = geom_l[n]
        if body[g1] > body[g2]:    # 2.1 passed the box of the lower body id first
            g1, g2 = g2, g1
        if (g1, g2) in done:
            continue
        done.add((g1, g2))
        for dist, pos, frame in mujoco21_boxbox.contacts(
                data.geom_xpos[g1].tolist(), data.geom_xmat[g1].tolist(), model.geom_size[g1].tolist(),
                data.geom_xpos[g2].tolist(), data.geom_xmat[g2].tolist(), model.geom_size[g2].tolist(),
                margin):
            changed[len(source)] = (dist, include)
            points[len(source)] = ((g1, g2), pos, frame)
            source.append(n)

    # Move whole mjContact structs: one copy where field by field would take twenty.
    first = contact.dist            # dist is mjContact's first member
    size, address = first.strides[0], first.ctypes.data
    if len(source) * size > data.narena - data.pstack:
        raise RuntimeError("no room in mjData's arena for MuJoCo 2.1's contacts")
    rows = _bytes(address, size, ncon)[source]
    data.ncon = len(source)
    _bytes(address, size, len(source))[:] = rows
    contact = data.contact
    if changed:
        idx = np.fromiter(changed, int, len(changed))
        dist, include = np.array(list(changed.values())).T
        contact.dist[idx] = dist
        contact.includemargin[idx] = include
        # as mj_setContact: in the gap unless adhesive; mu and the address come with the rows
        contact.exclude[idx] = (dist >= include) & (contact.adhesion[idx] == 0)
        contact.mu[idx] = 0
        contact.efc_address[idx] = -1
    if points:
        idx = np.fromiter(points, int, len(points))
        geoms, pos, frame = (np.array(v) for v in zip(*points.values()))
        contact.geom[idx] = geoms
        contact.geom1[idx], contact.geom2[idx] = geoms.T
        contact.pos[idx] = pos
        contact.frame[idx] = frame
    mujoco.mj_makeConstraint(model, data)
    mujoco.mj_island(model, data)
    mujoco.mj_projectConstraint(model, data)
    mujoco.mj_fwdVelocity(model, data)
    return True
