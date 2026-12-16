"""Constraint rows as MuJoCo 2.1 built them, restored on MuJoCo 4.1.

``restore`` patches the rows MuJoCo 4.1 builds in its position and velocity stages
(mj_step1 / mj_forward) before the constraint solve (mj_step2 / mj_forwardSkip):

Welds. 2.1 approximated all six rows' inverse inertia with the bodies' translational
weight ``body_invweight0[:, 0]``; 4.1 uses the rotational weight for the three
rotational rows, which made this model's mocap weld about 16x softer in rotation.
2.1's reference acceleration was the plain ``-B * vel - K * imp * (pos - margin)``;
4.1 adds a velocity-dependent (Coriolis-like) term to weld rows only. Neither change
has an option to turn it off.

Box-box contacts. 2.1's box-box collider had two paths. When the separating axis was
a face normal it clipped the faces, put each contact point midway between the
surfaces and stored that halved depth as ``contact.dist`` (fixed in 3.4.0, "Fixed a
bug in the box-box distance computation"); for an edge-edge axis it stored the full
depth. 4.1 produces the same face contact points with the full depth, so on 2.1 a
resting block sat twice as deep in the table and grasps were softer.
``restore_boxbox_depth`` re-runs 2.1's separating-axis selection per touching box
pair and halves the depth of contacts 2.1 took through the face path. Edge-edge
contacts, whose point sets also differ between the versions, are left as they are.

Rows are rebuilt as MuJoCo 4.1's mj_makeImpedance and mj_referenceConstraint build
them, and the solver's per-island copies refreshed. Supported: welds, pyramidal and frictionless contacts, any integrator but
"discrete" (whose metric constraint model rescales R further), and rows refsafe leaves
alone; anything else is left unchanged.
"""
import math

import mujoco
import numpy as np

# Plain ints: pybind11 enums do not compare equal to numpy integer scalars.
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_EQ_WELD = int(mujoco.mjtEq.mjEQ_WELD)
_OBJ_SITE = int(mujoco.mjtObj.mjOBJ_SITE)
_DISCRETE = int(mujoco.mjtIntegrator.mjINT_DISCRETE)
_PYRAMID_CONE = int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
_PYRAMIDAL = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
_FRICTIONLESS = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
_ROW_TYPES = (_PYRAMIDAL, _FRICTIONLESS)
_MINVAL = mujoco.mjMINVAL
_MINIMP, _MAXIMP = mujoco.mjMINIMP, mujoco.mjMAXIMP
_OTHER = ((1, 2), (0, 2), (0, 1))


def _plain_aref(kbip, vel, pos, margin):
    """2.1's reference acceleration ``-B * vel - K * imp * (pos - margin)`` per row."""
    return -kbip[:, 1] * vel - kbip[:, 0] * kbip[:, 2] * (pos - margin)


def restore(model, data, boxbox=True):
    """Give weld (and, if ``boxbox``, box-box contact) rows 2.1's values.

    Returns whether any row changed, i.e. whether the constraint solve must be redone.
    """
    if model.opt.integrator == _DISCRETE:
        return False
    weld = restore_weld_rows(model, data)
    changed = (boxbox and restore_boxbox_depth(model, data)) or weld
    if changed:
        _regather_islands(data)
    return changed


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


def _face_path(pos1, mat1, size1, pos2, mat2, size2, mindist):
    """Whether MuJoCo 2.1's mjc_BoxBox clipped faces for this box pair.

    A transcription of its separating-axis loop, up to ``goto edgeedge``, on plain
    floats (row-major 3x3 matrices as 9-lists): for a few pairs per step this is much
    faster than numpy. False also when 2.1 found the boxes separated: MuJoCo 4.1
    rarely reports contacts for such pairs, and their depth is left alone.
    """
    a0, a1, a2, a3, a4, a5, a6, a7, a8 = mat1
    b0, b1, b2, b3, b4, b5, b6, b7, b8 = mat2
    dx, dy, dz = pos2[0] - pos1[0], pos2[1] - pos1[1], pos2[2] - pos1[2]
    pos21 = (a0 * dx + a3 * dy + a6 * dz, a1 * dx + a4 * dy + a7 * dz, a2 * dx + a5 * dy + a8 * dz)
    pos12 = (-(b0 * dx + b3 * dy + b6 * dz), -(b1 * dx + b4 * dy + b7 * dz), -(b2 * dx + b5 * dy + b8 * dz))
    # rot = mat1^T mat2, row-major
    rot = (a0 * b0 + a3 * b3 + a6 * b6, a0 * b1 + a3 * b4 + a6 * b7, a0 * b2 + a3 * b5 + a6 * b8,
           a1 * b0 + a4 * b3 + a7 * b6, a1 * b1 + a4 * b4 + a7 * b7, a1 * b2 + a4 * b5 + a7 * b8,
           a2 * b0 + a5 * b3 + a8 * b6, a2 * b1 + a5 * b4 + a8 * b7, a2 * b2 + a5 * b5 + a8 * b8)
    ra = [abs(v) for v in rot]
    s10, s11, s12 = size1
    s20, s21, s22 = size2
    plen2 = (ra[0] * s20 + ra[1] * s21 + ra[2] * s22,
             ra[3] * s20 + ra[4] * s21 + ra[5] * s22,
             ra[6] * s20 + ra[7] * s21 + ra[8] * s22)
    plen1 = (ra[0] * s10 + ra[3] * s11 + ra[6] * s12,
             ra[1] * s10 + ra[4] * s11 + ra[7] * s12,
             ra[2] * s10 + ra[5] * s11 + ra[8] * s12)

    penetration = mindist + 3 * (s10 + s11 + s12 + s20 + s21 + s22)
    face = False
    for i in range(3):
        c1 = -abs(pos21[i]) + size1[i] + plen2[i]
        c2 = -abs(pos12[i]) + size2[i] + plen1[i]
        if c1 < -mindist or c2 < -mindist:
            return False
        if c1 < penetration:
            penetration, face = c1, True
        if c2 < penetration:
            penetration, face = c2, True

    p0, p1, p2 = pos21
    for i in range(3):
        for j in range(3):
            # box 1 axis i crossed with box 2 axis j (column j of rot), in box 1's frame
            v0, v1, v2 = rot[j], rot[3 + j], rot[6 + j]
            if i == 0:
                x0, x1, x2 = 0.0, -v2, v1
            elif i == 1:
                x0, x1, x2 = v2, 0.0, -v0
            else:
                x0, x1, x2 = -v1, v0, 0.0
            norm = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
            if norm < _MINVAL:
                continue
            inv = 1 / norm   # mju_normalize3 multiplies by the inverse
            x0, x1, x2 = x0 * inv, x1 * inv, x2 * inv
            # sum over k != i of size1[k]*|axis[k]|: axis[i] is exactly 0
            c3 = s10 * abs(x0) + s11 * abs(x1) + s12 * abs(x2)
            k1, k2 = _OTHER[j]
            c3 += size2[k1] * ra[3 * i + 3 - k1 - j] / norm
            c3 += size2[k2] * ra[3 * i + 3 - k2 - j] / norm
            c3 -= abs(p0 * x0 + p1 * x1 + p2 * x2)
            if c3 < -mindist:
                return False
            if c3 < penetration * (1 - 1e-12):
                penetration, face = c3, False
    return face


def _impedance(solimp, dif):
    """MuJoCo's getimpedance() for raw ``solimp`` (clamped here); returns (imp, imp')."""
    dmin = min(_MAXIMP, max(_MINIMP, solimp[0]))
    dmax = min(_MAXIMP, max(_MINIMP, solimp[1]))
    width = max(0.0, solimp[2])
    mid = min(_MAXIMP, max(_MINIMP, solimp[3]))
    power = max(1.0, solimp[4])
    if dmin == dmax or width <= _MINVAL:
        return 0.5 * (dmin + dmax), 0.0
    if dif == 0:
        return dmin, 0.0
    if abs(dif) >= width:
        return dmax, 0.0
    x = abs(dif) / width
    if x >= 1 or x <= 0:
        return (dmax if x >= 1 else dmin), 0.0
    if power == 1:
        y, y_p = x, 1.0
    elif x <= mid:
        a = 1 / mid ** (power - 1)
        y, y_p = a * x ** power, power * a * x ** (power - 1)
    else:
        b = 1 / (1 - mid) ** (power - 1)
        y, y_p = 1 - b * (1 - x) ** power, power * b * (1 - x) ** (power - 1)
    sgn = -1.0 if dif < 0 else 1.0
    return dmin + y * (dmax - dmin), y_p * sgn * (dmax - dmin) / width


def restore_boxbox_depth(model, data):
    """Give box-box contacts MuJoCo 2.1's depth; return whether any constraint row changed.

    Runs once per physics step on a handful of contacts, so the per-pair test works on
    Python floats and the rows are rebuilt with a few batched numpy operations.
    """
    ncon = data.ncon
    if not ncon or model.opt.cone != _PYRAMID_CONE:
        return False
    contact = data.contact
    geom_type = model.geom_type.tolist()
    geom_l = contact.geom[:ncon].tolist()
    boxes = [n for n, (g1, g2) in enumerate(geom_l) if geom_type[g1] == _BOX and geom_type[g2] == _BOX]
    if not boxes:
        return False

    # Bulk conversion: per-element access to MjContact structs and numpy scalars is slow.
    adr_l = contact.efc_address[:ncon].tolist()
    excl_l = contact.exclude[:ncon].tolist()
    solimp_l = contact.solimp[:ncon].tolist()
    efc_type = data.efc_type.tolist()
    face = {}
    chosen = []    # face-path contacts with pyramidal or frictionless rows
    for c in boxes:
        adr = adr_l[c]
        if adr < 0 or excl_l[c] or efc_type[adr] not in _ROW_TYPES:
            continue
        g1, g2 = key = tuple(geom_l[c])
        if key not in face:
            face[key] = _face_path(
                data.geom_xpos[g1].tolist(), data.geom_xmat[g1].tolist(), model.geom_size[g1].tolist(),
                data.geom_xpos[g2].tolist(), data.geom_xmat[g2].tolist(), model.geom_size[g2].tolist(),
                max(float(model.geom_margin[g1]), float(model.geom_margin[g2])))
        if face[key]:
            chosen.append(c)
    if not chosen:
        return False

    cons = np.array(chosen)
    first = contact.efc_address[cons]
    dist = 0.5 * contact.dist[cons]
    kbip0 = data.efc_KBIP[first]
    k, imp_old = kbip0[:, 0], kbip0[:, 2]
    imp, imp_p = np.array([_impedance(solimp_l[c], d) for c, d in
                           zip(chosen, (dist - data.efc_margin[first]).tolist())]).T
    ok = model.opt.timestep ** 2 * k * np.maximum(imp, imp_old) <= 1   # refsafe would rescale K, B
    if not ok.all():
        cons, first, dist, k, imp_old, imp, imp_p = (v[ok] for v in (cons, first, dist, k, imp_old, imp, imp_p))
        if not cons.size:
            return False
    # R = (1 - imp) / imp * diagA' with diagA' unchanged: it scales with (1 - imp) / imp
    r = np.maximum(_MINVAL, data.efc_R[first] * (imp_old / (1 - imp_old)) * ((1 - imp) / imp))

    nrows = np.where(data.efc_type[first] == _FRICTIONLESS, 1, 2 * (contact.dim[cons] - 1))
    owner = np.repeat(np.arange(cons.size), nrows)
    rows = first[owner] + (np.arange(owner.size) - np.repeat(np.cumsum(nrows) - nrows, nrows))
    contact.dist[cons] = dist
    kbip = data.efc_KBIP[rows]
    kbip[:, 2] = imp[owner]
    kbip[:, 3] = imp_p[owner]
    data.efc_KBIP[rows] = kbip
    data.efc_pos[rows] = dist[owner]
    data.efc_R[rows] = r[owner]
    data.efc_D[rows] = 1 / r[owner]
    data.efc_aref[rows] = _plain_aref(kbip, data.efc_vel[rows], dist[owner], data.efc_margin[rows])
    return True
