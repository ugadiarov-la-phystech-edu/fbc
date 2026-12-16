"""MuJoCo 2.1's box-box contact depth, reproduced on MuJoCo 4.1 contacts.

MuJoCo 2.1's box-box collider had two paths. When the separating axis was a face
normal it clipped the boxes' faces, put each contact point midway between the
surfaces, and then stored that halved depth as ``contact.dist`` (fixed in 3.4.0,
"Fixed a bug in the box-box distance computation"). When the axis was an edge-edge
cross product it stored the full depth. MuJoCo 4.1 produces the same face contact
points with the full depth, so on 2.1 every resting block sat twice as deep in the
table and grasps were softer.

``restore_boxbox_depth`` runs 2.1's separating-axis selection for each touching box
pair, halves ``dist`` of contacts that 2.1 would have taken through the face path,
and rebuilds the affected constraint rows as MuJoCo 4.1's mj_makeImpedance and
mj_referenceConstraint would have from that depth. It must run after the position
and velocity stages (mj_step1 / mj_forward) and before the constraint solve
(mj_step2 / mj_forwardSkip). Edge-edge contacts, whose point sets also differ
between the versions, are left as MuJoCo 4.1 computes them.

Supported: pyramidal and frictionless contacts, any integrator but "discrete" (whose
metric constraint model also rescales R), and rows that refsafe leaves alone; other
rows are left unchanged.
"""
import math

import mujoco
import numpy as np

# Plain ints: pybind11 enums do not compare equal to numpy integer scalars.
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_PYRAMIDAL = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)
_FRICTIONLESS = int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
_ROW_TYPES = (_PYRAMIDAL, _FRICTIONLESS)
_MINVAL = mujoco.mjMINVAL
_MINIMP, _MAXIMP = mujoco.mjMINIMP, mujoco.mjMAXIMP
_OTHER = ((1, 2), (0, 2), (0, 1))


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
    if not ncon or model.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
        return False
    if model.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE:
        return False   # metric constraint model: R depends on more than imp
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
    data.efc_aref[rows] = (-kbip[:, 1] * data.efc_vel[rows]
                           - kbip[:, 0] * kbip[:, 2] * (dist[owner] - data.efc_margin[rows]))
    return True
