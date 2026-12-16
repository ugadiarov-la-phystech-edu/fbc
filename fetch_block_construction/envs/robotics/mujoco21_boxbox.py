"""MuJoCo 2.1's box-box collider, for the compat layer's box-box emulation.

A transcription of mjc_BoxBox as published in MuJoCo 2.2.0 (the first open-source
release; the collider was unchanged from 2.1 until 3.4.0), with the collision driver's
per-pair post-processing. On mujoco-py 2.1.2.14 it reproduces every stored box-box
contact bit for bit (count, depth, position and frame; face and edge-edge paths). Its
contacts differ from MuJoCo 4.1's in more than depth:

- face contacts report half their depth (fixed in 3.4.0);
- coinciding faces give repeated corners: two equal blocks stacked into each other get
  6 contacts instead of 4, and a block sunk to its centre into the table also gets one
  at the table's corner, far outside the block;
- edge-edge contacts are other points.

The code keeps C's operation order on plain floats: for a few pairs per step this is
faster than numpy, and the results stay bit-identical.
"""
import math

MINVAL = 1e-15
MAXCONPAIR = 50

_OTHER = ((1, 2), (0, 2), (0, 1))   # the two axes other than 0, 1, 2, ascending
# rotmore and the (i0, i1, i2, f0, f1, f2) permutation per face code 0..5
_FACE = (
    ((0, 0, -1, 0, 1, 0, 1, 0, 0), (2, 1, 0, -1.0, 1.0, 1.0)),
    ((1, 0, 0, 0, 0, -1, 0, 1, 0), (0, 2, 1, 1.0, -1.0, 1.0)),
    ((1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 1, 2, 1.0, 1.0, 1.0)),
    ((0, 0, 1, 0, 1, 0, -1, 0, 0), (2, 1, 0, 1.0, 1.0, -1.0)),
    ((1, 0, 0, 0, 0, 1, 0, -1, 0), (0, 2, 1, 1.0, 1.0, -1.0)),
    ((-1, 0, 0, 0, 1, 0, 0, 0, -1), (0, 1, 2, -1.0, 1.0, -1.0)),
)


def _matvec(m, v):        # mju_rotVecMat(res, v, m): m * v
    return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
            m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
            m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]


def _matTvec(m, v):       # mju_rotVecMatT(res, v, m): m^T * v
    return [m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
            m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
            m[2] * v[0] + m[5] * v[1] + m[8] * v[2]]


def _mulMatTMat(a, b):    # mju_mulMatTMat(res, a, b, 3, 3, 3): a^T * b, summed over rows
    res = [0.0] * 9
    for i in range(3):
        for j in range(3):
            t = a[3 * i + j]
            if t:
                for k in range(3):
                    res[3 * j + k] += b[3 * i + k] * t
    return res


def _mulMatMatT(a, b):    # mju_mulMatMatT(res, a, b, 3, 3, 3): a * b^T
    return [a[3 * i] * b[3 * j] + a[3 * i + 1] * b[3 * j + 1] + a[3 * i + 2] * b[3 * j + 2]
            for i in range(3) for j in range(3)]


def _transpose(m):
    return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]


def _add_scl(res, v, s):  # mju_addToScl3: res += v * s
    res[0] += v[0] * s
    res[1] += v[1] * s
    res[2] += v[2] * s


def _inv(x):
    """1 / x as C computes it: a zero (from a degenerate projection) gives an infinity,
    and the NaNs that follow fail every comparison, instead of raising."""
    return 1 / x if x else math.copysign(math.inf, x)


def _normalize3(v):
    norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if norm < MINVAL:
        v[0], v[1], v[2] = 1.0, 0.0, 0.0
    else:
        inv = 1 / norm
        v[0] *= inv
        v[1] *= inv
        v[2] *= inv
    return norm


def make_frame(normal):
    """2.1's mju_makeFrame for a frame whose y axis is unset."""
    x = list(normal)
    _normalize3(x)
    y = [0.0, 1.0, 0.0] if -0.5 < x[1] < 0.5 else [0.0, 0.0, 1.0]
    d = x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
    y = [y[0] - x[0] * d, y[1] - x[1] * d, y[2] - x[2] * d]
    _normalize3(y)
    return x + y + [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]


def box_box(pos1, mat1, size1, pos2, mat2, size2, mindist):
    """Contacts of 2.1's mjc_BoxBox as a list of (dist, pos, normal).

    Positions and sizes are 3-lists, rotation matrices row-major 9-lists; the normal
    points from box 1 to box 2.
    """
    mindist2 = mindist * mindist
    pos21 = _matTvec(mat1, [pos2[0] - pos1[0], pos2[1] - pos1[1], pos2[2] - pos1[2]])
    pos12 = _matTvec(mat2, [pos1[0] - pos2[0], pos1[1] - pos2[1], pos1[2] - pos2[2]])
    rot = _mulMatTMat(mat1, mat2)
    rott = _transpose(rot)
    rotabs = [abs(v) for v in rot]
    rottabs = [abs(v) for v in rott]
    plen2 = _matvec(rotabs, size2)
    plen1 = _matTvec(rotabs, size1)

    penetration = mindist
    for i in range(3):
        penetration += size1[i] * 3 + size2[i] * 3
    code = -1
    for i in range(3):
        c1 = -abs(pos21[i]) + size1[i] + plen2[i]
        c2 = -abs(pos12[i]) + size2[i] + plen1[i]
        if c1 < -mindist or c2 < -mindist:
            return []
        if c1 < penetration:
            penetration = c1
            code = i + 3 * (pos21[i] < 0)
        if c2 < penetration:
            penetration = c2
            code = i + 3 * (pos12[i] < 0) + 6

    # Edge-edge axes: box 1 axis i crossed with box 2 axis j. Scalars instead of 3-lists
    # (this loop dominates the cost); the operations are those of the C code, in order.
    cle1 = cle2 = 0
    clnorm = None
    inside = False
    p0, p1, p2 = pos21
    s10, s11, s12 = size1
    for i in range(3):
        for j in range(3):
            if i == 0:
                t0, t1, t2 = 0.0, -rott[3 * j + 2], rott[3 * j + 1]
            elif i == 1:
                t0, t1, t2 = rott[3 * j + 2], 0.0, -rott[3 * j]
            else:
                t0, t1, t2 = -rott[3 * j + 1], rott[3 * j], 0.0
            c1 = math.sqrt(t0 * t0 + t1 * t1 + t2 * t2)     # mju_normalize3
            if c1 < MINVAL:
                continue
            inv = 1 / c1
            t0 *= inv
            t1 *= inv
            t2 *= inv
            c2 = p0 * t0 + p1 * t1 + p2 * t2
            if i == 0:     # sum over k != i of size1[k] * |tmp2[k]|
                c3 = s11 * abs(t1) + s12 * abs(t2)
            elif i == 1:
                c3 = s10 * abs(t0) + s12 * abs(t2)
            else:
                c3 = s10 * abs(t0) + s11 * abs(t1)
            k1, k2 = _OTHER[j]
            c3 += size2[k1] * rotabs[3 * i + 3 - k1 - j] / c1
            c3 += size2[k2] * rotabs[3 * i + 3 - k2 - j] / c1
            c3 -= abs(c2)
            if c3 < -mindist:
                return []
            if c3 < penetration * (1 - 1e-12):
                penetration = c3
                tmp2 = (t0, t1, t2)
                cle1 = 0
                for k in range(3):
                    if k != i and ((tmp2[k] > 0) ^ (c2 < 0)):
                        cle1 += 1 << k
                cle2 = 0
                for k in range(3):
                    if k != j and ((rot[3 * i + 3 - k - j] > 0) ^ (c2 < 0) ^ ((k - j + 3) % 3 == 1)):
                        cle2 += 1 << k
                code = 12 + i * 3 + j
                clnorm = list(tmp2)
                inside = c2 < 0

    if code == -1:
        return []
    if code >= 12:
        return _edge_edge(code - 12, pos1, mat1, size1, size2, mindist, mindist2, rot, rotabs, rottabs,
                          pos21, cle1, cle2, clnorm, inside)

    q1, q2 = code % 6, code // 6
    rotmore, (i0, i1, i2, f0, f1, f2) = _FACE[q1]
    if q2:
        r = _mulMatMatT(rotmore, rot)
        p = [pos12[i0] * f0, pos12[i1] * f1, pos12[i2] * f2]
        tmp1 = [size2[i0] * f0, size2[i1] * f1, size2[i2] * f2]
        s = list(size1)
    else:
        r = ([v * f0 for v in rot[3 * i0:3 * i0 + 3]] + [v * f1 for v in rot[3 * i1:3 * i1 + 3]]
             + [v * f2 for v in rot[3 * i2:3 * i2 + 3]])
        p = [pos21[i0] * f0, pos21[i1] * f1, pos21[i2] * f2]
        tmp1 = [size1[i0] * f0, size1[i1] * f1, size1[i2] * f2]
        s = list(size2)
    rt = _transpose(r)
    ss = [abs(v) for v in tmp1]
    lx, ly, hz = ss
    p[2] -= hz
    lp = list(p)
    clcorner = 0
    for i in range(3):
        if r[6 + i] < 0:
            clcorner += 1 << i
    _add_scl(lp, rt[0:3], s[0] * (1 if clcorner & 1 else -1))
    _add_scl(lp, rt[3:6], s[1] * (1 if clcorner & 2 else -1))
    _add_scl(lp, rt[6:9], s[2] * (1 if clcorner & 4 else -1))

    pts = [lp, [0.0] * 3, [0.0] * 3, None, None, None]
    m = 1
    for i in range(3):
        if abs(r[6 + i]) < 0.5:
            sc = s[i] * (-2 if clcorner & (1 << i) else 2)
            pts[m] = [rt[3 * i] * sc, rt[3 * i + 1] * sc, rt[3 * i + 2] * sc]
            m += 1
    pts[3] = [pts[0][k] + pts[1][k] for k in range(3)]
    pts[4] = [pts[0][k] + pts[2][k] for k in range(3)]
    pts[5] = [pts[3][k] + pts[2][k] for k in range(3)]
    lines = []
    if m > 1:
        lines.append(pts[0] + pts[1])
    if m > 2:
        lines.append(pts[0] + pts[2])
        lines.append(pts[3] + pts[2])
        lines.append(pts[4] + pts[1])

    points = []
    for line in lines:
        for q in range(2):
            a, b, c, d = line[q], line[3 + q], line[1 - q], line[4 - q]
            if abs(b) > MINVAL:
                for j in (-1, 1):
                    l = ss[q] * j
                    c1 = (l - a) * (1 / b)
                    if c1 < 0 or c1 > 1:
                        continue
                    c2 = c + d * c1
                    if abs(c2) > ss[1 - q]:
                        continue
                    pt = line[0:3]
                    _add_scl(pt, line[3:6], c1)
                    points.append(pt)

    a, b, c, d = pts[1][0], pts[2][0], pts[1][1], pts[2][1]
    c1 = a * d - b * c
    if m > 2:
        for i in range(4):
            llx = lx if i // 2 else -lx
            lly = ly if i % 2 else -ly
            x = llx - pts[0][0]
            y = lly - pts[0][1]
            u = (x * d - y * b) * _inv(c1)
            v = (y * a - x * c) * _inv(c1)
            if u <= 0 or v <= 0 or u >= 1 or v >= 1:
                continue
            points.append([llx, lly, pts[0][2] + u * pts[1][2] + v * pts[2][2]])
    for i in range(1 << (m - 1)):
        tmp1 = pts[0 if i == 0 else i + 2]
        if i and (tmp1[0] <= -lx or tmp1[0] >= lx):
            continue
        if i and (tmp1[1] <= -ly or tmp1[1] >= ly):
            continue
        points.append(list(tmp1))

    kept = []
    for pt in points:
        if pt[2] > mindist:
            continue
        pt[2] *= 0.5
        kept.append(pt)

    r = _mulMatMatT(mat2 if q2 else mat1, rotmore)
    p = pos2 if q2 else pos1
    sign = -1 if q2 else 1
    normal = [sign * r[2], sign * r[5], sign * r[8]]
    out = []
    for pt in kept:
        dist = pt[2]
        pt[2] += hz
        t = _matvec(r, pt)
        out.append((dist, [t[0] + p[0], t[1] + p[1], t[2] + p[2]], normal))
    return out


def _edge_edge(code, pos1, mat1, size1, size2, mindist, mindist2, rot, rotabs, rottabs, pos21,
               cle1, cle2, clnorm, inside):
    q1, q2 = code // 3, code % 3
    ax1, ax2 = ((1, 2), (0, 2), (1, 0))[q2]
    pax1, pax2 = ((1, 2), (0, 2), (1, 0))[q1]
    if rotabs[3 * q1 + ax1] < rotabs[3 * q1 + ax2]:
        ax1 = ax2
        ax2 = 3 - q2 - ax1
    if rottabs[3 * q2 + pax1] < rottabs[3 * q2 + pax2]:
        pax1 = pax2
        pax2 = 3 - q1 - pax1
    clface = pax2 if cle1 & (1 << pax2) else pax2 + 3
    rotmore, (i0, i1, i2, f0, f1, f2) = _FACE[clface]

    p = [pos21[i0] * f0, pos21[i1] * f1, pos21[i2] * f2]
    rnorm = [clnorm[i0] * f0, clnorm[i1] * f1, clnorm[i2] * f2]
    r = ([v * f0 for v in rot[3 * i0:3 * i0 + 3]] + [v * f1 for v in rot[3 * i1:3 * i1 + 3]]
         + [v * f2 for v in rot[3 * i2:3 * i2 + 3]])
    s = [abs(v) for v in _matTvec(rotmore, size1)]
    rt = _transpose(r)
    lx, ly, hz = s
    p[2] -= hz

    sg1 = 1 if cle2 & (1 << ax1) else -1
    sg2 = 1 if cle2 & (1 << ax2) else -1
    points = [None] * 4
    points[0] = list(p)
    _add_scl(points[0], rt[3 * ax1:3 * ax1 + 3], size2[ax1] * sg1)
    _add_scl(points[0], rt[3 * ax2:3 * ax2 + 3], size2[ax2] * sg2)
    points[1] = list(points[0])
    _add_scl(points[0], rt[3 * q2:3 * q2 + 3], size2[q2])
    _add_scl(points[1], rt[3 * q2:3 * q2 + 3], -size2[q2])
    points[2] = list(p)
    _add_scl(points[2], rt[3 * ax1:3 * ax1 + 3], size2[ax1] * -sg1)
    _add_scl(points[2], rt[3 * ax2:3 * ax2 + 3], size2[ax2] * sg2)
    points[3] = list(points[2])
    _add_scl(points[2], rt[3 * q2:3 * q2 + 3], size2[q2])
    _add_scl(points[3], rt[3 * q2:3 * q2 + 3], -size2[q2])

    axi = [list(points[0]), [points[1][k] - points[0][k] for k in range(3)],
           [points[2][k] - points[0][k] for k in range(3)]]
    if abs(rnorm[2]) < MINVAL:
        return []
    innorm = (1 / rnorm[2]) * (-1 if inside else 1)
    pu = []
    ppts2 = []
    for i in range(4):
        c1 = -points[i][2] * (1 / rnorm[2])
        pu.append(list(points[i]))
        _add_scl(points[i], rnorm, c1)
        ppts2.append((points[i][0], points[i][1]))
    pts = [list(points[0]), [points[1][k] - points[0][k] for k in range(3)],
           [points[2][k] - points[0][k] for k in range(3)]]
    lines = [pts[0] + pts[1], pts[0] + pts[2],
             [pts[0][k] + pts[1][k] for k in range(3)] + pts[2],
             [pts[0][k] + pts[2][k] for k in range(3)] + pts[1]]
    linesu = [axi[0] + axi[1], axi[0] + axi[2],
              [axi[0][k] + axi[1][k] for k in range(3)] + axi[2],
              [axi[0][k] + axi[2][k] for k in range(3)] + axi[1]]

    out_pts, depth = [], []
    for line, lu in zip(lines, linesu):
        for q in range(2):
            a, b, c, d = line[q], line[3 + q], line[1 - q], line[4 - q]
            if abs(b) > MINVAL:
                for j in (-1, 1):
                    if len(out_pts) < MAXCONPAIR:
                        l = s[q] * j
                        c1 = (l - a) * (1 / b)
                        if c1 < 0 or c1 > 1:
                            continue
                        c2 = c + d * c1
                        if abs(c2) > s[1 - q]:
                            continue
                        if (lu[2] + lu[5] * c1) * innorm > mindist:
                            continue
                        pt = [lu[0] * 0.5, lu[1] * 0.5, lu[2] * 0.5]
                        _add_scl(pt, lu[3:6], 0.5 * c1)
                        pt[q] += 0.5 * l
                        pt[1 - q] += 0.5 * c2
                        out_pts.append(pt)
                        depth.append(pt[2] * innorm * 2)
    nl = len(out_pts)

    a, b, c, d = pts[1][0], pts[2][0], pts[1][1], pts[2][1]
    c1 = a * d - b * c     # reused below as a squared distance, as in 2.1
    for i in range(4):
        if len(out_pts) < MAXCONPAIR:
            llx = lx if i // 2 else -lx
            lly = ly if i % 2 else -ly
            x = llx - pts[0][0]
            y = lly - pts[0][1]
            u = (x * d - y * b) * _inv(c1)
            v = (y * a - x * c) * _inv(c1)
            if nl == 0:
                if (u < 0 or u > 1) and (v < 0 or v > 1):
                    continue
            elif u < 0 or u > 1 or v < 0 or v > 1:
                continue
            if u < 0:
                u = 0
            if u > 1:
                u = 1
            if v < 0:
                v = 0
            if v > 1:
                v = 1
            w = 1 - u - v
            tmp1 = [pu[0][k] * w for k in range(3)]
            _add_scl(tmp1, pu[1], u)
            _add_scl(tmp1, pu[2], v)
            tmp2 = [llx - tmp1[0], lly - tmp1[1], 0 - tmp1[2]]
            c1 = tmp2[0] * tmp2[0] + tmp2[1] * tmp2[1] + tmp2[2] * tmp2[2]
            if tmp1[2] > 0 and c1 > mindist2:
                continue
            out_pts.append([(llx + tmp1[0]) * 0.5, (lly + tmp1[1]) * 0.5, (0 + tmp1[2]) * 0.5])
            depth.append(math.sqrt(c1) * (-1 if tmp1[2] < 0 else 1))
    nf = len(out_pts)

    for i in range(4):
        if len(out_pts) < MAXCONPAIR:
            x, y = ppts2[i]
            if nl == 0:
                if nf != 0 and (x < -lx or x > lx) and (y < -ly or y > ly):
                    continue
            elif x < -lx or x > lx or y < -ly or y > ly:
                continue
            c1 = 0.0
            for j in range(2):
                if ppts2[i][j] < -s[j]:
                    c1 += (ppts2[i][j] + s[j]) * (ppts2[i][j] + s[j])
                elif ppts2[i][j] > s[j]:
                    c1 += (ppts2[i][j] - s[j]) * (ppts2[i][j] - s[j])
            c1 += pu[i][2] * innorm * pu[i][2] * innorm
            if pu[i][2] > 0 and c1 > mindist2:
                continue
            tmp1 = [ppts2[i][0] * 0.5, ppts2[i][1] * 0.5, 0.0]
            for j in range(2):
                if ppts2[i][j] < -s[j]:
                    tmp1[j] = -s[j] * 0.5
                elif ppts2[i][j] > s[j]:
                    tmp1[j] = +s[j] * 0.5
            _add_scl(tmp1, pu[i], 0.5)
            out_pts.append(tmp1)
            depth.append(math.sqrt(c1) * (-1 if pu[i][2] < 0 else 1))

    r = _mulMatMatT(mat1, rotmore)
    t = _matvec(r, rnorm)
    sign = -1 if inside else 1
    normal = [t[0] * sign, t[1] * sign, t[2] * sign]
    out = []
    for pt, dist in zip(out_pts, depth):
        pt[2] += hz
        t = _matvec(r, pt)
        out.append((dist, [t[0] + pos1[0], t[1] + pos1[1], t[2] + pos1[2]], normal))
    return out


def contacts(pos1, mat1, size1, pos2, mat2, size2, margin):
    """2.1's box-box contacts as its collision driver stored them: (dist, pos, frame).

    2.1 called the collider with box 1 on the body of lower id.
    """
    raw = box_box(pos1, mat1, size1, pos2, mat2, size2, margin)
    if not raw:
        return []
    frame = make_frame(raw[0][2])    # all contacts of a pair share the normal
    # the driver dropped a contact when a later one had exactly the same position
    return [(dist, pos, frame) for i, (dist, pos, _) in enumerate(raw)
            if not any(pos == other[1] for other in raw[i + 1:])]
