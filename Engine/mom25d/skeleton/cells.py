"""Quadrilateral cells, their currents and everything about them that does not depend on frequency.

Cells. Two neighbouring triangles of the mesh form one quadrilateral cell whose charge is spread evenly over
both. The current through the common edge (the diagonal) then follows from the other edges, because both
halves must have the same source strength:

    I_d = (A1 S2 - A2 S1) / (A1 + A2),   S = sum of the currents leaving a triangle through its other edges

so the diagonal is no unknown any more: a rectangle has 2 edges and 1 charge instead of 3 edges and 2 charges.
A uniform current is still represented exactly, however skewed the quadrilateral is. On each triangle the
current density stays linear, J_k(r) = alpha r + beta for each of the up to four edges k of the cell. A
triangle without a partner is a cell of its own. Unknowns ("branches") are the currents through the cell
edges, in ampere, followed by the extra branches: the vertical currents of the vias and lateral port sources
(`ExtraBranches`).

Order. The cells are the leaves of a binary tree. Each cut goes where few cells touch it, not simply through
the middle, which keeps the boxes of the elimination small. Inside a leaf the cells are sorted by metal level,
then along a space-filling curve.

Quadrature by distance, measured in units of the larger cell: closer than `near` the 1/R part is integrated in
closed form over the source cell (and averaged over both orders of the pair, so that the matrix is symmetric)
and the smooth rest with points, of which there are more below `fine`; closer than `medium` 2 x 2 points per
cell; beyond that the centres. Cells of two metals with only a thin film between them get many more points for
the closed form (`Cells._film_pairs`).

`Cells.arrays` holds what the compiled kernels read: single precision, lengths in micrometres.
"""

import threading
from typing import NamedTuple

import numba as nb
import numpy as np
import scipy.sparse as sp

from ..integrals import TRI7_BARY, TRI7_W, quad_points
from ..solver import _morton_order
from .kernels import FOUR_PI, IMAGES, NODE_STEP

FINE_COLUMNS = 15  # most points of the fine rule (5 along x 3 across)
UM = 1e6  # micrometres per metre
IMAGE_RANGE = 0.25  # images are integrated in closed form if they are closer than this part of the longer cell
FILM = 8.0  # cells longer than this times the distance to another metal are integrated with more points
MEDIUM = 4.0  # pairs closer than this many cell sizes get the medium rule (2 x 2 points) instead of the centres
FILM_MEDIUM = 16.0  # the same where two metals face each other closer than FILM cell sizes (decision 118)
MOST_DIVISIONS = 4  # times the triangles of such cells are divided into four
DIVISIONS_BESIDE = 2  # the same for near cells that do not touch

# The simplest of numba's threading layers ends the process if two Python threads use it at the same time.
_NUMBA_THREADS = threading.Lock()


class CellArrays(NamedTuple):
    """What the kernels need of nc cells: single precision, lengths in um."""

    centre: np.ndarray  # (nc, 2)
    level_z: np.ndarray  # (L,) heights of the metal levels
    level: np.ndarray  # (nc,) int32
    size: np.ndarray  # (nc,) longest triangle edge
    area: np.ndarray  # (nc,)
    mid_x: np.ndarray  # (nc, 4) points of the medium rule, unused ones with weight 0
    mid_y: np.ndarray
    mid_w: np.ndarray
    mid_j: np.ndarray  # (nc, 4 edges, x / y, 4 points) weight times current density per ampere
    fine_x: np.ndarray  # (nc, 16) points of the fine rule
    fine_y: np.ndarray
    fine_w: np.ndarray
    fine_j: np.ndarray  # (nc, 4, 2, 16)
    fine_n: np.ndarray  # (nc,) int32: number of points of the fine rule
    near_ptr: np.ndarray  # (nc + 1,) int64: section of each cell in the three lists of near pairs that follow
    near_idx: np.ndarray  # (k,) int64: the near partners of the cell (itself included), ascending
    near_A: np.ndarray  # (k, 4, 4) 1 / (4 pi R) integrals of the edge currents
    near_V: np.ndarray  # (k,) the same for the charge, not yet divided by the two areas
    gram: np.ndarray  # (nc, 4, 4) integral of J_i . J_j, for the sheet impedance
    moment: np.ndarray  # (nc, 4, 2) integral of J_i
    image_entry: np.ndarray  # (k,) int64: place of a near pair in the next two arrays, -1 without images
    image_A: np.ndarray  # (m, IMAGES, 4, 4) as near_A, for images of the source, see `Cells.set_images`
    image_V: np.ndarray  # (m, IMAGES)


class _Triangles(NamedTuple):
    """Triangles of the mesh, renumbered: those of a cell are neighbours, and the cells are in tree order."""

    original: np.ndarray  # (nt,) number in the mesh
    cell: np.ndarray  # (nt,)
    start: np.ndarray  # (nc + 1,) triangles of cell c: start[c] .. start[c + 1] - 1
    pair: np.ndarray  # (nc, 2) the same as a table, -1 where there is no second triangle
    diagonal: np.ndarray  # (nt,) mesh edge between the two triangles of the cell, -1 if there is none
    verts: np.ndarray  # (nt, 3, 2)
    area: np.ndarray  # (nt,)


class _Currents(NamedTuple):
    """Current density alpha r + beta on every triangle, per ampere through each edge of its cell."""

    alpha: np.ndarray  # (nt, 4)
    beta: np.ndarray  # (nt, 4, 2)
    moment: np.ndarray  # (nc, 4, 2) integral over the cell
    diagonal_side: np.ndarray  # (nt,) which of the three edges of the triangle is the diagonal


# ---------------------------------------------------------------- triangles -> cells -> tree
def _angle(corner, a, b):
    """Angle in degrees at `corner` between the directions to a and to b."""
    lengths = np.hypot(*(a - corner).T) * np.hypot(*(b - corner).T)
    cosine = ((a - corner) * (b - corner)).sum(1) / np.maximum(lengths, 1e-30)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def pair_triangles(mesh, group, largest_deviation=75.0):
    """Join triangles to quadrilaterals, the best shaped (corners closest to 90 degrees) first.

    group : (nt,) only triangles with the same value may be joined.
    largest_deviation : no corner of a quadrilateral may be further than this from 90 degrees.
    Returns the partner of every triangle and the edge between the two, both -1 where a triangle stays alone.
    """
    tp, tm = mesh.tp, mesh.tm
    a = mesh.verts[tp, (mesh.vp + 1) % 3]
    b = mesh.verts[tp, (mesh.vp + 2) % 3]
    p, q = mesh.verts[tp, mesh.vp], mesh.verts[tm, mesh.vm]
    corners = np.c_[_angle(p, a, b), _angle(q, a, b),
                    _angle(a, p, b) + _angle(a, q, b), _angle(b, p, a) + _angle(b, q, a)]
    deviation = abs(corners - 90).max(1)
    allowed = (deviation < largest_deviation) & (group[tp] == group[tm])
    order = np.argsort(deviation, kind="stable")
    order = order[allowed[order]]
    partner = np.full(len(mesh.tris), -1)
    edge = np.full(len(mesh.tris), -1)
    for e in order:
        if partner[tp[e]] < 0 and partner[tm[e]] < 0:
            partner[tp[e]], partner[tm[e]] = tm[e], tp[e]
            edge[tp[e]] = edge[tm[e]] = e

    neighbours = [[] for _ in mesh.tris]
    for e in order:
        neighbours[tp[e]].append((tm[e], e))
        neighbours[tm[e]].append((tp[e], e))
    for _ in range(3):  # two left over with a pair between them: s-(x y)-z becomes (s x)(y z)
        joined = 0
        for s in np.nonzero(partner < 0)[0]:
            if partner[s] >= 0:
                continue
            for x, e in neighbours[s]:
                y = partner[x]
                if y < 0 or y == s:
                    continue
                free = [(z, f) for z, f in neighbours[y] if partner[z] < 0 and z != s and z != x]
                if free:
                    z, f = free[0]
                    partner[s], partner[x], partner[y], partner[z] = x, s, z, y
                    edge[s] = edge[x] = e
                    edge[y] = edge[z] = f
                    joined += 1
                    break
        if not joined:
            break
    return partner, edge


def _attachment_groups(extra, n_triangles):
    """Group number per triangle for `pair_triangles`: a via that ends on several triangles must not have a
    cell that is only half covered by it. Where it ends on a single triangle this may be joined; the current
    of the via then enters the whole cell."""
    group = np.zeros(n_triangles, int)
    order = np.argsort(extra.branch, kind="stable")
    limits = np.searchsorted(extra.branch[order], np.arange(1, extra.n))
    for k, entries in enumerate(np.split(order, limits)):
        for end in (extra.value[entries] > 0, extra.value[entries] < 0):
            tris = extra.tri[entries[end]]
            if len(tris) > 1:
                group[tris] = group[tris] * 1000003 + k + 1
    return group


def split_cells(centre, depth, play=0.2, reach=6e-6):
    """Halve the cells `depth` times and return the index lists of the 2^depth parts.

    In both directions 25 positions within `play` of the middle are tried. The cost of a cut is the number of
    cells near it, each fading with its distance over `reach` (m), times a penalty for unequal halves.
    """
    parts = [np.arange(len(centre))]
    positions = np.linspace(0.5 - play, 0.5 + play, 25)
    for _ in range(depth):
        halves = []
        for part in parts:
            extent = np.ptp(centre[part], 0)
            n = len(part)
            best = (np.inf,)
            for axis in (0, 1):
                if extent[axis] < 0.35 * extent.max():
                    continue
                order = np.argsort(centre[part, axis], kind="stable")
                x = centre[part[order], axis]
                cuts = np.unique(np.clip(np.round(positions * n).astype(int), 1, n - 1))
                middle = 0.5 * (x[cuts - 1] + x[cuts])
                touched = np.exp(-abs(x - middle[:, None]) / reach).sum(1)
                cost = touched * (2 * np.maximum(cuts, n - cuts) / n) ** 3
                j = int(cost.argmin())
                if cost[j] < best[0]:
                    best = (cost[j], part[order[:cuts[j]]], part[order[cuts[j]:]])
            halves += best[1:]
        parts = halves
    return parts


def _curve_rank(xy):
    """Position of every point along a space-filling curve."""
    rank = np.empty(len(xy), int)
    rank[_morton_order(xy)] = np.arange(len(xy))
    return rank


@nb.njit(cache=True, nogil=True)
def _diagonal_currents(tris, other, area, sign, side, outer, share):
    """Add the current through the diagonal to `share` (triangle, its edge, edge of the cell).

    tris : triangles that have a diagonal
    other : second triangle of the cell
    side : which edge of a triangle is the diagonal
    outer : True for the edges of a triangle that are edges of the cell
    """
    for t in tris:
        s = other[t]
        total = area[t] + area[s]
        orientation = sign[t, side[t]]
        for q, factor in ((t, -area[s] * orientation), (s, area[t] * orientation)):
            for i in range(3):
                if outer[q, i]:
                    for k in range(4):
                        share[t, side[t], k] += factor / total * sign[q, i] * share[q, i, k]


# ---------------------------------------------------------------- quadrature points
def _quad_rule(corners, triangles, current, counts, columns):
    """Product rules on quadrilaterals.

    corners : (n, 4, 2), the diagonal runs from corner 0 to corner 2
    triangles : (n, 2) the halves, corners (0, 1, 2) and (0, 2, 3)
    counts : (n, 2) number of points along edge 0-1 and across it
    columns : size of the point axis of the results
    Returns points (n, columns, 2), weights (n, columns), weight times current density per ampere
    (n, columns, 4 edges, 2) and the number of points (n,).
    """
    n = len(corners)
    points = np.zeros((n, columns, 2))
    weights = np.zeros((n, columns))
    flow = np.zeros((n, columns, 4, 2))
    for count in np.unique(counts, axis=0):
        sel = np.nonzero((counts == count).all(1))[0]
        quads = corners[sel]
        (x1, w1), (x2, w2) = (np.polynomial.legendre.leggauss(k) for k in count)
        k = 0
        for p, wp in zip(x1, w1):
            for q, wq in zip(x2, w2):
                shape = np.array([(1 - p) * (1 - q), (1 + p) * (1 - q),
                                  (1 + p) * (1 + q), (1 - p) * (1 + q)]) / 4
                shape_p = np.array([-(1 - q), 1 - q, 1 + q, -(1 + q)]) / 4
                shape_q = np.array([-(1 - p), -(1 + p), 1 + p, 1 - p]) / 4
                r, rp, rq = (np.einsum("i,nik->nk", f, quads) for f in (shape, shape_p, shape_q))
                w = wp * wq * abs(rp[:, 0] * rq[:, 1] - rp[:, 1] * rq[:, 0])
                # p > q lies in the first triangle; a point on the diagonal takes the mean of both
                first = 0.5 if abs(p - q) < 1e-9 else float(p > q)
                density = 0
                for half, part in ((0, first), (1, 1 - first)):
                    if part:
                        t = triangles[sel, half]
                        linear = current.alpha[t][..., None] * r[:, None]
                        density = density + part * (linear + current.beta[t])
                points[sel, k], weights[sel, k], flow[sel, k] = r, w, w[:, None, None] * density
                k += 1
    return points, weights, flow, counts.prod(1)


def _pad_points(points, weights, flow, count, columns):
    """Fill up to `columns` points per cell (repeats of the first one, weight 0) and split into x, y, weight
    (nc, columns) and flow (nc, edge, x / y, columns), single precision.

    The fixed number of points lets the kernels vectorise.
    """
    n, k = weights.shape
    unused = np.arange(columns)[None] >= count[:, None]
    x, y, w = np.zeros((3, n, columns), np.float32)
    j = np.zeros((n, 4, 2, columns), np.float32)
    x[:, :k], y[:, :k], w[:, :k] = points[..., 0], points[..., 1], weights
    j[..., :k] = flow.transpose(0, 2, 3, 1)
    x = np.where(unused, x[:, :1], x)
    y = np.where(unused, y[:, :1], y)
    w[unused] = 0
    j *= ~unused[:, None, None]
    return x, y, w, j


# ---------------------------------------------------------------- closed-form 1/R integrals of near pairs
@nb.njit(parallel=True, cache=True)
def _near_lists(centre, size, level, level_z, near, count_only, near_ptr, near_idx):
    """Number of cells closer to each cell than `near` sizes; writes them to near_idx unless `count_only`."""
    n = len(size)
    count = np.zeros(n, np.int64)
    for t in nb.prange(n):
        k = near_ptr[t]
        for s in range(n):
            dx = centre[t, 0] - centre[s, 0]
            dy = centre[t, 1] - centre[s, 1]
            dz = level_z[level[t]] - level_z[level[s]]
            h = max(size[t], size[s])
            if (dx * dx + dy * dy + dz * dz) / (h * h) < near * near:
                if not count_only:
                    near_idx[k] = s
                k += 1
        count[t] = k - near_ptr[t]
    return count


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _log(x, y, n):
    """y = ln x for x > 0 to 12 digits; x is overwritten. Written out because a library call would not be
    vectorised."""
    bits = x.view(np.int64)
    out = y.view(np.int64)
    # x = mantissa 2^q with the mantissa in [0.7071, 1.4142); the constant is the bit pattern of sqrt(1/2)
    for k in range(n):
        q = (bits[k] - 4604544271217802189) >> 52
        mantissa = bits[k] - (q << 52)
        out[k] = mantissa
        x[k] = np.float64(q)
    for k in range(n):
        m = y[k]
        s = (m - 1) / (m + 1)
        z = s * s
        series = 1 / 7 + z * (1 / 9 + z * (1 / 11 + z * (1 / 13 + z / 15)))
        series = 1 + z * (1 / 3 + z * (0.2 + z * series))
        y[k] = x[k] * 0.6931471805599453 + 2 * s * series


@nb.njit(inline="always", fastmath=True, error_model="numpy")
def _atan2_upper(y, x):
    """arctan2(y, x) for y >= 0, without branches that would stop vectorisation."""
    a = abs(x)
    steep = y > a
    u = a if steep else y
    v = y if steep else a
    z = u / (v + 1e-300)
    high = z > 0.41421356237309503  # tan(pi / 8)
    s = (z - 1) / (z + 1) if high else z
    q = s * s
    r = 1 / 13 - q * (1 / 15 - q * (1 / 17 - q * (1 / 19 - q * (1 / 21 - q / 23))))
    r = s * (1 - q * (1 / 3 - q * (0.2 - q * (1 / 7 - q * (1 / 9 - q * (1 / 11 - q * r))))))
    r = r + 0.7853981633974483 if high else r
    r = 1.5707963267948966 - r if steep else r
    return 3.141592653589793 - r if x < 0 else r


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _static_row(cell, first, last, near_idx, start, V, area, rule, alpha, beta, dz, near_A, near_V, work):
    """1/(4 pi R) integrals of one target cell against its near partners near_idx[first:last].

    The source triangles are integrated in closed form (potential of a triangle with constant and linear
    density: edge logarithms and the solid angle), the target triangles with the points of `rule`. All source
    triangles are handled at once, each inner loop runs over them; the many short loops over plain arrays are
    what the compiler can vectorise.

    V, area, alpha, beta, dz : in um; near_A, near_V : results in m and m^3
    rule : (q, 4) barycentric coordinates and weights
    work : (38, number of source triangles) scratch
    """
    m = 0
    for e in range(first, last):
        for s in range(start[near_idx[e]], start[near_idx[e] + 1]):
            for i in range(3):
                work[2 * i, m] = V[s, i, 0]
                work[2 * i + 1, m] = V[s, i, 1]
            work[6, m] = dz[e - first]
            m += 1
    x0, y0, x1, y1, x2, y2 = work[0], work[1], work[2], work[3], work[4], work[5]
    d, twice_area = work[6], work[7]
    for k in range(m):
        twice_area[k] = abs((x1[k] - x0[k]) * (y2[k] - y0[k]) - (x2[k] - x0[k]) * (y1[k] - y0[k]))
    for i in range(3):  # edge i runs from corner i + 1 to corner i + 2: unit vector
        ax, ay = work[2 * ((i + 1) % 3)], work[2 * ((i + 1) % 3) + 1]
        bx, by = work[2 * ((i + 2) % 3)], work[2 * ((i + 2) % 3) + 1]
        lx, ly = work[8 + 2 * i], work[9 + 2 * i]
        for k in range(m):
            u = bx[k] - ax[k]
            v = by[k] - ay[k]
            r = 1 / np.sqrt(u * u + v * v)
            lx[k] = u * r
            ly[k] = v * r

    # sums over the target points; P, Q = integrals of 1 / R and r' / R over the source triangle k:
    # rows 3 i, 3 i + 1, 3 i + 2: J_i . Q, J_ix P, J_iy P for target edge i; row 12: P
    sums = work[14:30, :]
    sums[:, :m] = 0
    I0, Ix, Iy, R0, R1, R2 = work[30], work[31], work[32], work[33], work[34], work[35]
    ratio, log_ratio = work[36], work[37]
    for t in range(start[cell], start[cell + 1]):
        for q in range(len(rule)):
            rx = rule[q, 0] * V[t, 0, 0] + rule[q, 1] * V[t, 1, 0] + rule[q, 2] * V[t, 2, 0]
            ry = rule[q, 0] * V[t, 0, 1] + rule[q, 1] * V[t, 1, 1] + rule[q, 2] * V[t, 2, 1]
            w = rule[q, 3] * area[t]
            for k in range(m):
                u = x0[k] - rx
                v = y0[k] - ry
                R0[k] = np.sqrt(u * u + v * v + d[k] * d[k])
            for k in range(m):
                u = x1[k] - rx
                v = y1[k] - ry
                R1[k] = np.sqrt(u * u + v * v + d[k] * d[k])
            for k in range(m):
                u = x2[k] - rx
                v = y2[k] - ry
                R2[k] = np.sqrt(u * u + v * v + d[k] * d[k])
            for k in range(m):  # solid angle of the triangle seen from the point
                a0 = x0[k] - rx
                b0 = y0[k] - ry
                a1 = x1[k] - rx
                b1 = y1[k] - ry
                a2 = x2[k] - rx
                b2 = y2[k] - ry
                dd = d[k] * d[k]
                n = (R0[k] * R1[k] * R2[k] + (a0 * a1 + b0 * b1 + dd) * R2[k]
                     + (a0 * a2 + b0 * b2 + dd) * R1[k] + (a1 * a2 + b1 * b2 + dd) * R0[k])
                I0[k] = -2 * d[k] * _atan2_upper(twice_area[k] * d[k], n)
                Ix[k] = 0
                Iy[k] = 0
            for i in range(3):
                ax, ay = work[2 * ((i + 1) % 3)], work[2 * ((i + 1) % 3) + 1]
                bx, by = work[2 * ((i + 2) % 3)], work[2 * ((i + 2) % 3) + 1]
                lx, ly = work[8 + 2 * i], work[9 + 2 * i]
                Rm, Rp = work[33 + (i + 1) % 3], work[33 + (i + 2) % 3]
                for k in range(m):
                    mx = ax[k] - rx
                    my = ay[k] - ry
                    lm = mx * lx[k] + my * ly[k]
                    lp = (bx[k] - rx) * lx[k] + (by[k] - ry) * ly[k]
                    h = mx * ly[k] - my * lx[k]
                    r2 = h * h + d[k] * d[k] + 1e-24
                    # R + l without cancellation for l < 0
                    fp = Rp[k] + lp if lp >= 0 else r2 / (Rp[k] - lp)
                    fm = Rm[k] + lm if lm >= 0 else r2 / (Rm[k] - lm)
                    ratio[k] = fp / fm
                _log(ratio, log_ratio, m)
                for k in range(m):
                    mx = ax[k] - rx
                    my = ay[k] - ry
                    lm = mx * lx[k] + my * ly[k]
                    lp = (bx[k] - rx) * lx[k] + (by[k] - ry) * ly[k]
                    h = mx * ly[k] - my * lx[k]
                    r2 = h * h + d[k] * d[k]
                    z = 0.5 * (r2 * log_ratio[k] + lp * Rp[k] - lm * Rm[k])
                    I0[k] += h * log_ratio[k]
                    Ix[k] += ly[k] * z
                    Iy[k] -= lx[k] * z
            for k in range(m):  # so far relative to the point
                Ix[k] += rx * I0[k]
                Iy[k] += ry * I0[k]
            potential = sums[12]
            for k in range(m):
                potential[k] += w * I0[k]
            for i in range(4):
                u = w * (alpha[t, i] * rx + beta[t, i, 0])
                v = w * (alpha[t, i] * ry + beta[t, i, 1])
                sum_r, sum_x, sum_y = sums[3 * i], sums[3 * i + 1], sums[3 * i + 2]
                if u == 0 and v == 0:
                    continue
                for k in range(m):
                    sum_r[k] += u * Ix[k] + v * Iy[k]
                for k in range(m):
                    sum_x[k] += u * I0[k]
                for k in range(m):
                    sum_y[k] += v * I0[k]

    m = 0
    f = 1e-6 / FOUR_PI  # from um to m
    for e in range(first, last):
        for i in range(4):
            for j in range(4):
                near_A[e, i, j] = 0
        near_V[e] = 0
        for s in range(start[near_idx[e]], start[near_idx[e] + 1]):
            near_V[e] += sums[12, m] * f * 1e-12
            for i in range(4):
                a = sums[3 * i, m] * f
                b = sums[3 * i + 1, m] * f
                c = sums[3 * i + 2, m] * f
                for j in range(4):
                    near_A[e, i, j] += alpha[s, j] * a + beta[s, j, 0] * b + beta[s, j, 1] * c
            m += 1


@nb.njit(parallel=True, cache=True)
def _static_integrals(near_ptr, near_idx, start, V, area, alpha, beta, level, height, rule, near_A, near_V):
    """1/(4 pi R) integrals of all near pairs. height (L, L): distance between the planes of source and target,
    rule: points in the target triangles, see `_static_row`. Input in m; the rows work in um to avoid tiny numbers."""
    n = len(near_ptr) - 1
    V = V * 1e6
    area = area * 1e12
    alpha = alpha * 1e-12
    beta = beta * 1e-6
    longest = 0
    for t in range(n):
        longest = max(longest, near_ptr[t + 1] - near_ptr[t])
    chunks = 32  # of about the same number of pairs, one scratch array each
    limits = np.zeros(chunks + 1, np.int64)
    limits[chunks] = n
    for k in range(1, chunks):
        limits[k] = np.searchsorted(near_ptr, near_ptr[n] * k // chunks)
    for k in nb.prange(chunks):
        work = np.empty((38, 2 * longest + 8))
        dz = np.empty(longest)
        for t in range(limits[k], limits[k + 1]):
            for e in range(near_ptr[t], near_ptr[t + 1]):
                dz[e - near_ptr[t]] = height[level[t], level[near_idx[e]]] * 1e6
            _static_row(t, near_ptr[t], near_ptr[t + 1], near_idx, start, V, area, rule, alpha, beta, dz,
                        near_A, near_V, work)


@nb.njit(cache=True, nogil=True)
def _average_orders(near_ptr, near_idx, near_A, near_V):
    """Mean of both orders of every pair (which cell is integrated in closed form and which with points).

    The partners of a cell are in ascending order, so one counter per cell finds the entry of the other order.
    """
    n = len(near_ptr) - 1
    position = near_ptr[:n].copy()
    for t in range(n):
        for e in range(near_ptr[t], near_ptr[t + 1]):
            s = near_idx[e]
            f = position[s]
            position[s] += 1
            if s < t:
                continue
            near_V[e] = near_V[f] = 0.5 * (near_V[e] + near_V[f])
            for i in range(4):
                for j in range(4 if s > t else i + 1):
                    v = 0.5 * (near_A[e, i, j] + near_A[f, j, i])
                    near_A[e, i, j] = v
                    near_A[f, j, i] = v


def _divided_rule(k):
    """Barycentric coordinates and weights (7 * 4^k, 4) of the 7-point rule on a triangle divided k times into four."""
    parts = np.eye(3)[None]
    for _ in range(k):
        a, b, c = parts.transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        quarters = (a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)
        parts = np.concatenate([np.stack(corners, 1) for corners in quarters])
    points = np.einsum("qi,tij->tqj", TRI7_BARY, parts).reshape(-1, 3)
    return np.c_[points, np.tile(TRI7_W, len(parts)) / len(parts)]


# ---------------------------------------------------------------- vertical currents
@nb.njit(cache=True, nogil=True, error_model="numpy")
def rod_inductance(z0, z1, xy, radius, image=True):
    """Partial inductances / mu0 (n, n), in m, of vertical rods from z0 to z1 at xy (n, 2). They are treated
    as thin filaments; the self terms, and rods on the same axis, use the radius as distance.

    image : add the mirror image in the plane z = 0 (a perfectly conducting ground plane).
    """
    n = len(z0)
    L = np.empty((n, n))

    def part(s, d):  # antiderivative of the double integral of 1 / R over two parallel filaments
        return s * np.arcsinh(s / d) - np.sqrt(s * s + d * d)

    for i in range(n):
        for j in range(i + 1):
            d = np.sqrt((xy[i, 0] - xy[j, 0]) ** 2 + (xy[i, 1] - xy[j, 1]) ** 2)
            d = min(radius[i], radius[j]) if d < 1e-12 else d
            v = (part(z1[i] - z0[j], d) - part(z1[i] - z1[j], d) - part(z0[i] - z0[j], d)
                 + part(z0[i] - z1[j], d))
            if image:
                v = (v + part(z1[i] + z1[j], d) - part(z1[i] + z0[j], d) - part(z0[i] + z1[j], d)
                     + part(z0[i] + z0[j], d))
            L[i, j] = L[j, i] = v / FOUR_PI
    return L


class ExtraBranches:
    """Branches that are not cell edges: pieces of vias between two metal levels, and lateral port sources.

    n : number of branches
    tri, branch, value : triplets, share of the current of a branch in each mesh triangle where it starts (+,
        the current is taken from the metal) or ends (-)
    xy : (n, 2) position in m
    z0, z1 : (n,) heights of the lower and the upper end in m
    drill : (n,) diameter in m
    resistance : (n,) ohm, in series
    lateral : (n,) True for a source without length and inductance
    """

    def __init__(self, mesh, level_z):
        """Without any branch yet. level_z : {name of a metal level or plane: height in m}; "gnd" is at 0."""
        self._mesh = mesh
        self._level_z = {"gnd": 0.0, **level_z}
        self.n = 0
        self.tri = np.zeros(0, int)
        self.branch = np.zeros(0, int)
        self.value = np.zeros(0)
        self.xy = np.zeros((0, 2))
        self.z0 = np.zeros(0)
        self.z1 = np.zeros(0)
        self.drill = np.zeros(0)
        self.resistance = np.zeros(0)
        self.lateral = np.zeros(0, bool)

    @classmethod
    def from_mesh(cls, mesh, level_z, resistance=None):
        """One branch per entry of mesh.via_segments, in the same order. Its current flows down: it is taken
        from the triangles of the upper level and given to those of the lower one, evenly per area or in
        the shares that come with the segment (`ChipMesh`).

        level_z : {name: height in m}; resistance : ohm per segment (default 0).
        """
        out = cls(mesh, level_z)
        segments = mesh.via_segments
        out.n = len(segments)
        if not segments:
            return out
        tri, branch, value = [], [], []
        for k, segment in enumerate(segments):
            for tris, share, sign in ((segment["top_tris"], segment["top_share"], 1.0),
                                      (segment["bottom_tris"], segment["bottom_share"], -1.0)):
                if tris is not None:  # None: this end is on a plane
                    tri.append(tris)
                    branch.append(np.full(len(tris), k))
                    value.append(sign * (mesh.area[tris] / mesh.area[tris].sum() if share is None else share))
        out.tri, out.branch, out.value = (np.concatenate(x) for x in (tri, branch, value))
        vias = [mesh.vias[segment["via"]] for segment in segments]
        out.xy = np.array([v.xy for v in vias], float)
        out.drill = np.array([v.drill for v in vias], float)
        out.z0 = np.array([out._level_z[segment["bottom"]] for segment in segments], float)
        out.z1 = np.array([out._level_z[segment["top"]] for segment in segments], float)
        out.resistance = np.zeros(out.n) if resistance is None else np.array(resistance, float)
        out.lateral = np.zeros(out.n, bool)
        return out

    def add_lateral(self, plus, minus, resistance):
        """Append a source between two places of the metal: its current is taken from the triangles of `plus`
        and given to those of `minus`. It has no inductance; `resistance` (ohm) is in series.

        plus, minus : (triangles, shares), the shares of each side add up to 1
        Returns the number of the branch.
        """
        mesh = self._mesh
        tri_plus, tri_minus = np.asarray(plus[0], int), np.asarray(minus[0], int)
        share_plus, share_minus = np.asarray(plus[1], float), np.asarray(minus[1], float)
        k = self.n
        self.n += 1
        self.tri = np.r_[self.tri, tri_plus, tri_minus]
        self.branch = np.r_[self.branch, np.full(len(share_plus) + len(share_minus), k)]
        self.value = np.r_[self.value, share_plus, -share_minus]
        z = self._level_z[mesh.layer_names[mesh.tri_layer[tri_plus[0]]]]
        self.xy = np.vstack([self.xy, share_plus @ mesh.centroid[tri_plus]])
        self.z0 = np.r_[self.z0, z]
        self.z1 = np.r_[self.z1, z]
        self.drill = np.r_[self.drill, 2 * np.sqrt(mesh.area[tri_plus].sum() / np.pi)]
        self.resistance = np.r_[self.resistance, resistance]
        self.lateral = np.r_[self.lateral, True]
        return k


# ---------------------------------------------------------------- all cells of a mesh
class Cells:
    """Cells, branches and frequency-independent integrals of a mesh (see the module text).

    mesh : triangle mesh; mesh.cell (cell number per triangle, at most two triangles with the same number)
        says which triangles belong together. Without it they are paired here.
    level_z : heights of mesh.layer_names in m
    extra : ExtraBranches
    leaf : cells per leaf of the tree; the depth is the smallest that brings the mean below it
    near, medium, fine : distances, in cell sizes, at which the quadrature changes; medium None: MEDIUM, FILM_MEDIUM
        with thin films
    spacing : wanted distance of the points of the fine rule in m

    Lengths are in m except in `arrays`.
    n_cells, n_edges, n_extra, n_branches : numbers; the branches are the cell edges, then the extra branches
    depth, leaf_start : cells of leaf k are leaf_start[k] .. leaf_start[k + 1] - 1, of 2^depth leaves
    centre (nc, 2), level, size, area (nc,) : centroid, metal level, longest triangle edge and area of a cell
    branch_xy (n_branches, 2) : position of a branch
    first_cell, last_cell : lowest and highest cell a branch touches
    home_cell : the cell a branch is counted with
    inc_ptr, inc_cell, inc_value : incidence in compressed columns, column = branch: current it takes out of
        each cell, per ampere
    cell_edges (nc, 4) : edges of a cell, -1 where there is none
    edge_cells (n_edges, 2) : the cells an edge current leaves and enters
    edge_moment (n_edges, 4) : integral of its current density over these two cells, x and y each, um
    level_pair (L, L) : number of an unordered pair of levels
    pair_dz2 : squared height difference of each such pair, um^2
    sort_key : sorts cells by level, then by number
    n_nodes : length of the table of the smooth kernel for near pairs (over sqrt(distance), step NODE_STEP)
    thresholds : (near, medium, fine)
    arrays : CellArrays
    extra : the ExtraBranches given
    cell_of_triangle : cell of each mesh triangle
    kept_edges : True for the mesh edges that are cell edges; edge k is the k-th of them
    """

    def __init__(self, mesh, level_z, extra, leaf=150, near=2.0, medium=None, fine=1.0, spacing=3e-6):
        level_z = np.asarray(level_z, float)
        self.extra = extra
        triangles = self._build_cells(mesh, extra, leaf)
        if medium is None:
            medium = FILM_MEDIUM if self._has_film(level_z) else MEDIUM
        self.thresholds = (near, medium, fine)
        current = self._edge_currents(mesh, triangles)
        points = quad_points(triangles.verts, TRI7_BARY)  # (nt, 7, 2)
        weights = TRI7_W[None] * triangles.area[:, None]
        mid_rule, fine_rule = self._quadrature(triangles, current, points, weights, spacing)
        near_lists = self._near_integrals(triangles, current, level_z)
        density = current.alpha[:, None, :, None] * points[:, :, None] + current.beta[:, None]
        gram = np.einsum("tq,tqid,tqjd->tij", weights, density, density)
        gram = np.add.reduceat(gram, triangles.start[:-1], 0)
        self._incidence(mesh, extra)
        self._scaled_arrays(level_z, current.moment, mid_rule, fine_rule, near_lists, gram)

    def _has_film(self, level_z):
        """True if two metals face each other closer than 1 / FILM of the longest cell: their capacitance is the small
        difference of two large potentials, and centre values (beyond `medium` cells) do not cancel (decision 118)."""
        gap = np.abs(level_z[:, None] - level_z)
        gap = gap[(self._metal[:, None] != self._metal) & (gap > 0)]
        return bool(gap.size and self.size.max() > FILM * gap.min())

    def _build_cells(self, mesh, extra, leaf):
        """Join the triangles to cells and sort these into the tree."""
        nt = len(mesh.tris)
        cell = getattr(mesh, "cell", None)
        if cell is None:
            partner, common_edge = pair_triangles(mesh, _attachment_groups(extra, nt))
        else:
            if np.bincount(cell).max() > 2:
                raise ValueError("a cell of the mesh has more than two triangles")
            partner, common_edge = np.full(nt, -1), np.full(nt, -1)
            e = np.nonzero(cell[mesh.tp] == cell[mesh.tm])[0]
            partner[mesh.tp[e]], partner[mesh.tm[e]] = mesh.tm[e], mesh.tp[e]
            common_edge[mesh.tp[e]] = common_edge[mesh.tm[e]] = e

        first = np.nonzero((partner < 0) | (np.arange(nt) < partner))[0]
        second = partner[first]
        single = second < 0
        a1, a2 = mesh.area[first], np.where(single, 0, mesh.area[second])
        c1, c2 = mesh.centroid[first], mesh.centroid[second]
        centre = np.where(single[:, None], c1, (a1[:, None] * c1 + a2[:, None] * c2) / (a1 + a2)[:, None])

        self.n_cells = nc = len(first)
        self.depth = max(0, int(np.ceil(np.log2(nc / leaf))))
        parts = split_cells(centre, self.depth)
        self.leaf_start = np.r_[0, np.cumsum([len(p) for p in parts])]
        level = mesh.tri_layer[first]
        order = np.concatenate([p[np.lexsort((_curve_rank(centre[p]), level[p]))] for p in parts])
        self.centre = centre[order]

        pair = np.c_[first[order], second[order]]
        original = pair[pair >= 0]
        start = np.r_[0, np.cumsum(1 + (pair[:, 1] >= 0))]
        renumbered = np.empty(nt, int)  # new number of a mesh triangle
        renumbered[original] = np.arange(nt)
        tri = _Triangles(original=original, cell=np.repeat(np.arange(nc), np.diff(start)), start=start,
                         pair=np.where(pair >= 0, renumbered[pair], -1), diagonal=common_edge[original],
                         verts=mesh.verts[original], area=mesh.area[original])
        self.cell_of_triangle = tri.cell[renumbered]
        self.level = level[order].astype(np.int64)
        self.area = np.add.reduceat(tri.area, start[:-1])
        self._box = (np.minimum.reduceat(tri.verts.min(1), start[:-1]),
                     np.maximum.reduceat(tri.verts.max(1), start[:-1]))
        self._metal = np.asarray(getattr(mesh, "metal", np.arange(len(mesh.layer_names))))
        longest = np.max(np.linalg.norm(tri.verts - np.roll(tri.verts, 1, 1), axis=-1), 1)
        self.size = np.maximum.reduceat(longest, start[:-1])
        return tri

    def _edge_currents(self, mesh, tri):
        """Number the cell edges and express the current density on every triangle by their currents."""
        nt, nc = len(tri.area), self.n_cells
        basis = mesh.tri_basis[tri.original].astype(np.int64)
        sign = np.where(basis >= 0, mesh.tri_sign[tri.original], 0.0)
        has_diagonal = tri.diagonal >= 0
        self.kept_edges = np.ones(mesh.n_basis, bool)
        self.kept_edges[tri.diagonal[has_diagonal]] = False
        self.n_edges = int(self.kept_edges.sum())
        new_edge = np.where(self.kept_edges, np.cumsum(self.kept_edges) - 1, -1)

        # The four edge slots of a cell: a single triangle fills them from 0 on; in a pair the first triangle
        # has the slots 0 and 1, the second one 2 and 3.
        outer = (basis >= 0) & (basis != tri.diagonal[:, None])
        is_first = np.arange(nt) == tri.pair[tri.cell, 0]
        running = np.cumsum(outer, 1) - 1
        t, i = np.nonzero(outer)
        slot = np.where(is_first[t], 0, 2) + running[t, i]
        self.cell_edges = np.full((nc, 4), -1, np.int64)
        self.cell_edges[tri.cell[t], slot] = new_edge[basis[t, i]]

        # current through edge i of a triangle per ampere through edge k of its cell
        share = np.zeros((nt, 3, 4))
        share[t, i, slot] = 1
        diagonal_side = np.argmax(basis == tri.diagonal[:, None], 1)
        other = np.where(is_first, tri.pair[tri.cell, 1], tri.pair[tri.cell, 0])
        _diagonal_currents(np.nonzero(has_diagonal)[0], other, tri.area, sign, diagonal_side, outer, share)

        # an edge current I spreads as +-I (r - v) / (2 A), v = corner opposite the edge
        amplitude = sign / (2 * tri.area[:, None])
        alpha = np.einsum("ti,tik->tk", amplitude, share)
        beta = -np.einsum("ti,tid,tik->tkd", amplitude, tri.verts, share)
        moment = tri.area[:, None, None] * (alpha[..., None] * tri.verts.mean(1)[:, None] + beta)
        return _Currents(alpha, beta, np.add.reduceat(moment, tri.start[:-1], 0), diagonal_side)

    def _quadrature(self, tri, current, points, weights, spacing):
        """Medium and fine rule, each (points, weights, weight times current density, number of points)."""
        nc = self.n_cells
        V, alpha, beta = tri.verts, current.alpha, current.beta
        medium, fine = ((np.zeros((nc, m, 2)), np.zeros((nc, m)), np.zeros((nc, m, 4, 2)), np.full(nc, n))
                        for m, n in ((4, 3), (FINE_COLUMNS, 7)))

        single = np.nonzero(tri.pair[:, 1] < 0)[0]  # triangles: medium rule 3 points, fine rule 7
        t = tri.pair[single, 0]
        three = np.stack([(V[t].sum(1) + 3 * V[t, i]) / 6 for i in range(3)], 1)
        third = np.repeat(tri.area[t][:, None] / 3, 3, 1)
        for rule, r, w in ((medium, three, third), (fine, points[t], weights[t])):
            n = r.shape[1]
            density = alpha[t][:, None, :, None] * r[:, :, None] + beta[t][:, None]
            rule[0][single, :n] = r
            rule[1][single, :n] = w
            rule[2][single, :n] = w[..., None, None] * density

        # quadrilaterals: the diagonal joins the corners 0 and 2, the triangles are (0, 1, 2) and (0, 2, 3)
        quads = np.nonzero(tri.pair[:, 1] >= 0)[0]
        halves = tri.pair[quads]
        t1, t2 = halves.T
        k1, k2 = current.diagonal_side[t1], current.diagonal_side[t2]
        corners = np.stack([V[t1, (k1 + 1) % 3], V[t1, k1], V[t1, (k1 + 2) % 3], V[t2, k2]], 1)
        side = np.linalg.norm(np.roll(corners, -1, 1) - corners, axis=2)
        extent = np.c_[np.maximum(side[:, 0], side[:, 2]), np.maximum(side[:, 1], side[:, 3])]
        counts = np.clip(np.ceil(extent / spacing), 2, 5).astype(int)
        along = counts[:, :1] >= counts[:, 1:]
        counts = np.where(along, np.minimum(counts, [5, 3]), np.minimum(counts, [3, 5]))
        for rule, n_points in ((fine, counts), (medium, np.full_like(counts, 2))):
            r, w, flow, n = _quad_rule(corners, halves, current, n_points, rule[1].shape[1])
            # the density jumps at the diagonal: spread the error so that the sum is the exact integral
            error = current.moment[quads] - flow.sum(1)
            flow += (w / w.sum(1)[:, None])[..., None, None] * error[:, None]
            for target, value in zip(rule, (r, w, flow, n)):
                target[quads] = value
        return medium, fine

    def _near_integrals(self, tri, current, level_z):
        """Lists of the near pairs (every order, with the cell itself) and their closed-form integrals."""
        near = self.thresholds[0]
        none = np.zeros(self.n_cells + 1, np.int64)
        with _NUMBA_THREADS:
            count = _near_lists(self.centre, self.size, self.level, level_z, near, True, none, none)
            near_ptr = np.r_[0, np.cumsum(count)]
            near_idx = np.empty(near_ptr[-1], np.int64)
            _near_lists(self.centre, self.size, self.level, level_z, near, False, near_ptr, near_idx)
        self._closed_form = tri.start, tri.verts, tri.area, current.alpha, current.beta, self.level
        near_A, near_V = self._closed_integrals(near_ptr, near_idx, abs(level_z[:, None] - level_z))
        return near_ptr, near_idx, near_A, near_V

    def _closed_integrals(self, near_ptr, near_idx, height):
        """near_A and near_V of the listed pairs in m and m^3; height (L, L): distance of the two planes."""
        near_A, near_V = np.empty((near_ptr[-1], 4, 4)), np.empty(near_ptr[-1])
        with _NUMBA_THREADS:
            _static_integrals(near_ptr, near_idx, *self._closed_form, height, _divided_rule(0), near_A, near_V)
            for k, which in self._film_pairs(near_ptr, near_idx, height):
                A, V = np.empty((which.sum(), 4, 4)), np.empty(which.sum())
                _static_integrals(np.r_[0, np.cumsum(which)][near_ptr], near_idx[which], *self._closed_form, height,
                                  _divided_rule(k), A, V)
                near_A[which], near_V[which] = A, V
        _average_orders(near_ptr, near_idx, near_A, near_V)
        return near_A, near_V

    def _film_pairs(self, near_ptr, near_idx, height):
        """Pairs that need more points because two metals face each other at a distance much smaller than the cells.

        The capacitance of a thin film is the small difference between the potential of a cell on its own plane and
        on the other one. The errors of the points cancel if the cells of both planes lie on top of each other, as in
        the sheets of one metal, but not in general: a cell of the other metal that ends in the middle of a triangle
        leaves a kink in the potential. Yields (number of divisions, mask of the pairs)."""
        metal = self._metal[self.level]
        target = np.repeat(np.arange(self.n_cells), np.diff(near_ptr))
        films = np.where((self._metal[:, None] != self._metal) & (height > 0), height, np.inf)
        if not self.size.max() > FILM * films.min():
            return
        low, high = self._box
        touching = np.all((low[target] <= high[near_idx]) & (low[near_idx] <= high[target]), 1)
        gap = films[self.level[target], self.level[near_idx]]
        facing = touching & (np.maximum(self.size[target], self.size[near_idx]) > FILM * gap)
        thinnest = np.full(self.n_cells, np.inf)
        np.minimum.at(thinnest, target[facing], gap[facing])
        # the cells of one plane next to each other need the same accuracy
        gap = np.where(facing, gap, np.where(touching & (metal[target] == metal[near_idx]),
                                             np.maximum(thinnest[target], thinnest[near_idx]), np.inf))
        ratio = np.maximum(self.size[target], self.size[near_idx]) / gap
        divisions = np.ceil(np.log(np.maximum(ratio, 1e-9) / FILM) / np.log(3))
        # so do all other near pairs of cells at a film: the potentials of the two planes differ by film / plate only
        at_film = np.isfinite(thinnest)
        divisions = np.where(at_film[target] & at_film[near_idx], np.maximum(divisions, DIVISIONS_BESIDE), divisions)
        for k in range(1, MOST_DIVISIONS + 1):
            which = (divisions == k) if k < MOST_DIVISIONS else (divisions >= k)
            if which.any():
                yield k, which

    def set_images(self, distance):
        """Integrate images of the source in closed form as well, for all near pairs.

        distance (IMAGES, L, L): distances of the images per pair of levels in m, 0 where there is none. The images are
        part of the smooth kernel, but if the reflecting interface is much closer than the cells are long, the few
        points of the quadrature miss their peak. The kernels then integrate only the rest with points. Pairs of cells
        that are short enough do without images."""
        if self._image_distance is not None and np.array_equal(distance, self._image_distance):
            return
        self._image_distance = distance
        arrays = self.arrays
        target = np.repeat(np.arange(self.n_cells), np.diff(arrays.near_ptr))
        pair = self.level[target], self.level[arrays.near_idx]
        longer = np.maximum(self.size[target], self.size[arrays.near_idx])
        has_image = (distance[0][pair] > 0) & (distance[0][pair] < IMAGE_RANGE * longer)
        image_A = np.zeros((has_image.sum(), IMAGES, 4, 4), np.float32)
        image_V = np.zeros(image_A.shape[:2], np.float32)
        for k in range(IMAGES):
            there = has_image & (distance[k][pair] > 0)
            if there.any():
                A, V = self._closed_integrals(np.r_[0, np.cumsum(there)][arrays.near_ptr], arrays.near_idx[there],
                                              distance[k])
                row = there[has_image]
                image_A[row, k], image_V[row, k] = A * UM, V * UM**3
        self.arrays = arrays._replace(image_entry=np.where(has_image, np.cumsum(has_image) - 1, -1),
                                      image_A=image_A, image_V=image_V)

    def _incidence(self, mesh, extra):
        """Which cells each branch leaves and enters, and where the branches are."""
        n_edges = self.n_edges
        leaves = self.cell_of_triangle[mesh.tp[self.kept_edges]].astype(np.int64)
        enters = self.cell_of_triangle[mesh.tm[self.kept_edges]].astype(np.int64)
        self.edge_cells = np.stack([leaves, enters], 1).astype(np.int32)
        self.n_extra = extra.n
        self.n_branches = n_edges + extra.n
        rows = np.r_[leaves, enters, self.cell_of_triangle[extra.tri]]
        columns = np.r_[np.arange(n_edges), np.arange(n_edges), n_edges + extra.branch]
        values = np.r_[np.ones(n_edges), -np.ones(n_edges), extra.value]
        D = sp.csc_matrix((values, (rows, columns)), (self.n_cells, self.n_branches))
        D.sum_duplicates()
        D.sort_indices()
        if np.diff(D.indptr).min() == 0:
            raise ValueError("a via segment or source does not touch any metal level")
        self.inc_ptr = D.indptr.astype(np.int64)
        self.inc_cell = D.indices.astype(np.int64)
        self.inc_value = D.data
        self.first_cell = np.minimum.reduceat(D.indices, D.indptr[:-1])
        self.last_cell = np.maximum.reduceat(D.indices, D.indptr[:-1])
        self.home_cell = D.indices[D.indptr[:-1]]
        self.branch_xy = np.r_[(self.centre[leaves] + self.centre[enters]) / 2, extra.xy]

    def _scaled_arrays(self, level_z, moment, mid_rule, fine_rule, near_lists, gram):
        """The arrays of the kernels. Coordinates are relative to the middle, float32 has few digits."""
        def single(x, scale):
            return np.ascontiguousarray(x * scale, np.float32)

        def scaled_rule(rule, columns):
            r, w, flow, n = rule
            return _pad_points((r - middle) * UM, w * UM**2, flow * UM, n, columns)

        middle = 0.5 * (self.centre.min(0) + self.centre.max(0))
        near_ptr, near_idx, near_A, near_V = near_lists
        self.arrays = CellArrays(
            single(self.centre - middle, UM), single(level_z, UM), self.level.astype(np.int32),
            single(self.size, UM), single(self.area, UM**2),
            *scaled_rule(mid_rule, 4), *scaled_rule(fine_rule, 16), fine_rule[3].astype(np.int32),
            near_ptr, near_idx, single(near_A, UM), single(near_V, UM**3),
            single(gram, 1.0), single(moment, UM), np.full(len(near_idx), -1, np.int64),
            np.empty((0, IMAGES, 4, 4), np.float32), np.empty((0, IMAGES), np.float32))
        self._image_distance = None

        edge_moment = np.zeros((self.n_edges, 4))
        c, k = np.nonzero(self.cell_edges >= 0)
        e = self.cell_edges[c, k]
        column = np.where(self.edge_cells[e, 0] == c, 0, 2)
        edge_moment[e, column] = moment[c, k, 0]
        edge_moment[e, column + 1] = moment[c, k, 1]
        self.edge_moment = single(edge_moment, UM)

        n_levels = len(level_z)
        i, j = np.triu_indices(n_levels)
        self.level_pair = np.zeros((n_levels, n_levels), np.int32)
        self.level_pair[i, j] = self.level_pair[j, i] = np.arange(len(i))
        self.pair_dz2 = np.zeros(len(i))
        self.pair_dz2[self.level_pair] = ((level_z[:, None] - level_z[None]) * UM) ** 2
        self.sort_key = self.level * self.n_cells + np.arange(self.n_cells)
        # the table reaches past the largest distance of two points: `medium` cells plus their own extent
        reach = (self.thresholds[1] + 2.5) * self.size.max() * UM
        self.n_nodes = int(np.sqrt(reach) / NODE_STEP) + 4
