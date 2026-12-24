"""Potentials of all near cell pairs of the full matrix, applied to given currents and charges.

The residual b - A x of the full matrix (see `correction`) needs every pair of cells once. Pairs farther
apart than the medium threshold couple through the cell centres; the closer ones are computed here, with
the same quadrature as in the matrix of the tree solver, but without ever storing a coupling:

- Each cell has two rules, a medium one (at most 2 x 2 points) and a fine one (at most 5 x 3 points). The
  distance of a pair in cell sizes decides which rule both cells use. Across a very narrow cell one point
  is enough, because the 1/R part of close pairs is integrated in closed form (`near_A`, `near_V` of the
  cells) and only the smooth rest of the Green's function is left for the quadrature. Points at the same
  position along a narrow cell are therefore merged into their centre of gravity.
- Currents and charges are first spread to the quadrature points. The potentials are summed there and are
  distributed to cell edges and cells only once, after the last pair.
- The source points of a target cell are gathered in batches that fit into the first-level cache. The
  loops over a batch are long and simple, so they vectorise.

Every unordered pair s <= t is visited once and acts in both directions; a cell on itself gets the weight
1/2 in both of them.

Usage, once per mesh: `near = NearRules(cells)`. Once per frequency: `J = near.point_currents(Ic, Q)`, then
`near.pairs(...)` for ranges of target cells, each thread with its own arrays from `near.fields(P)`, and
finally `near.distribute(...)` with the sum of these arrays. P is the number of right-hand sides. Fields
with 6 P columns hold x and y component per right-hand side, then the scalar part, real parts first,
imaginary parts in the second half.
"""

import numba as nb
import numpy as np

from .kernels import FOUR_PI, IMAGES

NARROW = 0.15  # cells with area < NARROW * size^2 (longer than about 6.7 widths) get one point across
BATCH = 256  # source points per batch

# kind of a near pair: sum of these flags
FINE = 1  # both cells use the fine rule instead of the medium one
CLOSED = 2  # the 1/R part is in the list of closed-form integrals

# rows of the source batch in `_batch_fields`
_X, _Y, _DZ2 = 0, 1, 2  # source position, squared height difference
_SINGULAR = 3  # 1 if the quadrature includes the 1/R part, else 0
_FACTOR = 4  # 4 rows: factors of 1/R in A (real, imaginary) and V (real, imaginary)
_INV_R = 8
_FRACTION = 9  # position within the table step
_KERNEL = 10  # 4 rows: Green's functions A (real, imaginary) and V (real, imaginary)


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _pair_list(centre, level_z, level, size, near_ptr, near_idx, near, medium, fine, count_only, ptr, source,
               kind, entry):
    """List of all cell pairs s <= t closer than `medium` cell sizes, ordered by t; returns their number.

    ptr[t] .. ptr[t+1] are the pairs of target t. entry: place of the pair in the list of closed-form
    integrals, -1 if it has none. With count_only only ptr is filled.
    """
    k = 0
    medium2 = medium * medium
    for t in range(len(size)):
        ptr[t] = k
        x = centre[t, 0]
        y = centre[t, 1]
        z = level_z[level[t]]
        h = size[t]
        for s in range(t + 1):
            g = max(h, size[s])
            d2 = (x - centre[s, 0]) ** 2 + (y - centre[s, 1]) ** 2 + (z - level_z[level[s]]) ** 2
            if d2 < medium2 * g * g:
                if not count_only:
                    q = d2 / (g * g)
                    source[k] = s
                    entry[k] = -1
                    kind[k] = FINE if q < fine * fine else 0
                    if q < near * near:
                        # right at the threshold rounding decides: ask the list of integrals itself
                        i = near_ptr[t] + np.searchsorted(near_idx[near_ptr[t]:near_ptr[t + 1]], s)
                        if i < near_ptr[t + 1] and near_idx[i] == s:
                            kind[k] += CLOSED
                            entry[k] = i
                k += 1
    ptr[len(size)] = k
    return k


@nb.njit(cache=True, nogil=True)
def _reorder_pairs(ptr, source, place, other_ptr, other_source):
    """The pairs s != t in another cell order: near neighbours b < a of cell a at other_ptr[a] .. [a+1]."""
    other_ptr[:] = 0
    n = len(place)
    for t in range(n):
        for e in range(ptr[t], ptr[t + 1]):
            if source[e] != t:
                other_ptr[max(place[t], place[source[e]]) + 1] += 1
    for a in range(n):
        other_ptr[a + 1] += other_ptr[a]
    free = other_ptr[:-1].copy()
    for t in range(n):
        for e in range(ptr[t], ptr[t + 1]):
            if source[e] != t:
                a = max(place[t], place[source[e]])
                other_source[free[a]] = min(place[t], place[source[e]])
                free[a] += 1


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _quadrature_points(centre, area, size, mid_x, mid_y, mid_w, mid_j, mid_n, fine_x, fine_y, fine_w, fine_j,
                       fine_n, count_only, point_ptr, point_cell, px, py, pw, pj):
    """Points of both rules of every cell, one after the other; returns the number of points.

    point_ptr[2 t + r] is the first point of rule r (0 medium, 1 fine) of cell t. pw: weight / cell area,
    pj: current density times weight per unit current of the four edges. In narrow cells the points with
    the same position along the cell become one point (sums of weights and current densities). With
    count_only only point_ptr is filled.
    """
    first = 0
    along = np.empty(16)
    order = np.empty(16, np.int64)
    group = np.empty(16, np.int64)
    for t in range(len(area)):
        narrow = area[t] < NARROW * size[t] * size[t]
        ax = 1.0
        ay = 0.0
        if narrow:  # direction of the cell from the second moments of the fine points
            xx = 0.0
            yy = 0.0
            xy = 0.0
            for k in range(fine_n[t]):
                x = np.float64(fine_x[t, k]) - centre[t, 0]
                y = np.float64(fine_y[t, k]) - centre[t, 1]
                w = fine_w[t, k]
                xx += w * x * x
                yy += w * y * y
                xy += w * x * y
            angle = 0.5 * np.arctan2(2 * xy, xx - yy)
            ax = np.cos(angle)
            ay = np.sin(angle)
        for rule in range(2):
            if rule:
                x_, y_, w_, j_, n = fine_x, fine_y, fine_w, fine_j, fine_n[t]
            else:
                x_, y_, w_, j_, n = mid_x, mid_y, mid_w, mid_j, mid_n[t]
            point_ptr[2 * t + rule] = first
            n_groups = n
            for k in range(n):
                group[k] = k
            if narrow:
                for k in range(n):
                    along[k] = (x_[t, k] - centre[t, 0]) * ax + (y_[t, k] - centre[t, 1]) * ay
                order[:n] = np.argsort(along[:n])
                gap = 0.05 * (along[order[n - 1]] - along[order[0]])
                n_groups = 0
                for k in range(n):
                    if k and along[order[k]] - along[order[k - 1]] > gap:
                        n_groups += 1
                    group[order[k]] = n_groups
                n_groups += 1
            if not count_only:
                for k in range(n):
                    q = first + group[k]
                    w = w_[t, k]
                    point_cell[q] = t
                    px[q] += w * x_[t, k]
                    py[q] += w * y_[t, k]
                    pw[q] += w
                    for j in range(4):
                        pj[q, j, 0] += j_[t, j, 0, k]
                        pj[q, j, 1] += j_[t, j, 1, k]
                for q in range(first, first + n_groups):
                    px[q] /= pw[q]
                    py[q] /= pw[q]
                    pw[q] /= area[t]
            first += n_groups
    point_ptr[2 * len(area)] = first
    return first


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _spread(point_cell, pw, pj, Ic, Q, J):
    """Currents and charges of the cells at the quadrature points, times weight: J (point, 6 P)."""
    P = Q.shape[1]
    for o in range(len(point_cell)):
        t = point_cell[o]
        for q in range(P):
            x = np.complex64(0)
            y = np.complex64(0)
            v = Q[t, q] * pw[o]
            for j in range(4):
                x += pj[o, j, 0] * Ic[t, j, q]
                y += pj[o, j, 1] * Ic[t, j, q]
            J[o, 2 * q] = x.real
            J[o, 2 * q + 1] = y.real
            J[o, 2 * P + q] = v.real
            J[o, 3 * P + 2 * q] = x.imag
            J[o, 3 * P + 2 * q + 1] = y.imag
            J[o, 5 * P + q] = v.imag


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _batch_fields(a0, a1, m, P, px, py, J, Fd, B, offset, place, S, R, table, step, last):
    """m source points against the points a0 .. a1 of the target cell, in both directions.

    The potential at the target points is added to Fd, the one at the source points is returned in R. B holds
    the source batch (rows see the constants above), S its currents and charges, offset the start of its
    level pair in the flat table.

    All in one function and without array slices: a slice costs as much as 200 arithmetic operations here.
    The table index is unsigned with fixed offsets, so that no sign check stands in the way of vectorisation.
    """
    u1 = np.uint64(1)
    u4 = np.uint64(4)
    u8 = np.uint64(8)
    u12 = np.uint64(12)
    for q in range(6 * P):
        for k in range(m):
            R[q, k] = 0
    for a in range(a0, a1):
        x0 = px[a]
        y0 = py[a]
        for k in range(m):
            r2 = (x0 - B[_X, k]) * (x0 - B[_X, k]) + (y0 - B[_Y, k]) * (y0 - B[_Y, k])
            B[_INV_R, k] = B[_SINGULAR, k] / np.sqrt(r2 + B[_DZ2, k])
            x = min(np.sqrt(np.sqrt(r2)) * step, last)
            i = np.int32(x)
            B[_FRACTION, k] = x - np.float32(i)
            place[k] = offset[k] + 16 * i
        for k in range(m):
            u = np.uint64(place[k])
            f = B[_FRACTION, k]
            w = B[_INV_R, k]
            B[_KERNEL, k] = (((table[u + u12] * f + table[u + u8]) * f + table[u + u4]) * f + table[u]
                             + B[_FACTOR, k] * w)
            u += u1
            B[_KERNEL + 1, k] = (((table[u + u12] * f + table[u + u8]) * f + table[u + u4]) * f + table[u]
                                 + B[_FACTOR + 1, k] * w)
            u += u1
            B[_KERNEL + 2, k] = (((table[u + u12] * f + table[u + u8]) * f + table[u + u4]) * f + table[u]
                                 + B[_FACTOR + 2, k] * w)
            u += u1
            B[_KERNEL + 3, k] = (((table[u + u12] * f + table[u + u8]) * f + table[u + u4]) * f + table[u]
                                 + B[_FACTOR + 3, k] * w)
        for q in range(3 * P):
            z = _KERNEL if q < 2 * P else _KERNEL + 2  # A for the currents, V for the charge
            o = 3 * P + q
            jr = J[a, q]
            ji = J[a, o]
            x = np.float32(0)
            y = np.float32(0)
            for k in range(m):
                gr = B[z, k]
                gi = B[z + 1, k]
                x += gr * S[q, k] - gi * S[o, k]
                y += gr * S[o, k] + gi * S[q, k]
                R[q, k] += gr * jr - gi * ji
                R[o, k] += gr * ji + gi * jr
            Fd[a, q] += x
            Fd[a, o] += y


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _near_fields(t0, t1, pair_ptr, pair_source, pair_kind, pair_entry, level_z, level, level_pair, area,
                 near_A, near_V, gram, image_entry, image_A, image_V, point_ptr, px, py, table, step, cA, cV,
                 sheet, Ic, Ic_real, Q, J, Fe, yQ, Fd):
    """Near pairs s <= t of the target cells t0 .. t1, both directions.

    Closed-form 1/R part and sheet impedance go to Fe (cell, edge, P) and yQ (cell, P), the quadrature goes
    to Fd (point, 6 P). Ic_real is Ic seen as real numbers. Images of a close source are integrated in closed
    form like the source itself, the quadrature then takes the table of the rest.
    """
    P = Q.shape[1]
    P2 = 2 * P
    n_levels = level_pair.shape[0]
    n_pairs = table.shape[0] // 2
    size = BATCH + 16  # a batch is closed after the source cell that fills it, at most 16 points more
    last = np.float32(table.shape[1] - 1)
    step = np.float32(step)
    flat_table = table.ravel()
    pair_stride = np.int32(table.shape[1] * 16)
    B = np.zeros((14, size), np.float32)
    offset = np.empty(size, np.int32)
    place = np.empty(size, np.int32)
    S = np.empty((6 * P, size), np.float32)
    R = np.empty((6 * P, size), np.float32)
    source_point = np.empty(size, np.int64)
    source_weight = np.empty(size, np.float32)
    sum_A = np.zeros(((1 + IMAGES) * n_levels, 4, P2))  # per level of the sources, then the same for their images
    sum_V = np.zeros(((1 + IMAGES) * n_levels, P2))
    source_A = near_A.ravel()
    source_V = near_V.ravel()
    all_images_A = image_A.ravel()
    all_images_V = image_V.ravel()
    back = np.zeros((4, P2))
    factor = np.empty((n_pairs, 4), np.float32)
    for p in range(n_pairs):
        factor[p, 0] = cA[p].real / FOUR_PI
        factor[p, 1] = cA[p].imag / FOUR_PI
        factor[p, 2] = cV[p].real / FOUR_PI
        factor[p, 3] = cV[p].imag / FOUR_PI
    for t in range(t0, t1):
        lt = level[t]
        e0 = pair_ptr[t]
        e1 = pair_ptr[t + 1]

        # closed-form part: real integrals times currents, the complex factor of the level pair comes last
        for ls in range((1 + IMAGES) * n_levels):
            for i in range(4):
                for q in range(P2):
                    sum_A[ls, i, q] = 0
            for q in range(P2):
                sum_V[ls, q] = 0
        for e in range(e0, e1):
            if pair_kind[e] >= CLOSED:
                s = pair_source[e]
                k = pair_entry[e]
                ls = level[s]
                p = level_pair[lt, ls]
                w = 0.5 if s == t else 1.0
                image = image_entry[k]
                static_A = source_A
                static_V = source_V
                for u in range(1 if image < 0 else 1 + IMAGES):  # the source, then its images
                    if u == 1:
                        static_A = all_images_A
                        static_V = all_images_V
                        k = IMAGES * image
                        p += n_pairs
                    if u:
                        ls += n_levels
                        p += n_pairs
                    fA = w * np.complex128(cA[p])
                    f = static_V[k] / (np.float64(area[t]) * area[s])
                    fV = w * f * np.complex128(cV[p])
                    for q in range(P):
                        sum_V[ls, 2 * q] += w * f * Q[s, q].real
                        sum_V[ls, 2 * q + 1] += w * f * Q[s, q].imag
                        yQ[s, q] += fV * Q[t, q]
                    for j in range(4):
                        for q in range(P2):
                            back[j, q] = 0
                    for i in range(4):
                        for j in range(4):
                            a = np.float64(static_A[16 * k + 4 * i + j])
                            c = w * a
                            for q in range(P2):
                                sum_A[ls, i, q] += c * Ic_real[s, j, q]
                                back[j, q] += a * Ic_real[t, i, q]
                    for j in range(4):
                        for q in range(P):
                            Fe[s, j, q] += fA * complex(back[j, 2 * q], back[j, 2 * q + 1])
                    k += 1
        for ls in range((1 + IMAGES) * n_levels):
            p = level_pair[lt, ls % n_levels]
            if ls >= n_levels:
                p += (1 + ls // n_levels) * n_pairs
            for q in range(P):
                yQ[t, q] += np.complex128(cV[p]) * complex(sum_V[ls, 2 * q], sum_V[ls, 2 * q + 1])
            for i in range(4):
                for q in range(P):
                    v = complex(sum_A[ls, i, 2 * q], sum_A[ls, i, 2 * q + 1])
                    Fe[t, i, q] += np.complex128(cA[p]) * v

        # sheet impedance
        for i in range(4):
            for j in range(4):
                z = np.complex128(sheet[lt]) * gram[t, i, j]
                for q in range(P):
                    Fe[t, i, q] += z * Ic[t, j, q]

        # quadrature, first the pairs with the medium rule, then those with the fine rule
        for rule in range(2):
            a0 = point_ptr[2 * t + rule]
            a1 = point_ptr[2 * t + rule + 1]
            m = 0
            for e in range(e0, e1 + 1):  # the extra pass at the end empties the last batch
                if e < e1:
                    kind = pair_kind[e]
                    if (kind & FINE) != rule:
                        continue
                    s = pair_source[e]
                    p = level_pair[lt, level[s]]
                    dz2 = (level_z[lt] - level_z[level[s]]) ** 2 + np.float32(1e-9)
                    w = np.float32(0.5) if s == t else np.float32(1)
                    singular = np.float32(kind < CLOSED)
                    first = p * pair_stride
                    if kind >= CLOSED and image_entry[pair_entry[e]] >= 0:
                        first += n_pairs * pair_stride
                    for o in range(point_ptr[2 * s + rule], point_ptr[2 * s + rule + 1]):
                        B[_X, m] = px[o]
                        B[_Y, m] = py[o]
                        B[_DZ2, m] = dz2
                        B[_SINGULAR, m] = singular
                        B[_FACTOR, m] = factor[p, 0]
                        B[_FACTOR + 1, m] = factor[p, 1]
                        B[_FACTOR + 2, m] = factor[p, 2]
                        B[_FACTOR + 3, m] = factor[p, 3]
                        offset[m] = first
                        source_point[m] = o
                        source_weight[m] = w
                        for q in range(6 * P):
                            S[q, m] = w * J[o, q]
                        m += 1
                    if m < BATCH:
                        continue
                if m == 0:
                    continue
                _batch_fields(a0, a1, m, P, px, py, J, Fd, B, offset, place, S, R, flat_table, step, last)
                for k in range(m):
                    o = source_point[k]
                    w = source_weight[k]
                    for q in range(6 * P):
                        Fd[o, q] += w * R[q, k]
                m = 0


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _distribute(point_cell, pw, pj, cell_edges, Fe, Fd, yI, yQ):
    """Test the potentials at the quadrature points with the edge currents and the unit cell charges."""
    P = Fd.shape[1] // 6
    for t in range(len(cell_edges)):
        for j in range(4):
            for q in range(P):
                yI[cell_edges[t, j], q] += Fe[t, j, q]
    for o in range(len(point_cell)):
        t = point_cell[o]
        for q in range(P):
            x = complex(Fd[o, 2 * q], Fd[o, 3 * P + 2 * q])
            y = complex(Fd[o, 2 * q + 1], Fd[o, 3 * P + 2 * q + 1])
            yQ[t, q] += complex(Fd[o, 2 * P + q], Fd[o, 5 * P + q]) * pw[o]
            for j in range(4):
                yI[cell_edges[t, j], q] += x * pj[o, j, 0] + y * pj[o, j, 1]


class NearRules:
    """Near pairs and quadrature points of a mesh, and the products of their couplings with given vectors.

    pair_ptr, pair_source, pair_kind, pair_entry : pairs s <= t, see `_pair_list`
    point_ptr, point_cell, point_x, point_y, point_weight, point_current : see `_quadrature_points`
    """

    def __init__(self, cells):
        self.arrays = a = cells.arrays
        n_cells = len(a.area)

        mid_n = (a.mid_w != 0).sum(1).astype(np.int32)
        rules = (a.centre, a.area, a.size, a.mid_x, a.mid_y, a.mid_w, a.mid_j, mid_n,
                 a.fine_x, a.fine_y, a.fine_w, a.fine_j, a.fine_n)
        self.point_ptr = np.zeros(2 * n_cells + 1, np.int64)
        none = np.zeros(1)
        n = _quadrature_points(*rules, True, self.point_ptr, np.zeros(1, np.int32), none, none, none,
                               np.zeros((1, 4, 2)))
        self.point_cell = np.zeros(n, np.int32)
        x, y, weight, current = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, 4, 2))
        _quadrature_points(*rules, False, self.point_ptr, self.point_cell, x, y, weight, current)
        self.point_x = x.astype(np.float32)
        self.point_y = y.astype(np.float32)
        self.point_weight = weight.astype(np.float32)
        self.point_current = current.astype(np.float32)

        near, medium, fine = (float(x) for x in cells.thresholds)
        search = (a.centre, a.level_z, a.level, a.size, a.near_ptr, a.near_idx, near, medium, fine)
        self.pair_ptr = np.zeros(n_cells + 1, np.int64)
        n = _pair_list(*search, True, self.pair_ptr, np.zeros(1, np.int32), np.zeros(1, np.int8),
                       np.zeros(1, np.int64))
        self.pair_source = np.empty(n, np.int32)
        self.pair_kind = np.empty(n, np.int8)
        self.pair_entry = np.empty(n, np.int64)
        _pair_list(*search, False, self.pair_ptr, self.pair_source, self.pair_kind, self.pair_entry)

    def other_order(self, place):
        """The pairs s != t for another cell order (cell t stands at place[t]), as (ptr, neighbours).

        The far sum leaves out exactly the pairs of this list. Testing the distances a second time there would
        go wrong for cells right at the threshold, where single precision rounds differently in each order.
        """
        ptr = np.zeros(len(place) + 1, np.int64)
        neighbours = np.empty(len(self.pair_source), np.int32)
        _reorder_pairs(self.pair_ptr, self.pair_source, place, ptr, neighbours)
        return ptr, neighbours[:ptr[-1]]

    def point_currents(self, Ic, Q):
        """Currents Ic (cell, 4 edges, P) and charges Q (cell, P) at the quadrature points: (point, 6 P)."""
        J = np.empty((len(self.point_cell), 6 * Q.shape[1]), np.float32)
        _spread(self.point_cell, self.point_weight, self.point_current, Ic, Q, J)
        return J

    def fields(self, P):
        """Zero arrays Fe (cell, 4 edges, P), yQ (cell, P), Fd (point, 6 P) for the sums of one thread."""
        n_cells = len(self.arrays.area)
        Fe = np.zeros((n_cells, 4, P), complex)
        yQ = np.zeros((n_cells, P), complex)
        Fd = np.zeros((len(self.point_cell), 6 * P))
        return Fe, yQ, Fd

    def pairs(self, t0, t1, level_pair, table, step, cA, cV, sheet, Ic, Q, J, Fe, yQ, Fd):
        """Add the potentials of the near pairs of the target cells t0 .. t1 to Fe, yQ and Fd.

        table (2 level pairs, n, 16): cubic coefficients per step of sqrt(rho), step: steps per sqrt(um), cA, cV:
        factors of 1/(4 pi R) as in a FrequencyForm, sheet: impedance per level. Ic and Q: C-contiguous complex64,
        J from `point_currents`.
        """
        a = self.arrays
        _near_fields(t0, t1, self.pair_ptr, self.pair_source, self.pair_kind, self.pair_entry, a.level_z,
                     a.level, level_pair, a.area, a.near_A, a.near_V, a.gram, a.image_entry, a.image_A,
                     a.image_V, self.point_ptr, self.point_x, self.point_y, table, step, cA, cV, sheet, Ic,
                     Ic.view(np.float32), Q, J, Fe, yQ, Fd)

    def distribute(self, cell_edges, Fe, Fd, yI, yQ):
        """Add the summed fields to yI (branch, P) and yQ (cell, P).

        cell_edges (cell, 4): row of yI per cell edge; missing edges point to a spare row.
        """
        _distribute(self.point_cell, self.point_weight, self.point_current, cell_edges, Fe, Fd, yI, yQ)
