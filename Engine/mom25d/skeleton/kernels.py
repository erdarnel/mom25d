"""Compiled inner loops of the tree solver: the matrix of one box, and the near integrals it needs.

What is computed
----------------
The unknowns of a box are branch currents (cell edges, vias, sources), potentials and charges of cells.
The matrix couples currents through the vector potential, charges through the scalar potential, and
currents and charges to potentials through the incidence and the continuity equation. Between two metal
levels each Green's function is a smooth part, tabulated over x = sqrt(rho), plus c / (4 pi R). Cell
pairs fall into three groups by their distance in cell sizes (thresholds near, medium, fine):

* far: Green's function between the cell centres times the current moments of the edges;
* medium: 4 x 4 quadrature points;
* fine: up to 16 x 16 points.

For pairs nearer than `near` the integral of 1/R is known in closed form (`near_A`, `near_V`) and only
the smooth part goes through the quadrature. The smooth part contains the mirror images of the source in the
interfaces of the stack. If a metal is close to an interface, they are as sharp as the source itself. The smooth
part is then split into a few images and a rest (`GreenTable.split`): the images are integrated in closed form
(`image_A`, `image_V`), and only the rest goes through the quadrature.

All tables and factors are numbered by the pair of metal levels, p = 0 .. P - 1. The table of the rest has the
number P + p, the factor of image k stands at cA, cV[(2 + k) P + p].

Lists instead of decisions
--------------------------
Everything about the near pairs that does not depend on the frequency is computed once per mesh by
`near_pairs`. The smooth part is interpolated in x: the vector potential by a cubic through four grid
points chosen for each pair, the scalar potential by a locally cubic rule on the same grid
(step `NODE_STEP`). What remains per pair is a few weights, so a new frequency costs a few products per
matrix entry. All places in the matrix and all weights of a box are collected in two flat arrays, I
(int32) and W (float32), whose sections are named below; section k of I is I[o[k]:o[k + 1]], and
likewise for W with w. `fill_box` runs through these lists without looking at the geometry again.

Storage: the box matrix is a flat array by columns, only the lower triangle is valid, and a "place" is
row + n * column with row >= column.

How the loops are written
-------------------------
These loops take most of the run time, and several details are there for the compiler: float32 constants
(a float64 literal would widen the whole loop), int32 table indices, unsigned offsets (numba checks
signed ones for negative values), helper rows a fixed distance `_ROW` apart in one array (the compiler
then sees that they do not overlap), and one short loop per quantity instead of one long one. Slices of
arrays are taken outside of the loops, since each costs as much as a hundred operations.
"""

import numba as nb
import numpy as np

from .linalg import BLOCK, condense, merge, real_like  # also sets the vectoriser limit, see there

LENGTH = 1e-6  # unit of length in m
CHARGE_SCALE = 10.0  # factor in the scaling of the charges
FOUR_PI = 4 * np.pi
NODE_STEP = 0.2  # step of the grid in sqrt(um)
IMAGES = 4  # images per pair of levels, at most 4: they take the places of the grid points in `fill_box`
# Factor on the squared distance thresholds. Equal cells in a row lie exactly on a threshold, where
# rounding would decide; with the margin they always get the better rule.
MARGIN = 1.0002

# Sections of the index list I. "Row" and "column" are the two sets of unknowns that are coupled: the
# remaining unknowns of child 1 and child 2, or in a leaf all its unknowns with themselves.
(
    CHILD_1,  # row of the box for each remaining unknown of child 1
    CHILD_2,  # the same for child 2
    ROW_CELLS,  # cells of the row set
    COL_CELLS,  # cells of the column set, ordered by level
    LEVEL_RUNS,  # (level, first, end) of the runs of equal level in COL_CELLS
    ROW_EDGES,  # row of the box for each cell-edge current of the row set
    ROW_EDGE_CELLS,  # its two cells, as numbers in ROW_CELLS
    COL_EDGES,
    COL_EDGE_CELLS,
    ROW_CHARGES,  # row of the box for each charge of the row set
    ROW_CHARGE_CELLS,  # its cell, as number in ROW_CELLS
    COL_CHARGES,
    COL_CHARGE_CELLS,
    NEAR_ZERO,  # cell pairs (row cell * columns + column cell) that the centre rule must leave out
    NEAR_PAIR,  # level pair of each near cell pair
    NEAR_NODES,  # its four grid points
    NEAR_PTR,  # its entries in NEAR_ENTRY: from .. to
    NEAR_ENTRY,  # places of the current-current entries
    CHARGE_ENTRY,  # place of the charge-charge entry of each near cell pair, or -1
    CHARGE_NODE,  # first grid point of the charge weights
    CHARGE_PTR,  # their range in CHARGE_WEIGHT
    SHEET_ENTRY,  # places that get a share of the sheet impedance
    SHEET_LEVEL,  # their level
    INCIDENCE,  # places branch - potential
    CONTINUITY,  # places charge - potential
    EXTRA_ENTRY,  # places of the inductances between extra branches
    EXTRA_DIAGONAL,  # places of their diagonal entries
    EXTRA_NUMBER,  # numbers of the extra branches there
    MERGES,  # pairs of potentials (stays, becomes a difference)
    CONDENSE,  # (first, number, number of kept ones) of each group for `condense`
    CONDENSE_ROWS,  # rows of the kept ones
) = range(31)
# Sections of the weight list W
(
    ROW_MOMENT,  # current moment (x, y) of each row edge in its two cells
    COL_MOMENT,
    NEAR_WEIGHT,  # five per entry of NEAR_ENTRY: four grid points, 1/R part
    CHARGE_STATIC,  # 1/R part of the charge-charge entry
    CHARGE_WEIGHT,  # weights at consecutive grid points
    SHEET_WEIGHT,
    INCIDENCE_WEIGHT,
    CONTINUITY_WEIGHT,
    EXTRA_WEIGHT,
    CONDENSE_WEIGHT,  # the combinations X of `condense`
) = range(10)


@nb.njit(inline="always")
def _section(x, start, k):
    """Section k of a flat list whose sections begin at start[k]."""
    return x[start[k]:start[k + 1]]


# ---------------------------------------------------------------- table of one frequency
@nb.njit(inline="always")
def _table_value(c, d, fA, fV):
    """Cubic of one table step at d in [0, 1]: real and imaginary part of A and V, scaled by fA, fV."""
    a = (((c[6] * d + c[4]) * d + c[2]) * d + c[0]) * fA
    v = (((c[7] * d + c[5]) * d + c[3]) * d + c[1]) * fV
    return a.real, a.imag, v.real, v.imag


@nb.njit(cache=True, nogil=True)
def table_form(smooth, rows, fA, fV, table, nodes, node_step):
    """Brings the smooth parts of the Green's functions into the two forms that the kernels read.

    smooth: (m, n, 8) complex cubics of a GreenTable; rows (r, 2): take row rows[i, 0] of `smooth` to row
    rows[i, 1] of the results; fA, fV: scale factors.
    table (pairs, 2 n, 8), float32: values of A and V (real, imaginary) at every half step and their
    increments to the next one, for linear interpolation between cell centres.
    nodes (pairs, g, 4), float32: values at the grid points x = g node_step of the near pairs."""
    n = smooth.shape[1]
    following = np.empty(4)
    for i in range(len(rows)):
        cubics = smooth[rows[i, 0]]
        p = rows[i, 1]
        following[0], following[1], following[2], following[3] = _table_value(cubics[n - 1], 1.0, fA, fV)
        for g in range(2 * n - 1, -1, -1):
            o = table[p, g]
            o[0], o[1], o[2], o[3] = _table_value(cubics[g // 2], 0.5 * (g % 2), fA, fV)
            for q in range(4):
                o[4 + q] = following[q] - o[q]
                following[q] = o[q]
        for g in range(nodes.shape[1]):
            x = g * node_step
            k = min(int(x), n - 1)
            o = nodes[p, g]
            o[0], o[1], o[2], o[3] = _table_value(cubics[k], x - k, fA, fV)


# ---------------------------------------------------------------- far pairs: cell centre to cell centre
@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def centre_couplings(R, C, level_runs, centre, level, level_pair, table, step, cA, cV, pair_dz2, GA, GV):
    """GA, GV (len(R), len(C)): Green's functions between the centres of the cells R and C in 1/um.

    C is ordered by level, level_runs holds (level, first, end) of each run, so that the innermost loop
    stays within one table. step: half steps of the table per sqrt(um)."""
    n2 = len(C)
    X = np.empty(n2, np.float32)
    Y = np.empty(n2, np.float32)
    inv_r = np.empty(n2, np.float32)
    fraction = np.empty(n2, np.float32)
    index = np.empty(n2, np.int32)
    last = np.float32(table.shape[1] - 1)
    one = np.float32(1)
    h = np.float32(step)
    for c in range(n2):
        X[c] = centre[C[c], 0]
        Y[c] = centre[C[c], 1]
    for a in range(len(R)):
        x0 = centre[R[a], 0]
        y0 = centre[R[a], 1]
        row_level = level[R[a]]
        for g in range(len(level_runs) // 3):
            p = level_pair[row_level, level_runs[3 * g]]
            c0 = level_runs[3 * g + 1]
            c1 = level_runs[3 * g + 2]
            T = table[p]
            d2 = np.float32(pair_dz2[p] + 1e-9)
            ar = np.float32(cA[p].real / FOUR_PI)
            ai = np.float32(cA[p].imag / FOUR_PI)
            vr = np.float32(cV[p].real / FOUR_PI)
            vi = np.float32(cV[p].imag / FOUR_PI)
            for c in range(c0, c1):
                r2 = (x0 - X[c]) * (x0 - X[c]) + (y0 - Y[c]) * (y0 - Y[c])
                inv_r[c] = one / np.sqrt(r2 + d2)
                x = min(np.sqrt(np.sqrt(r2)) * h, last)
                k = np.int32(x)
                index[c] = k
                fraction[c] = x - np.float32(k)
            for c in range(c0, c1):
                t = T[index[c]]
                d = fraction[c]
                r = inv_r[c]
                GA[a, c] = complex(t[0] + d * t[4] + ar * r, t[1] + d * t[5] + ai * r)
                GV[a, c] = complex(t[2] + d * t[6] + vr * r, t[3] + d * t[7] + vi * r)


# ---------------------------------------------------------------- the matrix of one box
@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def fill_box(S1, n, n_cols, K1, K2, I, o, W, w, centre, level, level_pair, table, nodes, step, cA, cV,
             pair_dz2, sheet, extra, coupling, same, pair_work, work):
    """Matrix of a box in S1 (flat, by columns, lower triangle), ready for the elimination.

    n: unknowns; n_cols: columns to fill (n, or fewer for the witnesses of the skeleton, where the
    other rows only observe). K1, K2: what is left of the two children (flat, empty in a leaf).
    I, o, W, w: lists of the box with their section starts. centre .. coupling: the fields of a
    FrequencyForm. same: row and column set are the same (leaf). pair_work (complex64), work (number
    type of S1): work space of the sizes that the plan determined."""
    F = S1[:n * n_cols]
    S = F.reshape(n_cols, n).T
    # clear the lower triangle and the part above the diagonal that the blocks of `eliminate` reach
    for j in range(n_cols):
        for i in range(max(0, j - BLOCK), n):
            S[i, j] = 0

    # 1  what is left of the two children
    for K, rows in ((K1, _section(I, o, CHILD_1)), (K2, _section(I, o, CHILD_2))):
        m = len(rows)
        for j in range(m):
            q = rows[j]
            for i in range(j, m):
                a = rows[i]
                if a >= q:
                    F[q * n + a] = K[j * m + i]
                else:
                    F[a * n + q] = K[j * m + i]

    # 2  Green's functions between all cell centres, without the near pairs
    R = _section(I, o, ROW_CELLS)
    C = _section(I, o, COL_CELLS)
    nr = len(R)
    nc = len(C)
    flat_a = pair_work[:nr * nc]
    flat_v = pair_work[nr * nc:2 * nr * nc]
    GA = flat_a.reshape(nr, nc)
    GV = flat_v.reshape(nr, nc)
    centre_couplings(R, C, _section(I, o, LEVEL_RUNS), centre, level, level_pair, table, step, cA, cV,
                     pair_dz2, GA, GV)
    near_zero = _section(I, o, NEAR_ZERO)
    for a in range(len(near_zero)):
        flat_a[near_zero[a]] = 0
        flat_v[near_zero[a]] = 0

    # 3  current - current: every edge has a moment in each of its two cells
    rows = _section(I, o, ROW_EDGES)
    row_cells = _section(I, o, ROW_EDGE_CELLS)
    cols = _section(I, o, COL_EDGES)
    col_cells = _section(I, o, COL_EDGE_CELLS)
    row_moment = _section(W, w, ROW_MOMENT)
    col_moment = _section(W, w, COL_MOMENT)
    g = pair_work[2 * nr * nc:2 * nr * nc + 2 * nc]  # field (x, y) of the row edge at the column cells
    for m in range(len(rows)):
        p = rows[m]
        A = GA[row_cells[2 * m]]
        B = GA[row_cells[2 * m + 1]]
        u0 = row_moment[4 * m]
        u1 = row_moment[4 * m + 1]
        u2 = row_moment[4 * m + 2]
        u3 = row_moment[4 * m + 3]
        for c in range(nc):
            g[2 * c] = A[c] * u0 + B[c] * u2
            g[2 * c + 1] = A[c] * u1 + B[c] * u3
        for k in range(m if same else 0, len(cols)):
            q = cols[k]
            c1 = 2 * col_cells[2 * k]
            c2 = 2 * col_cells[2 * k + 1]
            v = (g[c1] * col_moment[4 * k] + g[c1 + 1] * col_moment[4 * k + 1]
                 + g[c2] * col_moment[4 * k + 2] + g[c2 + 1] * col_moment[4 * k + 3])
            if p > q:
                F[q * n + p] = v
            else:
                F[p * n + q] = v

    # 4  charge - charge
    rows = _section(I, o, ROW_CHARGES)
    row_cells = _section(I, o, ROW_CHARGE_CELLS)
    cols = _section(I, o, COL_CHARGES)
    col_cells = _section(I, o, COL_CHARGE_CELLS)
    for m in range(len(rows)):
        p = rows[m]
        A = GV[row_cells[m]]
        for k in range(m if same else 0, len(cols)):
            q = cols[k]
            if p > q:
                F[q * n + p] = A[col_cells[k]]
            else:
                F[p * n + q] = A[col_cells[k]]

    # 5  near cell pairs: weights of the plan times the Green's functions at the grid points
    near_pair = _section(I, o, NEAR_PAIR)
    near_nodes = _section(I, o, NEAR_NODES)
    near_ptr = _section(I, o, NEAR_PTR)
    near_entry = _section(I, o, NEAR_ENTRY)
    near_weight = _section(W, w, NEAR_WEIGHT)
    charge_entry = _section(I, o, CHARGE_ENTRY)
    charge_node = _section(I, o, CHARGE_NODE)
    charge_ptr = _section(I, o, CHARGE_PTR)
    charge_static = _section(W, w, CHARGE_STATIC)
    charge_weight = _section(W, w, CHARGE_WEIGHT)
    for a in range(len(near_pair)):
        p = near_pair[a]
        G = nodes[p]
        k0 = near_nodes[4 * a]
        k1 = near_nodes[4 * a + 1]
        k2 = near_nodes[4 * a + 2]
        k3 = near_nodes[4 * a + 3]
        r0 = G[k0, 0]
        r1 = G[k1, 0]
        r2 = G[k2, 0]
        r3 = G[k3, 0]
        r4 = cA[p].real
        i0 = G[k0, 1]
        i1 = G[k1, 1]
        i2 = G[k2, 1]
        i3 = G[k3, 1]
        i4 = cA[p].imag
        for b in range(near_ptr[a], near_ptr[a + 1]):
            j = 5 * b
            w0 = near_weight[j]
            w1 = near_weight[j + 1]
            w2 = near_weight[j + 2]
            w3 = near_weight[j + 3]
            w4 = near_weight[j + 4]
            F[near_entry[b]] += complex(r0 * w0 + r1 * w1 + r2 * w2 + r3 * w3 + r4 * w4,
                                        i0 * w0 + i1 * w1 + i2 * w2 + i3 * w3 + i4 * w4)
        if charge_entry[a] >= 0:
            x = cV[p].real * charge_static[a]
            y = cV[p].imag * charge_static[a]
            j = charge_node[a] - charge_ptr[a]
            for b in range(charge_ptr[a], charge_ptr[a + 1]):
                x += G[j + b, 2] * charge_weight[b]
                y += G[j + b, 3] * charge_weight[b]
            F[charge_entry[a]] += complex(x, y)

    # 6  sheet impedance, incidence, continuity, extra branches
    places = _section(I, o, SHEET_ENTRY)
    levels = _section(I, o, SHEET_LEVEL)
    weights = _section(W, w, SHEET_WEIGHT)
    for a in range(len(places)):
        F[places[a]] += sheet[levels[a]] * weights[a]
    places = _section(I, o, INCIDENCE)
    weights = _section(W, w, INCIDENCE_WEIGHT)
    for a in range(len(places)):
        F[places[a]] += weights[a]
    places = _section(I, o, CONTINUITY)
    weights = _section(W, w, CONTINUITY_WEIGHT)
    for a in range(len(places)):
        F[places[a]] -= coupling * weights[a]
    places = _section(I, o, EXTRA_ENTRY)
    weights = _section(W, w, EXTRA_WEIGHT)
    for a in range(len(places)):
        F[places[a]] += weights[a]
    places = _section(I, o, EXTRA_DIAGONAL)
    numbers = _section(I, o, EXTRA_NUMBER)
    for a in range(len(places)):
        F[places[a]] += extra[numbers[a]]

    # 7  change of unknowns: common potentials of joined pieces, then the skeletons
    pairs = _section(I, o, MERGES)
    for a in range(len(pairs) // 2):
        merge(S, n, pairs[2 * a], pairs[2 * a + 1])
    groups = _section(I, o, CONDENSE)
    kept = _section(I, o, CONDENSE_ROWS)
    x0 = w[CONDENSE_WEIGHT]
    a0 = 0
    for a in range(len(groups) // 3):
        first = groups[3 * a]
        count = groups[3 * a + 1]
        n_kept = groups[3 * a + 2]
        X = real_like(W[x0:x0 + n_kept * count], S1).reshape(count, n_kept).T
        condense(S, n, first, count, kept[a0:a0 + n_kept], n_kept, X, work)
        a0 += n_kept
        x0 += n_kept * count


# ---------------------------------------------------------------- near pairs: weights of the grid points
@nb.njit(cache=True, nogil=True, error_model="numpy")
def _choose_nodes(low, high, node, inv):
    """Four different grid points for each pair, spread over low .. high as evenly as the zeros of a
    Chebyshev polynomial where the range allows it. inv: reciprocal denominators of the Lagrange
    polynomials through them."""
    for k in range(len(low)):
        middle = 0.5 * (low[k] + high[k]) + 0.5
        half = 0.5 * (high[k] - low[k])
        a = int(middle - 0.924 * half)
        b = max(int(middle - 0.383 * half), a + 1)
        c = max(int(middle + 0.383 * half), b + 1)
        d = max(int(middle + 0.924 * half), c + 1)
        node[0, k] = a
        node[1, k] = b
        node[2, k] = c
        node[3, k] = d
        inv[0, k] = 1 / ((a - b) * (a - c) * (a - d))
        inv[1, k] = 1 / ((b - a) * (b - c) * (b - d))
        inv[2, k] = 1 / ((c - a) * (c - b) * (c - d))
        inv[3, k] = 1 / ((d - a) * (d - b) * (d - c))


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _medium_row(x1, y1, w1, j1, edges, m1, S, mid_x, mid_y, mid_w, mid_j, d2, static, inv_step, node, M, P,
                charge, B, with_charge):
    """Medium rule: one row cell (4 points x1, y1, w1, j1) against all column cells S at once.

    edges[:m1]: edges of the row cell that are needed; d2: squared height differences; static: 1/(4 pi)
    where the 1/R part is integrated here, 0 where it is known in closed form.
    node (4, k): grid points; M (m1, 4, 5, k): weights of row edge, column edge, (four grid points, 1/R);
    P (16, k): x in grid steps for each pair of points; charge (k): 1/R part of the charges; B: work
    space, its rows 0 and 1 return the range of x."""
    m = len(S)
    low = B[0]
    high = B[1]
    X2 = B[2:6]
    Y2 = B[6:10]
    W2 = B[10:14]
    J2 = B[14:46]
    basis = B[46:51]  # the four Lagrange polynomials and static / R at one pair of points
    inv = B[51:55]
    K = B[55:95]  # sum over the column points: (column edge, direction, basis)
    for k in range(m):
        s = S[k]
        for q in range(4):
            X2[q, k] = mid_x[s, q]
            Y2[q, k] = mid_y[s, q]
            W2[q, k] = mid_w[s, q]
    for k in range(m if m1 else 0):
        j = mid_j[S[k]].ravel()
        for q in range(32):
            J2[q, k] = j[q]

    # x of all pairs of points, its range, and the 1/R part of the charges
    for k in range(m):
        low[k] = 1e30
        high[k] = 0
        charge[k] = 0
    for p in range(4):
        x = x1[p]
        y = y1[p]
        w = w1[p]
        for q in range(4):
            o = P[4 * p + q]
            a = X2[q]
            b = Y2[q]
            c = W2[q]
            for k in range(m):
                o[k] = np.sqrt(np.sqrt((x - a[k]) * (x - a[k]) + (y - b[k]) * (y - b[k]))) * inv_step
            for k in range(m):
                low[k] = min(low[k], o[k])
            for k in range(m):
                high[k] = max(high[k], o[k])
            if with_charge:
                for k in range(m):
                    r2 = (x - a[k]) * (x - a[k]) + (y - b[k]) * (y - b[k])
                    charge[k] += w * c[k] * static[k] / np.sqrt(r2 + d2[k])
    _choose_nodes(low[:m], high[:m], node, inv)
    if not m1:
        return

    # weights of the currents
    M[:m1, :, :, :m] = 0
    k0 = node[0]
    k1 = node[1]
    k2 = node[2]
    k3 = node[3]
    L0 = basis[0]
    L1 = basis[1]
    L2 = basis[2]
    L3 = basis[3]
    L4 = basis[4]
    n0 = inv[0]
    n1 = inv[1]
    n2 = inv[2]
    n3 = inv[3]
    for p in range(4):
        x = x1[p]
        y = y1[p]
        K[:, :m] = 0
        for q in range(4):
            o = P[4 * p + q]
            a = X2[q]
            b = Y2[q]
            for k in range(m):
                z = o[k]
                L0[k] = (z - np.float32(k1[k])) * (z - np.float32(k2[k])) * (z - np.float32(k3[k])) * n0[k]
            for k in range(m):
                z = o[k]
                L1[k] = (z - np.float32(k0[k])) * (z - np.float32(k2[k])) * (z - np.float32(k3[k])) * n1[k]
            for k in range(m):
                z = o[k]
                L2[k] = (z - np.float32(k0[k])) * (z - np.float32(k1[k])) * (z - np.float32(k3[k])) * n2[k]
            for k in range(m):
                z = o[k]
                L3[k] = (z - np.float32(k0[k])) * (z - np.float32(k1[k])) * (z - np.float32(k2[k])) * n3[k]
            for k in range(m):
                r2 = (x - a[k]) * (x - a[k]) + (y - b[k]) * (y - b[k])
                L4[k] = static[k] / np.sqrt(r2 + d2[k])
            for j in range(8):  # j = 2 * column edge + direction
                current = J2[4 * j + q]
                for u in range(5):
                    c = K[5 * j + u]
                    e = basis[u]
                    for k in range(m):
                        c[k] += current[k] * e[k]
        for i in range(m1):
            ax = j1[edges[i], 0, p]
            ay = j1[edges[i], 1, p]
            for j in range(4):
                for u in range(5):
                    o = M[i, j, u]
                    a = K[10 * j + u]
                    b = K[10 * j + 5 + u]
                    for k in range(m):
                        o[k] += ax * a[k] + ay * b[k]


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _fine_pair(x1, y1, w1, j1, edges, n1, x2, y2, w2, j2, n2, m1, d2, static, inv_step, node, M, X, F, T,
               with_charge):
    """Fine rule: one pair of cells with n1 x n2 points. n2 is 8 or 16 (cells with fewer points are
    padded with weight 0), so that the loops over the column points fill whole vector registers.

    node (4, 1), M (row edge, column edge, 5) as in `_medium_row`; X, F: x in grid steps and charge weight
    of each pair of points; T (10, 256): work space. Returns the 1/R part of the charges and the range
    of x."""
    m = n1 * n2
    low = np.float32(1e30)
    high = np.float32(0)
    charge = np.float32(0)
    inv_r = T[0]
    for p in range(n1):
        o = X[p * n2:(p + 1) * n2]
        x = x1[p]
        y = y1[p]
        for q in range(n2):
            o[q] = (x - x2[q]) * (x - x2[q]) + (y - y2[q]) * (y - y2[q])
    if static != 0:
        for q in range(m):
            inv_r[q] = static / np.sqrt(X[q] + d2)
    for q in range(m):
        X[q] = np.sqrt(np.sqrt(X[q])) * inv_step
    for q in range(m):
        low = min(low, X[q])
        high = max(high, X[q])
    if with_charge:
        for p in range(n1):
            o = F[p * n2:(p + 1) * n2]
            w = w1[p]
            for q in range(n2):
                o[q] = w * w2[q]
        if static != 0:
            for q in range(m):
                charge += F[q] * inv_r[q]
    if not m1:
        return charge, low, high

    T[1, 0] = low
    T[1, 1] = high
    _choose_nodes(T[1, :1], T[1, 1:2], node, T[2:6, :1])
    inv = T[2:6, 0].copy()
    k0 = np.float32(node[0, 0])
    k1 = np.float32(node[1, 0])
    k2 = np.float32(node[2, 0])
    k3 = np.float32(node[3, 0])
    L0 = T[1]
    L1 = T[2]
    L2 = T[3]
    L3 = T[4]
    for q in range(m):
        x = X[q]
        L0[q] = (x - k1) * (x - k2) * (x - k3) * inv[0]
        L1[q] = (x - k0) * (x - k2) * (x - k3) * inv[1]
        L2[q] = (x - k0) * (x - k1) * (x - k3) * inv[2]
        L3[q] = (x - k0) * (x - k1) * (x - k2) * inv[3]
    # the currents are spread over all pairs of points, so that one long loop does each edge pair
    bx = T[6]
    by = T[7]
    ax = T[8]
    ay = T[9]
    for j in range(4):
        c = j2[j, 0]
        d = j2[j, 1]
        for p in range(n1):
            o = bx[p * n2:(p + 1) * n2]
            r = by[p * n2:(p + 1) * n2]
            for q in range(n2):
                o[q] = c[q]
                r[q] = d[q]
        for i in range(m1):
            e = j1[edges[i], 0]
            f = j1[edges[i], 1]
            for p in range(n1):
                o = ax[p * n2:(p + 1) * n2]
                r = ay[p * n2:(p + 1) * n2]
                g = e[p]
                h = f[p]
                for q in range(n2):
                    o[q] = g
                    r[q] = h
            s0 = np.float32(0)
            s1 = np.float32(0)
            s2 = np.float32(0)
            s3 = np.float32(0)
            s4 = np.float32(0)
            for q in range(m):
                g = ax[q] * bx[q] + ay[q] * by[q]
                s0 += g * L0[q]
                s1 += g * L1[q]
                s2 += g * L2[q]
                s3 += g * L3[q]
            if static != 0:
                for q in range(m):
                    s4 += (ax[q] * bx[q] + ay[q] * by[q]) * inv_r[q]
            o = M[i, j]
            o[0] = s0
            o[1] = s1
            o[2] = s2
            o[3] = s3
            o[4] = s4
    return charge, low, high


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _spread_charge(X, F, m, g0, g1, sums, w, o, f):
    """Charges: distributes the weights F of the m pairs of points at X over the grid points g0 .. g1 by
    locally cubic interpolation and writes f times the sums to w[o:]."""
    for u in range(g0, g1 + 1):
        sums[u] = 0
    sixth = np.float32(1 / 6)
    half = np.float32(0.5)
    one = np.float32(1)
    two = np.float32(2)
    three = np.float32(3)
    for q in range(m):
        v = F[q]
        if v == 0:
            continue
        x = X[q]
        u = max(g0, min(int(x) - 1, g1 - 3))
        a = x - np.float32(u)
        b = a - one
        c = a - two
        d = a - three
        r = b * c * v
        s = a * d * v
        sums[u] -= r * d * sixth
        sums[u + 1] += s * c * half
        sums[u + 2] -= s * b * half
        sums[u + 3] += r * a * sixth
    for u in range(g0, g1 + 1):
        w[o + u - g0] = f * sums[u]


@nb.njit(cache=True, nogil=True)
def _grown(x, n, size):
    """A longer copy of x with the first n numbers kept."""
    y = np.empty(size, x.dtype)
    y[:n] = x[:n]
    return y


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def near_pairs(R, C, row_edge, col_edge, row_place, col_place, row_charge, col_charge, same, n, cells,
               thresholds, level_pair, node_step, n_nodes):
    """Integrals of all cell pairs nearer than the medium threshold, as weights for `fill_box`.

    R, C: cells of the row and the column set. row_edge, col_edge (cells, 4): number of each cell edge in
    the list of the edge currents or -1; row_place, col_place: row of the box for each of these currents;
    row_charge, col_charge: row of the box for the charge of each cell or -1. same: both sets are equal,
    only pairs with column cell >= row cell are taken. n: unknowns of the box. cells: CellArrays;
    thresholds: (near, medium, fine); node_step, n_nodes: grid of the interpolation.

    Returns the sections NEAR_ZERO, NEAR_PAIR, NEAR_NODES, NEAR_PTR, NEAR_ENTRY, NEAR_WEIGHT,
    CHARGE_ENTRY, CHARGE_NODE, CHARGE_PTR, CHARGE_STATIC, CHARGE_WEIGHT, SHEET_ENTRY, SHEET_LEVEL,
    SHEET_WEIGHT, in this order."""
    (centre, level_z, level, size, area, mid_x, mid_y, mid_w, mid_j, fine_x, fine_y, fine_w, fine_j, fine_n,
     near_ptr, near_idx, near_A, near_V, gram, _, image_entry, image_A, image_V) = cells
    _, medium, fine = thresholds
    n_level_pairs = len(level_z) * (len(level_z) + 1) // 2
    n1 = len(R)
    n2 = len(C)
    medium_limit = np.float32(medium * medium * MARGIN)
    fine_limit = fine * fine * MARGIN
    inv_step = np.float32(1 / node_step)
    inv_four_pi = np.float32(1 / FOUR_PI)
    # Place of each neighbour of the row cell in the list of the closed integrals, -1 for all others. The
    # list decides, not the distance: for pairs on the threshold float32 may round differently here.
    closed = np.full(len(near_ptr) - 1, -1, np.int64)
    n_row_edges = np.zeros(n1, np.int64)
    n_col_edges = np.zeros(n2, np.int64)
    for a in range(n1):
        for u in range(4):
            n_row_edges[a] += row_edge[a, u] >= 0
    for a in range(n2):
        for u in range(4):
            n_col_edges[a] += col_edge[a, u] >= 0

    # results, enlarged when needed; m, w, na, nv, ns count what is used
    zero = np.empty(64 * n1 + n2, np.int32)
    pair = np.empty(64 * n1 + n2, np.int32)
    size_0 = len(pair)
    pair_nodes = np.empty(4 * size_0, np.int32)
    ptr = np.zeros(size_0 + 1, np.int32)
    entry = np.empty(4 * size_0, np.int32)
    weight = np.empty(5 * len(entry), np.float32)
    charge_entry = np.empty(size_0, np.int32)
    charge_node = np.empty(size_0, np.int32)
    charge_ptr = np.zeros(size_0 + 1, np.int32)
    charge_static = np.empty(size_0, np.float32)
    charge_weight = np.empty(20 * size_0 + 16 * n_nodes, np.float32)
    sheet_entry = np.empty(64 * n1 + 16, np.int32)
    sheet_level = np.empty(len(sheet_entry), np.int32)
    sheet_weight = np.empty(len(sheet_entry), np.float32)
    m = 0
    w = 0
    na = 0
    nv = 0
    ns = 0

    # work space: column cells, medium rule, fine rule
    XC = np.empty(n2, np.float32)
    YC = np.empty(n2, np.float32)
    ZC = np.empty(n2, np.float32)
    HC = np.empty(n2, np.float32)
    distance = np.empty(n2, np.float32)  # squared, in cell sizes
    N = np.empty(n2, np.int64)
    S = np.empty(n2, np.int64)
    d2 = np.empty(n2, np.float32)
    static = np.empty(n2, np.float32)
    B = np.empty((95, n2), np.float32)
    node = np.empty((4, n2), np.int64)
    M = np.empty((4, 4, 5, n2), np.float32)
    P = np.empty((16, n2), np.float32)
    charge = np.empty(n2, np.float32)
    node_1 = np.empty((4, 1), np.int64)
    M_1 = np.empty((4, 4, 5), np.float32)
    X = np.empty(256, np.float32)
    F = np.empty(256, np.float32)
    T = np.empty((10, 256), np.float32)
    sums = np.zeros(n_nodes + 8, np.float32)
    edges = np.empty(4, np.int64)
    image_weight = np.empty((16, IMAGES), np.float32)
    for c in range(n2):
        t = C[c]
        XC[c] = centre[t, 0]
        YC[c] = centre[t, 1]
        ZC[c] = level_z[level[t]]
        HC[c] = size[t]

    for a in range(n1):
        t = R[a]
        lt = level[t]
        x = centre[t, 0]
        y = centre[t, 1]
        zt = level_z[lt]
        ht = size[t]
        has_charge = row_charge[a] >= 0
        m1 = 0
        for u in range(4):
            if row_edge[a, u] >= 0:
                edges[m1] = u
                m1 += 1
        for e in range(near_ptr[t], near_ptr[t + 1]):
            closed[near_idx[e]] = e

        # all column cells within the medium threshold; the centre rule must leave them out
        for c in range(n2):
            h = max(ht, HC[c])
            distance[c] = ((x - XC[c]) * (x - XC[c]) + (y - YC[c]) * (y - YC[c])
                           + (zt - ZC[c]) * (zt - ZC[c])) / (h * h)
        if m + n2 > len(zero):
            zero = _grown(zero, m, 2 * len(zero) + n2)
        m0 = m
        for c in range(n2):
            zero[m] = a * n2 + c
            m += distance[c] < medium_limit

        # those that carry an unknown: pairs of the medium rule first, then those of the fine rule
        nr = 0
        n_medium = 0
        for is_fine in (False, True):
            for k in range(m0, m):
                c = zero[k] - a * n2
                if same and c < a:
                    continue
                if not (n_row_edges[a] * n_col_edges[c] or (has_charge and col_charge[c] >= 0)):
                    continue
                if (distance[c] < fine_limit) == is_fine:
                    N[nr] = c
                    nr += 1
            if not is_fine:
                n_medium = nr
        for k in range(n_medium):
            c = N[k]
            s = C[c]
            S[k] = s
            d2[k] = (zt - ZC[c]) * (zt - ZC[c]) + np.float32(1e-9)
            static[k] = np.float32(0) if closed[s] >= 0 else inv_four_pi
        if n_medium:
            _medium_row(mid_x[t], mid_y[t], mid_w[t], mid_j[t], edges, m1, S[:n_medium], mid_x, mid_y, mid_w,
                        mid_j, d2, static, inv_step, node, M, P, charge, B, has_charge)

        # twice the room: a pair with images takes two entries
        if w + 2 * nr + 1 > len(pair):
            g = 2 * len(pair) + 2 * nr
            pair = _grown(pair, w, g)
            pair_nodes = _grown(pair_nodes, 4 * w, 4 * g)
            ptr = _grown(ptr, w + 1, g + 1)
            charge_entry = _grown(charge_entry, w, g)
            charge_node = _grown(charge_node, w, g)
            charge_ptr = _grown(charge_ptr, w + 1, g + 1)
            charge_static = _grown(charge_static, w, g)
        if na + 32 * nr > len(entry):
            g = 2 * len(entry) + 32 * nr
            entry = _grown(entry, na, g)
            weight = _grown(weight, 5 * na, 5 * g)
        if ns + 64 > len(sheet_entry):
            g = 2 * len(sheet_entry) + 64
            sheet_entry = _grown(sheet_entry, ns, g)
            sheet_level = _grown(sheet_level, ns, g)
            sheet_weight = _grown(sheet_weight, ns, g)

        for k in range(nr):
            c = N[k]
            s = C[c]
            ls = level[s]
            e = closed[s]
            is_closed = e >= 0
            both_charges = has_charge and col_charge[c] >= 0
            if k < n_medium:
                low = B[0, k]
                high = B[1, k]
                static_v = charge[k]
                n_points = 16
                if both_charges:
                    for p in range(4):
                        for q in range(4):
                            X[4 * p + q] = P[4 * p + q, k]
                            F[4 * p + q] = mid_w[t, p] * mid_w[s, q]
            else:
                u = 8 if fine_n[s] <= 8 else 16
                static_v, low, high = _fine_pair(
                    fine_x[t], fine_y[t], fine_w[t], fine_j[t], edges, fine_n[t], fine_x[s], fine_y[s],
                    fine_w[s], fine_j[s], u, m1 if n_col_edges[c] else 0,
                    (zt - ZC[c]) * (zt - ZC[c]) + np.float32(1e-9),
                    np.float32(0) if is_closed else inv_four_pi, inv_step, node_1, M_1, X, F, T, both_charges)
                n_points = u * fine_n[t]

            pair[w] = level_pair[lt, ls]
            for u in range(4):
                pair_nodes[4 * w + u] = node[u, k] if k < n_medium else node_1[u, 0]
            image = image_entry[e] if is_closed else -1
            if image >= 0:
                pair[w] += n_level_pairs  # the rest without the images
            n_image = 0
            if n_col_edges[c]:
                for i in range(m1):
                    p1 = row_place[row_edge[a, edges[i]]]
                    for j in range(4):
                        if col_edge[c, j] < 0:
                            continue
                        p2 = col_place[col_edge[c, j]]
                        f = np.float32(1)
                        if same:
                            # each pair of cells is taken once: within a cell only one triangle, and an
                            # edge between both cells gets its two equal contributions at once
                            if a == c and p2 > p1:
                                continue
                            if a != c and p1 == p2:
                                f = np.float32(2)
                        entry[na] = max(p1, p2) + n * min(p1, p2)
                        b = 5 * na
                        if k < n_medium:
                            for u in range(5):
                                weight[b + u] = f * M[i, j, u, k]
                        else:
                            for u in range(5):
                                weight[b + u] = f * M_1[i, j, u]
                        if is_closed:
                            weight[b + 4] = f * near_A[e, edges[i], j]
                        if image >= 0:
                            for u in range(IMAGES):
                                image_weight[n_image, u] = f * image_A[image, u, edges[i], j]
                            n_image += 1
                        if t == s:
                            sheet_entry[ns] = entry[na]
                            sheet_level[ns] = lt
                            sheet_weight[ns] = f * gram[t, edges[i], j]
                            ns += 1
                        na += 1
            if not (m1 and n_col_edges[c]):
                for u in range(4):
                    pair_nodes[4 * w + u] = 0
            ptr[w + 1] = na

            charge_entry[w] = -1
            charge_node[w] = 0
            charge_static[w] = 0
            if both_charges:
                g0 = max(0, min(int(low) - 1, n_nodes - 4))
                g1 = min(n_nodes - 1, max(int(high) + 2, g0 + 3))
                f = 1 / (area[t] * area[s])
                charge_static[w] = f * (near_V[e] if is_closed else static_v)
                p1 = row_charge[a]
                p2 = col_charge[c]
                charge_entry[w] = max(p1, p2) + n * min(p1, p2)
                charge_node[w] = g0
                if nv + n_nodes + IMAGES > len(charge_weight):
                    charge_weight = _grown(charge_weight, nv, 2 * len(charge_weight) + n_nodes + IMAGES)
                _spread_charge(X, F, n_points, g0, g1, sums, charge_weight, nv, f)
                nv += g1 - g0 + 1
            charge_ptr[w + 1] = nv
            w += 1

            if image >= 0:
                # The images follow as a pair of their own. The values at its four "grid points" are their factors.
                pair[w] = pair[w - 1] + n_level_pairs
                for i in range(n_image):
                    entry[na] = entry[ptr[w - 1] + i]
                    for u in range(IMAGES):
                        weight[5 * na + u] = image_weight[i, u]
                    weight[5 * na + 4] = 0
                    na += 1
                for u in range(4):
                    pair_nodes[4 * w + u] = u
                ptr[w + 1] = na
                charge_entry[w] = charge_entry[w - 1]
                charge_node[w] = 0
                charge_static[w] = 0
                if both_charges:
                    for u in range(IMAGES):
                        charge_weight[nv + u] = f * image_V[image, u]
                    nv += IMAGES
                charge_ptr[w + 1] = nv
                w += 1
        for e in range(near_ptr[t], near_ptr[t + 1]):
            closed[near_idx[e]] = -1
    return (zero[:m].copy(), pair[:w].copy(), pair_nodes[:4 * w].copy(), ptr[:w + 1].copy(),
            entry[:na].copy(), weight[:5 * na].copy(), charge_entry[:w].copy(), charge_node[:w].copy(),
            charge_ptr[:w + 1].copy(), charge_static[:w].copy(), charge_weight[:nv].copy(),
            sheet_entry[:ns].copy(), sheet_level[:ns].copy(), sheet_weight[:ns].copy())


# ---------------------------------------------------------------- near witnesses of the skeleton
# Helper rows of `near_witnesses`: row r begins at r * _ROW of one array and holds one number per column
# cell of a batch. Where a quantity has several rows, the first one is given. The first 44 rows are a
# copy of the column cells.
_ROW = 528  # a little more than a batch
_BATCH = 512  # column cells per batch
_X = 0  # 4 points
_Y = 4
_WEIGHT = 8
_CURRENT = 12  # 32 rows: (edge, direction, point)
_DZ2 = 44  # squared height difference
_CA = 45  # factor of 1/(4 pi R) in A, real and imaginary part
_CV = 47  # the same for V
_INV_R = 49  # 4 points, 1/(4 pi R) or 0
_FRACTION = 53  # 4 points, position within the table step
_SMOOTH_A = 57  # 4 points real part, 4 points imaginary part
_SMOOTH_V = 65
_FIELD = 73  # 16 rows: (edge, direction, real / imaginary part) of the vector potential
_CENTRE_A = 89  # value between the cell centres, real and imaginary part
_CENTRE_V = 91
_SUM_V = 93  # integral of the scalar potential, real and imaginary part
_STATIC = 95  # 1/(4 pi), or 0 where the 1/R part is known in closed form
_N_ROWS = 96


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _locate(b, index, m, xp, yp, h, last):
    """One row point against the four points of each column cell: 1/R and the place in the table."""
    for q in range(4):
        X = b[(_X + q) * _ROW:]
        Y = b[(_Y + q) * _ROW:]
        d = b[_DZ2 * _ROW:]
        f = b[_STATIC * _ROW:]
        r = b[(_INV_R + q) * _ROW:]
        g = b[(_FRACTION + q) * _ROW:]
        o = index[q * _ROW:]
        for k in range(m):
            x = xp - X[k]
            y = yp - Y[k]
            r2 = x * x + y * y
            r[k] = f[k] / np.sqrt(r2 + d[k])
            z = min(np.sqrt(np.sqrt(r2)) * h, last)
            i = np.int32(z)
            o[k] = i
            g[k] = z - np.float32(i)


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _read_table(b, index, offset, flat_table, m, part, row):
    """Smooth part at the four points into the rows row .. row + 7 (real, then imaginary parts).
    part: 0 for A, 2 for V; offset: start of the table of each level pair."""
    for q in range(4):
        g = b[(_FRACTION + q) * _ROW:]
        r = b[(row + q) * _ROW:]
        i = b[(row + 4 + q) * _ROW:]
        o = index[q * _ROW:]
        for k in range(m):
            e = np.uint64(offset[k] + 8 * o[k] + part)
            d = g[k]
            r[k] = flat_table[e] + d * flat_table[e + np.uint64(4)]
            i[k] = flat_table[e + np.uint64(1)] + d * flat_table[e + np.uint64(5)]


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _sum_vector(b, m):
    """Sum over the four column points: vector potential of each column edge and direction at the row
    point (rows _FIELD ..)."""
    for q in range(4):
        r = b[(_SMOOTH_A + q) * _ROW:]
        i = b[(_SMOOTH_A + 4 + q) * _ROW:]
        f = b[(_INV_R + q) * _ROW:]
        ar = b[_CA * _ROW:]
        ai = b[(_CA + 1) * _ROW:]
        for k in range(m):
            r[k] += ar[k] * f[k]
        for k in range(m):
            i[k] += ai[k] * f[k]
    g = b[_SMOOTH_A * _ROW:(_SMOOTH_A + 8) * _ROW]
    for j in range(8):
        c = b[(_CURRENT + 4 * j) * _ROW:(_CURRENT + 4 + 4 * j) * _ROW]
        o = b[(_FIELD + 2 * j) * _ROW:(_FIELD + 2 + 2 * j) * _ROW]
        for k in range(m):
            o[k] = (c[k] * g[k] + c[k + _ROW] * g[k + _ROW]
                    + c[k + 2 * _ROW] * g[k + 2 * _ROW] + c[k + 3 * _ROW] * g[k + 3 * _ROW])
        for k in range(m):
            o[k + _ROW] = (c[k] * g[k + 4 * _ROW] + c[k + _ROW] * g[k + 5 * _ROW]
                           + c[k + 2 * _ROW] * g[k + 6 * _ROW] + c[k + 3 * _ROW] * g[k + 7 * _ROW])


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _sum_scalar(b, m, w):
    """Adds the scalar potential of the four column points at a row point of weight w to rows _SUM_V."""
    r = b[_SUM_V * _ROW:]
    i = b[(_SUM_V + 1) * _ROW:]
    vr = b[_CV * _ROW:]
    vi = b[(_CV + 1) * _ROW:]
    for q in range(4):
        c = b[(_WEIGHT + q) * _ROW:]
        f = b[(_INV_R + q) * _ROW:]
        g = b[(_SMOOTH_V + q) * _ROW:]
        h = b[(_SMOOTH_V + 4 + q) * _ROW:]
        for k in range(m):
            r[k] += w * c[k] * (g[k] + vr[k] * f[k])
        for k in range(m):
            i[k] += w * c[k] * (h[k] + vi[k] * f[k])


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _add_edge(b, M, m, ax, ay):
    """Adds the field at the row point times the current density (ax, ay) of one row edge to M, whose
    rows are (edge of the column cell, real / imaginary part)."""
    for k in range(m):
        for j in range(4):
            for u in range(2):
                M[k + (2 * j + u) * _ROW] += (ax * b[k + (_FIELD + 4 * j + u) * _ROW]
                                              + ay * b[k + (_FIELD + 2 + 4 * j + u) * _ROW])


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def near_witnesses(F, n, R, C, row_edge, col_edge, row_place, col_place, row_charge, col_charge, cells,
                   medium, level_pair, table, step, cA, cV, pair_dz2, sheet):
    """Corrects the witness matrix of the skeleton for near pairs.

    `fill_box` has entered the values between cell centres everywhere. For cell pairs nearer than the
    medium threshold this function adds the difference to the 4 x 4 integral, with the 1/R part in closed
    form where it is available. The kept unknowns are then chosen from the same numbers that later stand
    in the matrix; with centre values alone an error remains that no tighter tolerance removes.

    F: witness matrix, flat, n rows (witnesses) by columns (unknowns of the box). R: cells of the box,
    C: cells of the witnesses; the edge and charge numbers are as in `near_pairs`. table .. sheet: fields
    of a FrequencyForm."""
    (centre, level_z, level, size, area, mid_x, mid_y, mid_w, mid_j, _, _, _, _, _, near_ptr, near_idx,
     near_A, near_V, gram, moment, image_entry, image_A, image_V) = cells
    n_level_pairs = len(level_z) * (len(level_z) + 1) // 2
    n1 = len(R)
    n2 = len(C)
    medium_limit = np.float32(medium * medium * MARGIN)
    inv_four_pi = np.float32(1 / FOUR_PI)
    closed = np.full(len(near_ptr) - 1, -1, np.int64)  # as in near_pairs
    flat_table = table.ravel()
    table_size = table.shape[1] * 8
    last = np.float32(table.shape[1] - 1)
    h = np.float32(step)
    XC = np.empty(n2, np.float32)
    YC = np.empty(n2, np.float32)
    ZC = np.empty(n2, np.float32)
    HC = np.empty(n2, np.float32)
    distance = np.empty(n2, np.float32)  # squared, in cell sizes
    N = np.empty(n2, np.int64)
    n_col_edges = np.zeros(n2, np.int64)
    column_data = np.empty((44, n2), np.float32)  # rows _X .. _CURRENT + 31 of all column cells
    edges = np.empty(4, np.int64)
    b = np.zeros(_N_ROWS * _ROW, np.float32)
    M = np.zeros((4, 8 * _ROW), np.float32)
    index = np.zeros(4 * _ROW, np.int32)
    offset = np.zeros(_ROW, np.int32)
    place = np.empty(_ROW, np.int64)
    for c in range(n2):
        t = C[c]
        XC[c] = centre[t, 0]
        YC[c] = centre[t, 1]
        ZC[c] = level_z[level[t]]
        HC[c] = size[t]
        for u in range(4):
            n_col_edges[c] += col_edge[c, u] >= 0
        for q in range(4):
            column_data[_X + q, c] = mid_x[t, q]
            column_data[_Y + q, c] = mid_y[t, q]
            column_data[_WEIGHT + q, c] = mid_w[t, q]
        for u in range(4):
            for v in range(2):
                for q in range(4):
                    column_data[_CURRENT + 8 * u + 4 * v + q, c] = mid_j[t, u, v, q]

    for a in range(n1):
        t = R[a]
        lt = level[t]
        x = centre[t, 0]
        y = centre[t, 1]
        zt = level_z[lt]
        ht = size[t]
        has_charge = row_charge[a] >= 0
        m1 = 0
        for u in range(4):
            if row_edge[a, u] >= 0:
                edges[m1] = u
                m1 += 1
        for c in range(n2):
            g = max(ht, HC[c])
            distance[c] = ((x - XC[c]) * (x - XC[c]) + (y - YC[c]) * (y - YC[c])
                           + (zt - ZC[c]) * (zt - ZC[c])) / (g * g)
        n_near = 0
        for c in range(n2):
            N[n_near] = c
            n_near += distance[c] < medium_limit
        for e in range(near_ptr[t], near_ptr[t + 1]):
            closed[near_idx[e]] = e

        for start in range(0, n_near, _BATCH):
            m = min(_BATCH, n_near - start)
            batch = N[start:start + m]
            for z in range(44 if m1 else 12):
                o = b[z * _ROW:]
                row = column_data[z]
                for k in range(m):
                    o[k] = row[batch[k]]
            # per pair: factors, and the value between the centres that is to be replaced
            for k in range(m):
                c = batch[k]
                s = C[c]
                p = level_pair[lt, level[s]]
                r2 = (x - XC[c]) * (x - XC[c]) + (y - YC[c]) * (y - YC[c])
                r = inv_four_pi / np.sqrt(r2 + np.float32(pair_dz2[p] + 1e-9))
                f = min(np.sqrt(np.sqrt(r2)) * h, last)
                i = np.int32(f)
                d = f - np.float32(i)
                e = p * table_size + 8 * i
                offset[k] = p * table_size
                ar = cA[p].real
                ai = cA[p].imag
                vr = cV[p].real
                vi = cV[p].imag
                b[k + _DZ2 * _ROW] = (zt - ZC[c]) * (zt - ZC[c]) + np.float32(1e-9)
                b[k + _CA * _ROW] = ar
                b[k + (_CA + 1) * _ROW] = ai
                b[k + _CV * _ROW] = vr
                b[k + (_CV + 1) * _ROW] = vi
                b[k + _CENTRE_A * _ROW] = flat_table[e] + d * flat_table[e + 4] + ar * r
                b[k + (_CENTRE_A + 1) * _ROW] = flat_table[e + 1] + d * flat_table[e + 5] + ai * r
                b[k + _CENTRE_V * _ROW] = flat_table[e + 2] + d * flat_table[e + 6] + vr * r
                b[k + (_CENTRE_V + 1) * _ROW] = flat_table[e + 3] + d * flat_table[e + 7] + vi * r
                b[k + _SUM_V * _ROW] = 0
                b[k + (_SUM_V + 1) * _ROW] = 0
                e = closed[s]
                place[k] = e
                b[k + _STATIC * _ROW] = inv_four_pi if e < 0 else np.float32(0)
                if e >= 0 and image_entry[e] >= 0:
                    offset[k] += n_level_pairs * table_size  # the rest without the images

            # quadrature: row point by row point
            for i in range(m1):
                M[i] = 0
            for p in range(4):
                _locate(b, index, m, mid_x[t, p], mid_y[t, p], h, last)
                if has_charge:
                    _read_table(b, index, offset, flat_table, m, 2, _SMOOTH_V)
                    _sum_scalar(b, m, mid_w[t, p])
                if m1:
                    _read_table(b, index, offset, flat_table, m, 0, _SMOOTH_A)
                    _sum_vector(b, m)
                    for i in range(m1):
                        _add_edge(b, M[i], m, mid_j[t, edges[i], 0, p], mid_j[t, edges[i], 1, p])

            # integral minus centre value into the matrix
            for k in range(m):
                c = batch[k]
                s = C[c]
                e = place[k]
                p = level_pair[lt, level[s]]
                image = image_entry[e] if e >= 0 else -1
                zr = b[k + _CENTRE_A * _ROW]
                zi = b[k + (_CENTRE_A + 1) * _ROW]
                ar = cA[p].real
                ai = cA[p].imag
                if n_col_edges[c]:
                    for i in range(m1):
                        u = edges[i]
                        p1 = row_place[row_edge[a, u]] * n
                        ax = moment[t, u, 0]
                        ay = moment[t, u, 1]
                        integral = M[i]
                        for j in range(4):
                            if col_edge[c, j] >= 0:
                                f = ax * moment[s, j, 0] + ay * moment[s, j, 1]
                                vr = integral[k + 2 * j * _ROW] - f * zr
                                vi = integral[k + (2 * j + 1) * _ROW] - f * zi
                                if e >= 0:
                                    static = near_A[e, u, j]
                                    vr += ar * static
                                    vi += ai * static
                                if image >= 0:
                                    for q in range(IMAGES):
                                        static = image_A[image, q, u, j]
                                        vr += cA[(2 + q) * n_level_pairs + p].real * static
                                        vi += cA[(2 + q) * n_level_pairs + p].imag * static
                                value = complex(vr, vi)
                                if s == t:
                                    value += sheet[lt] * gram[t, u, j]
                                F[p1 + col_place[col_edge[c, j]]] += value
                if has_charge and col_charge[c] >= 0:
                    vr = b[k + _SUM_V * _ROW]
                    vi = b[k + (_SUM_V + 1) * _ROW]
                    f = 1 / (area[t] * area[s])
                    if e >= 0:
                        vr += cV[p].real * near_V[e]
                        vi += cV[p].imag * near_V[e]
                    if image >= 0:
                        for q in range(IMAGES):
                            vr += cV[(2 + q) * n_level_pairs + p].real * image_V[image, q]
                            vi += cV[(2 + q) * n_level_pairs + p].imag * image_V[image, q]
                    F[row_charge[a] * n + col_charge[c]] += complex(vr * f - b[k + _CENTRE_V * _ROW],
                                                                    vi * f - b[k + (_CENTRE_V + 1) * _ROW])
        for e in range(near_ptr[t], near_ptr[t + 1]):
            closed[near_idx[e]] = -1
