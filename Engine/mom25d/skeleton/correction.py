"""Port admittances from the tree factorisation, corrected with the residual of the full matrix.

The tree (see `tree`) factors a matrix A~ in which weak couplings are left out: A~ = A + E, where E grows in
proportion to the tolerance of the skeletons. For the port excitations b (one column per port) it gives
x = A~^-1 b, and the admittance is Y = b^T A^-1 b. Because

    A^-1 = A~^-1 (1 + E A~^-1 + (E A~^-1)^2 + ...)

and A, A~ and E are symmetric, the partial sums of Y follow from x and the residual r = b - A x = E x alone:

    first order    Y1 = b^T x                      error  b^T A~^-1 E A^-1 b    linear in E
    second order   Y2 = Y1 + x^T r                 error of second order in E
    third order    Y3 = Y2 + r^T A~^-1 r           error of third order in E

Y2 is the value of the energy form 2 b^T x - x^T A x, which is stationary at the solution. That is why the
accuracy no longer depends linearly on the tolerance of the tree: a loose tolerance, which keeps the boxes
small and the factorisation fast, costs only a higher power of a small number.

Work: the residual needs one pass over all pairs of cells of the full matrix, without storing it. Far pairs
couple through the cell centres, near pairs with the quadrature of `nearpairs`. The third term needs no
second solution: with A~ = L L^T it is (L^-1 r)^T (L^-1 r), one pass up the tree with the factors at hand.

A few shapes of the current, such as currents that circulate between the sheets of a thick conductor, are
represented so poorly by the tree that the series converges slowly for them, or not at all. The result is
therefore not Y3 but the limit that the three partial sums point to, the Pade approximant

    Y = Y1 + D1 (D1 - D2)^-1 D1,    D1 = Y2 - Y1,  D2 = Y3 - Y2,

which is exact for a geometric series and holds beyond its radius of convergence.

Order of the work. Several frequencies are computed at the same time by one crew of threads. Each frequency
goes through four passes: up the tree (factorisation), down the tree (solution x), over all pairs of cells
(residual r), and up the tree again (third order). In each pass whatever is independent of each other, boxes
or pieces of the sum over the pairs, is a task of its own, and the thread that finishes a pass starts the
next one. An early frequency has priority over a later one, so that its memory is free again soon.
"""

import heapq
import itertools
import threading
from collections import deque
from typing import NamedTuple

import numba as nb
import numpy as np
import scipy.sparse as sp

from .kernels import (CHARGE_SCALE, CHILD_1, CHILD_2, CONDENSE, CONDENSE_ROWS, CONDENSE_WEIGHT, EXTRA_DIAGONAL,
                      FOUR_PI, LENGTH, MERGES, ROW_CHARGES, ROW_EDGES, fill_box)
from .linalg import copy_rest, eliminate, gemm_minus, gemm_minus_left, trsm_left
from .nearpairs import NearRules
from .threads import one_blas_thread
from .tree import BoxTree

FAR_CELLS = 32  # target cells per piece of the far sum
NEAR_PIECES = 8  # pieces of the near sum per thread
RESIDUAL_THREADS = 16  # most threads for the residual of one frequency; each needs sums over all cells


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _solve_down(L, n, n_out, ints, int_ptr, reals, real_ptr, X):
    """Way down through one box: X (P, n) holds the solution of the kept unknowns behind n_out.

    Fills in the eliminated unknowns, L^T x = -(coupling to the kept ones), and turns everything back into the
    unknowns the box had before the transformations of `kernels.fill_box`.
    """
    P = X.shape[0]
    if n_out:
        columns = L.reshape(n_out, n).T
        x = X.T
        x[:n_out] = 0
        if n > n_out:
            gemm_minus_left(n_out, P, n - n_out, columns[n_out:], x[n_out:], x[:n_out])
        trsm_left(1, n_out, P, columns, x)
    blocks = ints[int_ptr[CONDENSE]:int_ptr[CONDENSE + 1]]
    rows = ints[int_ptr[CONDENSE_ROWS]:int_ptr[CONDENSE_ROWS + 1]]
    w0 = real_ptr[CONDENSE_WEIGHT]
    a0 = 0
    for a in range(len(blocks) // 3):
        b0, m, k = blocks[3 * a], blocks[3 * a + 1], blocks[3 * a + 2]
        kept = rows[a0:a0 + k]
        for p in range(P):
            x = X[p]
            for j in range(m):
                c = reals[w0 + j * k:w0 + j * k + k]
                f = x[b0 + j]
                for i in range(k):
                    x[kept[i]] -= c[i] * f
        a0 += k
        w0 += k * m
    merges = ints[int_ptr[MERGES]:int_ptr[MERGES + 1]]
    for a in range(len(merges) // 2 - 1, -1, -1):
        for p in range(P):
            X[p, merges[2 * a + 1]] += X[p, merges[2 * a]]


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _solve_up(L, n, n_out, ints, int_ptr, reals, real_ptr, X, form):
    """Way up through one box, the transpose of `_solve_down`: X (P, n) is the right-hand side of the box.

    Afterwards X holds z = L^-1 X in the eliminated unknowns and the right-hand side of the parent box behind
    n_out. form (P, P) += z^T z.
    """
    P = X.shape[0]
    merges = ints[int_ptr[MERGES]:int_ptr[MERGES + 1]]
    for a in range(len(merges) // 2):
        for p in range(P):
            X[p, merges[2 * a]] += X[p, merges[2 * a + 1]]
    blocks = ints[int_ptr[CONDENSE]:int_ptr[CONDENSE + 1]]
    rows = ints[int_ptr[CONDENSE_ROWS]:int_ptr[CONDENSE_ROWS + 1]]
    a0 = len(rows)
    w0 = real_ptr[CONDENSE_WEIGHT]
    for a in range(len(blocks) // 3):
        w0 += blocks[3 * a + 1] * blocks[3 * a + 2]
    for a in range(len(blocks) // 3 - 1, -1, -1):
        b0, m, k = blocks[3 * a], blocks[3 * a + 1], blocks[3 * a + 2]
        a0 -= k
        w0 -= k * m
        kept = rows[a0:a0 + k]
        for p in range(P):
            x = X[p]
            for j in range(m):
                c = reals[w0 + j * k:w0 + j * k + k]
                s = np.complex64(0)
                for i in range(k):
                    s += c[i] * x[kept[i]]
                x[b0 + j] -= s
    if n_out:
        columns = L.reshape(n_out, n).T
        x = X.T
        trsm_left(0, n_out, P, columns, x)
        if n > n_out:
            gemm_minus(0, n - n_out, P, n_out, columns[n_out:], x[:n_out], x[n_out:])
    for p in range(P):
        for q in range(P):
            s = 0j
            for j in range(n_out):
                s += np.complex128(X[p, j]) * np.complex128(X[q, j])
            form[p, q] += s


@nb.njit(cache=True, nogil=True)
def _cubic_table(smooth, rows, factor_A, factor_V, table):
    """Smooth parts (m, n, 8) of a GreenTable in single precision; rows as in `table_form`.

    table (row, n, 16): per step the coefficients of d^0 .. d^3, each as A (real, imaginary), V (real, imaginary).
    """
    for i in range(len(rows)):
        cubics = smooth[rows[i, 0]]
        p = rows[i, 1]
        for k in range(len(cubics)):
            for m in range(4):
                a = cubics[k, 2 * m] * factor_A
                v = cubics[k, 2 * m + 1] * factor_V
                table[p, k, 4 * m] = a.real
                table[p, k, 4 * m + 1] = a.imag
                table[p, k, 4 * m + 2] = v.real
                table[p, k, 4 * m + 3] = v.imag


@nb.njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _far_fields(t0, t1, X, Y, level, runs, level_pair, table, step, cA, cV, pair_dz2, near_ptr, near,
                moments, charges, GA, GV, far_A, far_V):
    """Far pairs s < t of the target cells t0 .. t1 in level order, both directions.

    far_A (2 P, cell), far_V (P, cell) -= potentials at the cell centres of the current moments (2 P, cell)
    and the charges (P, cell). runs: start of each level in the order. near_ptr, near: pairs to leave out.
    GA, GV: work space (cell, t1 - t0) for the Green's functions.

    The first loop over the sources finds distances and table places, the second one reads the table; only
    split like this do they vectorise.
    """
    P = charges.shape[0]
    nt = t1 - t0
    inv_r = np.empty(t1, np.float32)
    fraction = np.empty(t1, np.float32)
    place = np.empty(t1, np.int32)
    last = np.float32(table.shape[1] - 1)
    one = np.float32(1)
    step = np.float32(step)
    for a in range(nt):
        t = t0 + a
        x0 = X[t]
        y0 = Y[t]
        ga = GA[:, a]
        gv = GV[:, a]
        for g in range(len(runs) - 1):
            c0 = runs[g]
            c1 = min(runs[g + 1], t)
            if c1 <= c0:
                continue
            p = level_pair[level[t], level[c0]]
            T = table[p]
            dz2 = np.float32(pair_dz2[p])
            ar = np.float32(cA[p].real / FOUR_PI)
            ai = np.float32(cA[p].imag / FOUR_PI)
            vr = np.float32(cV[p].real / FOUR_PI)
            vi = np.float32(cV[p].imag / FOUR_PI)
            for c in range(c0, c1):
                r2 = (x0 - X[c]) * (x0 - X[c]) + (y0 - Y[c]) * (y0 - Y[c])
                inv_r[c] = one / np.sqrt(r2 + dz2 + np.float32(1e-9))
                x = min(np.sqrt(np.sqrt(r2)) * step, last)
                k = np.int32(x)
                place[c] = k
                fraction[c] = x - np.float32(k)
            for c in range(c0, c1):
                r = inv_r[c]
                o = T[place[c]]
                d = fraction[c]
                ga[c] = complex(((o[12] * d + o[8]) * d + o[4]) * d + o[0] + ar * r,
                                ((o[13] * d + o[9]) * d + o[5]) * d + o[1] + ai * r)
                gv[c] = complex(((o[14] * d + o[10]) * d + o[6]) * d + o[2] + vr * r,
                                ((o[15] * d + o[11]) * d + o[7]) * d + o[3] + vi * r)
        for c in range(t, t1):
            ga[c] = 0
            gv[c] = 0
        for k in range(near_ptr[t], near_ptr[t + 1]):
            ga[near[k]] = 0
            gv[near[k]] = 0
    gemm_minus(0, 2 * P, nt, t1, moments, GA, far_A[:, t0:t1])
    gemm_minus(0, P, nt, t1, charges, GV, far_V[:, t0:t1])
    gemm_minus(1, 2 * P, t1, nt, moments[:, t0:t1], GA, far_A)
    gemm_minus(1, P, t1, nt, charges[:, t0:t1], GV, far_V)


@nb.njit(cache=True, nogil=True)
def _far_rows(order, edge_rows, moment, far_A, far_V, yI, yQ):
    """yI (row, P) and yQ (cell, P) -= the far potentials of `_far_fields`, tested with edges and charges."""
    P = far_V.shape[0]
    for k in range(len(order)):
        c = order[k]
        for e in range(4):
            row = edge_rows[c, e]
            mx = moment[c, e, 0]
            my = moment[c, e, 1]
            for p in range(P):
                yI[row, p] -= mx * far_A[2 * p, k] + my * far_A[2 * p + 1, k]
        for p in range(P):
            yQ[c, p] -= far_V[p, k]


def pade(y1, y2, y3):
    """Limit of a series of symmetric matrices from three partial sums; y3 where it cannot be trusted."""
    d1 = y2 - y1
    d2 = y3 - y2
    try:
        y = y1 + d1 @ np.linalg.solve(d1 - d2, d1)
    except np.linalg.LinAlgError:
        return y3
    if np.isfinite(y).all() and abs(y - y2).max() < 3 * max(abs(d1).max(), abs(d2).max()):
        return y
    return y3


class _Vector(NamedTuple):
    """A vector of the full system for all ports: solution or residual."""

    currents: np.ndarray  # (branch, P)
    charges: np.ndarray  # (cell, P)
    potentials: np.ndarray  # (cell, P)


class _Inputs(NamedTuple):
    """The solution and the Green's functions of a frequency, as the kernels of the residual take them."""

    table: np.ndarray  # (level pair, n, 16)
    step: np.float32  # table steps per sqrt(um)
    edge_currents: np.ndarray  # (cell, 4 edges, P)
    point_currents: np.ndarray  # (quadrature point, 6 P)
    moments: np.ndarray  # (2 P, cell in level order): integral of the current density over the cell
    charges: np.ndarray  # (P, cell in level order)


class _Sums(NamedTuple):
    """Potentials summed up by one thread: far pairs at the cell centres, near pairs as in `NearRules`."""

    far_A: np.ndarray
    far_V: np.ndarray
    Fe: np.ndarray
    yQ: np.ndarray
    Fd: np.ndarray


class _Crew:
    """Threads that share out tasks; a task may add further ones. The calling thread is one of them."""

    def __init__(self, n_threads):
        self.n_threads = n_threads
        self._waiting = []  # heap of (rank, number, function, arguments)
        self._number = itertools.count()
        self._unfinished = 0  # tasks that wait or run
        self._failure = None
        self._change = threading.Condition()

    def add(self, rank, function, tasks):
        """function(thread number, *task) for each of the tasks. Lower ranks go first, then the older task."""
        with self._change:
            for task in tasks:
                heapq.heappush(self._waiting, (rank, next(self._number), function, task))
            self._unfinished += len(tasks)
            self._change.notify(len(tasks))

    def run(self):
        """Work until no task is left. An exception in a task stops the crew and is raised here."""
        threads = [threading.Thread(target=self._work, args=(k,)) for k in range(1, self.n_threads)]
        for thread in threads:
            thread.start()
        self._work(0)
        for thread in threads:
            thread.join()
        if self._failure is not None:
            raise self._failure

    def _work(self, thread):
        try:
            while True:
                with self._change:
                    while not self._waiting and self._unfinished and self._failure is None:
                        self._change.wait()
                    if not self._waiting or self._failure is not None:
                        return
                    _, _, function, task = heapq.heappop(self._waiting)
                function(thread, *task)
                with self._change:
                    self._unfinished -= 1
                    if not self._unfinished:
                        self._change.notify_all()
        except BaseException as failure:
            with self._change:
                self._failure = self._failure or failure
                self._change.notify_all()


class _Store:
    """Large arrays that are used again by the next frequency.

    A new array of many megabytes costs as much time as the work with it: the system provides and clears it page
    by page, and the threads wait for each other meanwhile.
    """

    def __init__(self):
        self._free = {}

    def take(self, key, make):
        """An array that was given back under this key, with old content, or a new one from make()."""
        try:
            return self._free[key].pop()
        except (KeyError, IndexError):
            return make()

    def give(self, key, array):
        self._free.setdefault(key, []).append(array)


class _Frequency:
    """State of one frequency on its way through `TreeSolver.solve`."""

    def __init__(self, number, crew, dtype, table, sheet, wall):
        self.number, self.crew, self.dtype = number, crew, dtype
        self.table, self.sheet, self.wall = table, sheet, wall
        self.lock = threading.Lock()
        self.form = None  # FrequencyForm, made by the first thread that needs it
        self.z0 = None  # the matrix is divided by this impedance
        self.cubics = None  # smooth parts of the Green's functions, see `BoxTree.form`
        self.pivot = 1.0
        self.rests = {}  # box id -> what a box leaves to its parent: Schur complement, later right-hand side
        self.factors = {}  # box id -> columns of L of the eliminated unknowns
        self.top_inverse = None  # inverse of what is left at the root
        self.solution = None  # _Vector
        self.leaves_left = 0  # on the way down
        self.inputs = None  # _Inputs
        self.pieces = deque()  # of the residual, not yet taken
        self.shares_left = 0  # threads still at work on them
        self.sums = []  # one _Sums per thread that takes part
        self.residual = None  # _Vector, single precision
        self.first = self.second = self.third = None  # partial sums of Y z0

    def add(self, function, tasks):
        self.crew.add(self.number, function, [(self, *task) for task in tasks])


def _leaf_unknowns(leaf):
    """Pairs (numbers in the full system, places in the leaf): edges, extra branches, charges, potentials.

    A cell potential is the sum of the potential unknowns of its chain, so the last pair names cells and
    places more than once.
    """
    def section(name):
        return leaf.ints[leaf.int_ptr[name]:leaf.int_ptr[name + 1]]

    edges, extras, charges, chain_cells, chain_places = leaf.leaf_map
    return ((edges, section(ROW_EDGES)), (extras, section(EXTRA_DIAGONAL) % leaf.n),
            (charges, section(ROW_CHARGES)), (chain_cells, chain_places))


class TreeSolver(BoxTree):
    """Direct solver for the port admittances of a mesh: tree factorisation plus residual correction.

    excitation (port branches, P): voltages of the port sources for one volt at each of the P ports, i.e. the
    signs of the sources and their grouping to ports. The other arguments are those of `BoxTree`.

        solver = TreeSolver(cells, impedance, port_branches, excitation, tol=3e-3)
        solver.plan(low, high)                      # once per mesh
        Y = solver.solve([(table, sheet, wall)])    # any number of frequencies

    After `solve`: first, second, third (partial sums of the admittance per case, see the module text) and
    pivot (smallest pivot ratio of the factorisation per case).
    """

    def __init__(self, cells, impedance, port_branches, excitation, **options):
        super().__init__(cells, impedance, port_branches, **options)
        self.excitation = np.asarray(excitation, float)
        self._incidence = sp.csc_matrix((cells.inc_value, cells.inc_cell, cells.inc_ptr),
                                        (cells.n_cells, cells.n_branches))
        # missing cell edges point to a spare row behind the last branch
        self._edge_rows = np.where(cells.cell_edges < 0, cells.n_branches, cells.cell_edges)

    def plan(self, low, high):
        """Plan the tree with the GreenTables of the lowest and highest frequency, then the residual."""
        super().plan(low, high)
        arrays = self.cells.arrays
        n_cells = self.cells.n_cells

        # the far sum runs over the cells ordered by level, so that long stretches share one table
        self._level_order = order = np.argsort(arrays.level, kind="stable")
        self._level = arrays.level[order]
        self._level_runs = np.r_[0, np.nonzero(np.diff(self._level))[0] + 1, n_cells].astype(np.int64)
        self._x = np.ascontiguousarray(arrays.centre[order, 0])
        self._y = np.ascontiguousarray(arrays.centre[order, 1])

        self._near = NearRules(self.cells)
        place = np.empty(n_cells, np.int64)
        place[order] = np.arange(n_cells)
        self._near_in_order = self._near.other_order(place)

        # pieces of the near sum with about the same number of pairs
        n_pairs = len(self._near.pair_source)
        share = max(1, int(np.ceil(n_pairs / (NEAR_PIECES * self.threads))))
        cuts = np.searchsorted(self._near.pair_ptr, np.arange(0, n_pairs, share))
        cuts = np.unique(np.r_[cuts, n_cells]).tolist()
        self._pieces = [(self._near_piece, a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        self._pieces += [(self._far_piece, a, min(a + FAR_CELLS, n_cells))
                         for a in range(0, n_cells, FAR_CELLS)]
        self.release()
        return self

    def release(self):
        """Free the work space, which is kept from one `solve` to the next."""
        self._work = {}  # per thread
        self._store = _Store()

    def solve(self, cases, dtype=np.complex64):
        """Admittance matrices (P, P) in siemens for the cases [(GreenTable, sheet, wall), ...].

        sheet: impedance per metal level in ohm, wall: impedance of the via walls in ohm per square. dtype:
        precision of the factorisation; solution and couplings are always in single precision.
        """
        crew = _Crew(self.threads)
        frequencies = [_Frequency(number, crew, dtype, *case) for number, case in enumerate(cases)]
        for f in frequencies:
            f.add(self._climb, [(leaf,) for leaf in self.levels[0]])
        with one_blas_thread():
            crew.run()

        def siemens(name):
            sums = [getattr(f, name) for f in frequencies]
            return [0.5 * (y + y.T) * (1 / f.z0) for y, f in zip(sums, frequencies)]

        self.first, self.second, self.third = siemens("first"), siemens("second"), siemens("third")
        self.pivot = np.array([f.pivot for f in frequencies])
        return [pade(*sums) for sums in zip(self.first, self.second, self.third)]

    # factorisation and solution

    def _climb(self, thread, f, box):
        """Factor a leaf and climb on as long as the sibling is done; from the root the way leads down again."""
        with f.lock:
            if f.form is None:
                f.form, f.z0, f.cubics = self.form(f.table, f.sheet, f.wall)
        dtype = f.dtype
        if (thread, dtype) not in self._work:
            n, n_couplings, n_scratch = self.largest
            self._work[thread, dtype] = (np.empty(n * n, dtype), np.empty(n_couplings, np.complex64),
                                         np.empty(n_scratch, dtype))
        matrix, couplings, scratch = self._work[thread, dtype]
        rests = (np.zeros(0, dtype), np.zeros(0, dtype))
        while box is not None:
            n, n_out = box.n, box.n_out
            store = self._store
            if box.children:
                rests = tuple(f.rests.pop(child.id) for child in box.children)
            fill_box(matrix, n, n, *rests, box.ints, box.int_ptr, box.reals, box.real_ptr, *f.form,
                     not box.children, couplings, scratch)
            for child, used in zip(box.children, rests):
                store.give((child.id, dtype), used)
            pivot = eliminate(matrix[:n * n].reshape(n, n).T, n, n_out)
            rest = store.take((box.id, dtype), lambda: np.empty((n - n_out) ** 2, dtype))
            copy_rest(matrix, n, n_out, rest)
            factor = store.take(box.id, lambda: np.empty(n * n_out, np.complex64))
            factor[:] = matrix[:n * n_out]
            parent = box.parent
            with f.lock:
                f.pivot = min(f.pivot, pivot)
                f.rests[box.id] = rest
                f.factors[box.id] = factor
                ready = parent is not None and all(child.id in f.rests for child in parent.children)
            if parent is None:
                self._descend(thread, f, box, self._solve_top(f))
            box = parent if ready else None

    def _solve_top(self, f):
        """First order Y1 = b^T x and the solution of what is left at the root (P, unknown)."""
        cells = self.cells
        root = self.boxes[-1]
        m = root.n - root.n_out
        rest = np.tril(f.rests.pop(root.id).reshape(m, m).T).astype(complex)  # above the diagonal: not set
        f.top_inverse = np.linalg.inv(rest + np.tril(rest, -1).T)
        top = f.top_inverse[:, self.port_places] @ self.excitation
        f.first = self.excitation.T @ top[self.port_places]

        P = self.excitation.shape[1]
        f.solution = _Vector(np.zeros((cells.n_branches, P), np.complex64),
                             np.zeros((cells.n_cells, P), np.complex64),
                             np.zeros((cells.n_cells, P), np.complex64))
        f.leaves_left = len(self.levels[0])
        return top.T.astype(np.complex64)

    def _descend(self, thread, f, box, kept):
        """Solution of a box, given that of the unknowns it left to its parent, and on to its children. Boxes
        of a level write to different rows of the solution. The last leaf starts the residual."""
        while True:
            x = np.empty((self.excitation.shape[1], box.n), np.complex64)
            x[:, box.n_out:] = kept
            _solve_down(f.factors[box.id], box.n, box.n_out, box.ints, box.int_ptr, box.reals, box.real_ptr,
                        x)
            if not box.children:
                break
            first, second = (x[:, box.ints[box.int_ptr[k]:box.int_ptr[k + 1]]] for k in (CHILD_1, CHILD_2))
            f.add(self._descend, [(box.children[1], second)])
            box, kept = box.children[0], first
        edges, extras, charges, chains = _leaf_unknowns(box)
        f.solution.currents[edges[0]] = x[:, edges[1]].T
        f.solution.currents[extras[0]] = x[:, extras[1]].T
        f.solution.charges[charges[0]] = x[:, charges[1]].T
        np.add.at(f.solution.potentials, chains[0], x[:, chains[1]].T)
        with f.lock:
            f.leaves_left -= 1
            last = not f.leaves_left
        if last:
            f.inputs = self._residual_inputs(f)
            f.pieces.extend(self._pieces)
            f.shares_left = min(self.threads, RESIDUAL_THREADS, len(self._pieces))
            f.add(self._residual_share, [()] * f.shares_left)

    # residual of the full matrix

    def _residual_share(self, thread, f):
        """The part of one thread in the sum over all cell pairs: takes pieces as long as there are any."""
        sums = self._store.take("sums", self._new_sums)
        for a in sums:
            a[:] = 0
        while True:
            try:
                piece, first, last = f.pieces.popleft()
            except IndexError:
                break
            piece(thread, f, sums, first, last)
        with f.lock:
            f.sums.append(sums)
            f.shares_left -= 1
            last = not f.shares_left
        if last:
            self._second_order(f)

    def _new_sums(self):
        P = self.excitation.shape[1]
        n_cells = self.cells.n_cells
        return _Sums(np.empty((2 * P, n_cells), np.complex64, order="F"),
                     np.empty((P, n_cells), np.complex64, order="F"), *self._near.fields(P))

    def _residual_inputs(self, f):
        """The solution in the forms that the near and the far sum need, and the table of the frequency."""
        n_cells = self.cells.n_cells
        order = self._level_order
        currents, charges, _ = f.solution
        P = currents.shape[1]
        padded = np.concatenate([currents, np.zeros((1, P), np.complex64)])
        edge_currents = np.ascontiguousarray(padded[self._edge_rows])
        moments = np.einsum("ckp,ckd->cpd", edge_currents, self.cells.arrays.moment)
        table = np.zeros((2 * len(f.form.pair_dz2), f.table.smooth.shape[2], 16), np.float32)
        for values, rows in f.cubics:
            _cubic_table(values, rows, LENGTH, -LENGTH * CHARGE_SCALE ** 2, table)
        return _Inputs(table, np.float32(f.table.step * 1e-3), edge_currents,
                       self._near.point_currents(edge_currents, charges),
                       np.asfortranarray(moments[order].reshape(n_cells, 2 * P).T),
                       np.asfortranarray(charges[order].T))

    def _near_piece(self, thread, f, sums, first, last):
        """Near pairs of the target cells first .. last (tree order)."""
        form, inputs = f.form, f.inputs
        self._near.pairs(first, last, form.level_pair, inputs.table, inputs.step, form.cA, form.cV,
                         form.sheet, inputs.edge_currents, f.solution.charges, inputs.point_currents,
                         sums.Fe, sums.yQ, sums.Fd)

    def _far_piece(self, thread, f, sums, first, last):
        """Far pairs of the target cells first .. last (level order)."""
        if thread not in self._work:
            shape = (self.cells.n_cells, FAR_CELLS)
            self._work[thread] = tuple(np.empty(shape, np.complex64, order="F") for _ in range(2))
        form, inputs = f.form, f.inputs
        _far_fields(first, last, self._x, self._y, self._level, self._level_runs, form.level_pair,
                    inputs.table, inputs.step, form.cA, form.cV, form.pair_dz2, *self._near_in_order,
                    inputs.moments, inputs.charges, *self._work[thread], sums.far_A, sums.far_V)

    def _second_order(self, f):
        """Second order of a frequency once all pairs are summed; then the way up for the third."""
        residual = self._residual(f)
        f.inputs = None
        for sums in f.sums:
            self._store.give("sums", sums)
        f.sums.clear()
        f.second = f.first + sum(a.astype(complex).T @ r for a, r in zip(f.solution, residual))
        f.solution = None
        f.residual = _Vector(*(r.astype(np.complex64) for r in residual))
        f.third = f.second.copy()
        f.add(self._third_order, [(leaf,) for leaf in self.levels[0]])

    def _residual(self, f):
        """r = b - A x of the full system in double precision, from the summed potentials."""
        cells = self.cells
        n_edges = cells.n_edges
        P = self.excitation.shape[1]
        far_A, far_V, Fe, yQ, Fd = f.sums[0]
        for more in f.sums[1:]:
            for total, part in zip(f.sums[0], more):
                total += part
        currents, charges, potentials = (a.astype(complex) for a in f.solution)

        # A x without the incidence: potentials tested with the edge currents and the unit cell charges
        yI = np.zeros((cells.n_branches + 1, P), complex)
        self._near.distribute(self._edge_rows, Fe, Fd, yI, yQ)
        _far_rows(self._level_order, self._edge_rows, cells.arrays.moment, far_A, far_V, yI, yQ)
        yI = yI[:-1]
        extra = currents[n_edges:]
        yI[n_edges:] += self.extra_inductance @ extra + f.form.extra[:, None] * extra

        b = np.zeros((cells.n_branches, P))
        b[n_edges + self.port_branches] = self.excitation
        s = float(f.form.coupling)
        return _Vector(b - yI - self._incidence.T @ potentials, s * potentials - yQ,
                       s * charges - self._incidence @ currents)

    def _third_order(self, thread, f, box):
        """Third-order term r^T A~^-1 r: from a leaf up as long as the sibling is done, with the factors at
        hand. Adds the part of each box to f.third."""
        P = self.excitation.shape[1]
        while box is not None:
            x = np.zeros((P, box.n), np.complex64)
            for number, child in enumerate(box.children):
                x[:, box.ints[box.int_ptr[number]:box.int_ptr[number + 1]]] = f.rests.pop(child.id)
            if not box.children:
                edges, extras, charges, chains = _leaf_unknowns(box)
                x[:, edges[1]] = f.residual.currents[edges[0]].T
                x[:, extras[1]] = f.residual.currents[extras[0]].T
                x[:, charges[1]] = f.residual.charges[charges[0]].T
                np.add.at(x.T, chains[1], f.residual.potentials[chains[0]])
            part = np.zeros((P, P), complex)
            factor = f.factors.pop(box.id)
            _solve_up(factor, box.n, box.n_out, box.ints, box.int_ptr, box.reals, box.real_ptr, x, part)
            self._store.give(box.id, factor)
            rest = x[:, box.n_out:]
            parent = box.parent
            if parent is None:
                part += rest @ f.top_inverse @ rest.T
                f.residual = None
            with f.lock:
                f.third += part
                f.rests[box.id] = rest
                ready = parent is not None and all(child.id in f.rests for child in parent.children)
            box = parent if ready else None
