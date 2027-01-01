"""Plan of the direct solver: which unknowns are eliminated in which box of the tree.

The unknowns are branch currents (cell edges, via pieces, port sources), one potential and one charge per
cell. The equations are the voltage of every branch, the potential of every charge and the continuity of every
cell, a complex symmetric matrix. A binary tree over the cells divides it: a leaf assembles the matrix of its
own unknowns and eliminates what the outside does not need; a box further up joins the rests of its two
children, adds the couplings between them, and eliminates again. What remains at the root are the port sources
and a few unknowns more, from which the admittances follow.

Most currents and charges of a box act on the distant outside only through a few combinations. These are found
once per mesh: the couplings to witnesses (all unknowns in a ring around the box, a random sample of those
further away) are computed at the highest frequency, and a pivoted factorization selects the unknowns whose
columns represent the others up to the tolerance `tol` ("skeleton"). The matrix is then transformed so that
the others no longer act on the outside, and they can be eliminated inside the box.

Potentials need more care, because the numbers of a frequency are computed in single precision. In a box, all
cells that are connected by branches inside form a conductor piece. The potentials of a piece are carried as
one common value (that of its anchor cell) plus differences. Between the common value and a branch within the
piece the matrix then holds an exact zero, not a small difference of large numbers. A difference is eliminated
only where it finds a good pivot, otherwise one level further up. Pivots are worst at the lowest frequency, so
the plan runs through the elimination once with the numbers of that frequency.

The result is a set of `Box` objects. Each holds flat integer and real lists with everything that
`kernels.fill_box` needs to assemble the box at any frequency: places in the matrix, near-pair integrals,
incidence, combinations. A new frequency then takes one compiled call per box to assemble it and one to
eliminate.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import NamedTuple

import numba as nb
import numpy as np

from ..constants import EPS0, MU0
from ..solver import via_impedance
from .cells import IMAGE_RANGE, rod_inductance
from .kernels import (
    CHARGE_ENTRY, CHARGE_NODE, CHARGE_PTR, CHARGE_SCALE, CHARGE_STATIC, CHARGE_WEIGHT, CHILD_1, CHILD_2,
    COL_CELLS, COL_CHARGE_CELLS, COL_CHARGES, COL_EDGE_CELLS, COL_EDGES, COL_MOMENT, CONDENSE, CONDENSE_ROWS,
    CONDENSE_WEIGHT, CONTINUITY, CONTINUITY_WEIGHT, EXTRA_DIAGONAL, EXTRA_ENTRY, EXTRA_NUMBER, EXTRA_WEIGHT,
    IMAGES, INCIDENCE, INCIDENCE_WEIGHT, LENGTH, LEVEL_RUNS, MERGES, NEAR_ENTRY, NEAR_NODES, NEAR_PAIR, NEAR_PTR,
    NEAR_WEIGHT, NEAR_ZERO, NODE_STEP, ROW_CELLS, ROW_CHARGE_CELLS, ROW_CHARGES, ROW_EDGE_CELLS, ROW_EDGES,
    ROW_MOMENT, SHEET_ENTRY, SHEET_LEVEL, SHEET_WEIGHT, fill_box, near_pairs, near_witnesses, table_form)
from .linalg import choose_pivots, copy_rest, eliminate, reordered, skeleton
from .threads import one_blas_thread


N_INT_SECTIONS = CONDENSE_ROWS + 1
N_REAL_SECTIONS = CONDENSE_WEIGHT + 1
PLACE_SECTIONS = (CHILD_1, CHILD_2, ROW_EDGES, COL_EDGES, ROW_CHARGES, COL_CHARGES, MERGES, CONDENSE_ROWS)
ENTRY_SECTIONS = (NEAR_ENTRY, CHARGE_ENTRY, SHEET_ENTRY, INCIDENCE, CONTINUITY, EXTRA_ENTRY, EXTRA_DIAGONAL)

PIVOT_MIN = 3e-3  # smallest pivot of a potential, relative to the admittance of the branches at its cell
RING_MIN = 0.12  # lower limit of `ring`: narrower rings about double the error
SHEET_FREQ = 5e9  # Hz, frequency of the sheet coupling in the witness form
IMAGE_RATIO = 1.5  # distances of the images integrated in closed form grow by this factor, see `BoxTree._find_images`
WITNESS_DZ2 = 1e-2  # um^2, added to the squared height difference in the witness form
NO_INTS = np.zeros(0, np.int32)
NO_REALS = np.zeros(0, np.float32)
NO_REST = np.zeros(0, np.complex64)


class FrequencyForm(NamedTuple):
    """One frequency as the kernels take it: single precision, micrometres, divided by j w mu0 LENGTH."""

    centre: np.ndarray  # (cells, 2)
    level: np.ndarray  # metal level per cell
    level_pair: np.ndarray  # (levels, levels), number of the pair
    table: np.ndarray  # (2 pairs, steps, 8), smooth part of A and V, then its rest without images: values and slopes
    nodes: np.ndarray  # (3 pairs, points, 4), the same at the grid points of the near pairs, then the image factors
    step: np.float32  # table steps per sqrt(um)
    cA: np.ndarray  # ((2 + IMAGES) pairs,), factor of the 1 / (4 pi R) part of A, twice, then those of the images
    cV: np.ndarray  # the same for V
    pair_dz2: np.ndarray  # (pairs,), squared height difference
    sheet: np.ndarray  # sheet impedance per metal level
    extra: np.ndarray  # resistance per extra branch
    coupling: np.float32  # factor between charge and potential in the continuity equation


class Box:
    """Box of the tree with its part of the plan.

    An unknown of the box has a place in its matrix; the first `n_out` places are eliminated, the others form
    the rest that is handed to the parent.
    """

    __slots__ = (
        "number",  # number within the level
        "id",  # number in BoxTree.boxes
        "first", "last",  # cells first .. last - 1
        "children", "parent",
        "branches", "potentials", "charges",  # unknowns that enter the box (numbers of branches and cells)
        "kept_branches", "kept_potentials", "kept_charges",  # unknowns that stay in the rest
        "order",  # place in the rest of kept_branches, kept_potentials, kept_charges, one after the other;
        #           valid until the parent has been planned (BoxTree._sort_rests changes the order afterwards)
        "n", "n_out",  # number of unknowns, number of eliminated ones
        "ints", "int_ptr", "reals", "real_ptr",  # lists for fill_box and the starts of their sections
        "pair_work", "work",  # sizes of the two work arrays of fill_box
        "low_rest",  # rest at the lowest frequency, only while planning
        "chain_length",  # leaves: number of potential unknowns that add up to the potential of each cell
        "leaf_map",  # leaves: where the solution of the whole mesh finds its unknowns, see BoxTree._map_leaf
    )

    def __init__(self, number, first, last, branches, potentials, charges, children=()):
        self.number = number
        self.first = first
        self.last = last
        self.branches = branches
        self.potentials = potentials
        self.charges = charges
        self.children = children
        self.parent = None
        self.low_rest = None
        self.chain_length = None
        self.leaf_map = None


class _CellList(NamedTuple):
    """Cells touched by a set of branches and charges, sorted by metal level."""

    cells: np.ndarray
    runs: np.ndarray  # level, start, end of each run of cells on one level
    edge_number: np.ndarray  # (cells, 4), number of each cell edge in the set of branches, -1: not in it
    edge_cells: np.ndarray  # (branches, 2), position in `cells` of both cells of a branch
    charge_number: np.ndarray  # (cells,), number of the cell in the set of charges, -1: not in it
    charge_cells: np.ndarray  # (charges,), position in `cells`


class _Side(NamedTuple):
    """One of the two sets of unknowns whose mutual couplings a box computes."""

    branches: np.ndarray  # numbers in the mesh
    charges: np.ndarray
    branch_place: np.ndarray  # places in the matrix of the box
    charge_place: np.ndarray


class _Selection(NamedTuple):
    """Result of the skeleton selection. All entries are positions in box.branches or box.charges."""

    dropped_edges: np.ndarray
    dropped_extra: np.ndarray
    dropped_charges: np.ndarray
    kept_charges: np.ndarray
    combinations: list  # (kept, dropped, X, are charges): dropped columns = kept columns times X


class _Scratch(threading.local):
    """Arrays that every thread keeps between boxes."""

    def __init__(self, n_cells):
        self.cell_place = np.full(n_cells, -1, np.int32)
        self.matrix = NO_REST
        self.pairs = NO_REST
        self.work = NO_REST
        self.blocks = {}

    def reserve(self, matrix, pairs, work):
        """Make the arrays at least this long."""
        if len(self.matrix) < matrix:
            self.matrix = np.empty(matrix, np.complex64)
        if len(self.pairs) < pairs:
            self.pairs = np.empty(pairs, np.complex64)
        if len(self.work) < work:
            self.work = np.empty(work, np.complex64)

    def block(self, name, m, n):
        """Real array (m, n), stored by columns, with old content."""
        if name not in self.blocks or len(self.blocks[name]) < m * n:
            self.blocks[name] = np.empty(m * n)
        return self.blocks[name][:m * n].reshape(n, m).T


def _pack(sections, dtype):
    """Join the sections into one flat array; returns it with the start of every section (and the end)."""
    flat = [np.ascontiguousarray(x, dtype).ravel() for x in sections]
    starts = np.cumsum([0] + [len(x) for x in flat]).astype(np.int64)
    return np.concatenate(flat), starts


def _entry(a, b, n):
    """Position of the matrix entry (a, b) in the lower triangle, stored by columns of length n."""
    return np.maximum(a, b) + n * np.minimum(a, b)


def _place_or_none(place, number):
    """place[number], but -1 where the number is -1."""
    return np.append(place, -1)[number]


# ---------------------------------------------------------------- compiled helpers of the plan
@nb.njit(cache=True, nogil=True)
def _touched_cells(branches, charges, n_edges, edge_cells, cell_edges, level, n_levels, place, sort_key):
    """Fields of _CellList for the cell edges among `branches` and for `charges`.

    place: work array over all cells, -1 on entry and on exit."""
    n = 0
    cells = np.empty(2 * len(branches) + len(charges), np.int32)
    for a in range(len(branches)):
        e = branches[a]
        if e < n_edges:
            for k in range(2):
                t = edge_cells[e, k]
                if place[t] < 0:
                    place[t] = 0
                    cells[n] = t
                    n += 1
    for a in range(len(charges)):
        if place[charges[a]] < 0:
            place[charges[a]] = 0
            cells[n] = charges[a]
            n += 1
    cells = cells[:n]
    cells = cells[np.argsort(sort_key[cells])]

    runs = np.empty(3 * n_levels, np.int32)
    n_runs = 0
    for a in range(n):
        place[cells[a]] = a
        if a == 0 or level[cells[a]] != level[cells[a - 1]]:
            runs[3 * n_runs] = level[cells[a]]
            runs[3 * n_runs + 1] = a
            n_runs += 1
        runs[3 * n_runs - 1] = a + 1

    edge_number = np.full((n, 4), -1, np.int32)
    cells_of_edge = np.empty((len(branches), 2), np.int32)
    for a in range(len(branches)):
        e = branches[a]
        if e < n_edges:
            for k in range(2):
                t = place[edge_cells[e, k]]
                cells_of_edge[a, k] = t
                for i in range(4):
                    if cell_edges[cells[t], i] == e:
                        edge_number[t, i] = a
    charge_number = np.full(n, -1, np.int32)
    cell_of_charge = np.empty(len(charges), np.int32)
    for a in range(len(charges)):
        cell_of_charge[a] = place[charges[a]]
        charge_number[cell_of_charge[a]] = a
    for a in range(n):
        place[cells[a]] = -1
    return cells, runs[:3 * n_runs].copy(), edge_number, cells_of_edge, charge_number, cell_of_charge


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _renumber_entries(entries, n, new_place):
    """Move entries of the lower triangle (see _entry) to the new places of their row and column; -1 stays."""
    for k in range(len(entries)):
        if entries[k] >= 0:
            a = new_place[entries[k] % n]
            b = new_place[entries[k] // n]
            entries[k] = max(a, b) + n * min(a, b)


@nb.njit(cache=True, nogil=True)
def _weighted_block(matrix, n, row0, row1, col0, col1, weight, out):
    """Block of the matrix (stored by columns of length n) times row weights; real above imaginary part."""
    m = row1 - row0
    for j in range(col1 - col0):
        q = (col0 + j) * n + row0
        for i in range(m):
            v = matrix[q + i]
            out[i, j] = v.real * weight[i]
            out[m + i, j] = v.imag * weight[i]


@nb.njit(cache=True, nogil=True)
def _root(link, i):
    """Representative of i in a union-find forest, with path halving."""
    while link[i] != i:
        link[i] = link[link[i]]
        i = link[i]
    return i


@nb.njit(cache=True, nogil=True)
def _join_pieces(inner, ptr, tri, anchor, crossed, first, last, chain, chain_length):
    """Join the conductor pieces of the cells first .. last - 1 that the branches `inner` connect.

    anchor: per cell, the cell whose potential stands for the piece. chain: per cell, the potential unknowns
    that add up to its potential. Both are updated. Where possible the anchor is a crossed cell, that is one
    with a branch that leaves the box, because its potential is needed further up anyway.
    Returns the merges (anchor that stays, anchor that becomes a difference) and the list of anchors."""
    n = last - first
    link = np.arange(n)
    old = anchor[first:last].copy()
    for a in range(len(inner)):
        e = inner[a]
        r = _root(link, old[tri[ptr[e]] - first] - first)
        for k in range(ptr[e] + 1, ptr[e + 1]):
            q = _root(link, old[tri[k] - first] - first)
            if q != r:
                link[q] = r

    new = np.full(n, -1, np.int64)  # anchor of the piece with this representative
    was_anchor = np.zeros(n, np.bool_)
    for i in range(n):
        was_anchor[old[i] - first] = True
    for attempt in range(2):  # crossed cells first, then any
        for i in range(n):
            if was_anchor[i] and (attempt or crossed[first + i]):
                r = _root(link, i)
                if new[r] < 0:
                    new[r] = first + i

    merges = np.empty((n, 2), np.int64)
    n_merges = 0
    anchors = np.empty(n, np.int64)
    n_anchors = 0
    for i in range(n):
        if was_anchor[i]:
            r = new[_root(link, i)]
            if r != first + i:
                merges[n_merges, 0] = r
                merges[n_merges, 1] = first + i
                n_merges += 1
            else:
                anchors[n_anchors] = r
                n_anchors += 1
    for i in range(n):
        r = new[_root(link, old[i] - first)]
        if r != old[i]:
            chain[first + i, chain_length[first + i]] = r
            chain_length[first + i] += 1
        anchor[first + i] = r
    return merges[:n_merges].copy(), anchors[:n_anchors].copy()


@nb.njit(cache=True, nogil=True)
def _incidence_entries(branches, ptr, tri, value, first, last, chain, chain_length, potential_place,
                       branch_place, n):
    """Entries between the branches and the potentials of the cells first .. last - 1.

    The values are summed per potential unknown. For a branch within a conductor piece the sum over the common
    potential is zero; the entry is then left out, so that no rounding error takes its place."""
    entries = np.empty(16 * len(branches) + 16, np.int32)
    weights = np.empty(16 * len(branches) + 16, np.float32)
    m = 0
    longest = 0
    for a in range(len(branches)):
        longest = max(longest, ptr[branches[a] + 1] - ptr[branches[a]])
    found = np.empty(longest * chain.shape[1] + 1, np.int64)
    total = np.empty(len(found))
    for a in range(len(branches)):
        e = branches[a]
        k = 0
        largest = 0.0
        for i in range(ptr[e], ptr[e + 1]):
            t = tri[i]
            if first <= t < last:
                largest = max(largest, abs(value[i]))
                for u in range(chain_length[t]):
                    h = 0
                    while h < k and found[h] != chain[t, u]:
                        h += 1
                    if h == k:
                        found[k] = chain[t, u]
                        total[k] = 0
                        k += 1
                    total[h] += value[i]
        for h in range(k):
            if abs(total[h]) > 1e-6 * largest:
                if m == len(entries):
                    entries = np.concatenate((entries, np.empty(m, np.int32)))
                    weights = np.concatenate((weights, np.empty(m, np.float32)))
                p1 = branch_place[a]
                p2 = potential_place[found[h]]
                entries[m] = max(p1, p2) + n * min(p1, p2)
                weights[m] = total[h]
                m += 1
    return entries[:m].copy(), weights[:m].copy()


@nb.njit(cache=True, nogil=True, error_model="numpy")
def _largest_admittance(n_edges, edge_cells, cell_edges, level, level_pair, near_ptr, near_idx, near_A, image_entry,
                        image_A, gram, cA, sheet, extra_inductance, extra, ptr, tri, value, n_cells):
    """Largest admittance 1 / |self impedance| of the branches at each cell, the scale of potential pivots."""
    largest = np.zeros(n_cells)
    n_pairs = len(cA) // (2 + IMAGES)
    for e in range(len(ptr) - 1):
        z = 0j
        if e < n_edges:
            for k in range(2):
                t = edge_cells[e, k]
                lt = level[t]
                j = near_ptr[t] + np.searchsorted(near_idx[near_ptr[t]:near_ptr[t + 1]], t)
                for i in range(4):
                    if cell_edges[t, i] == e:
                        z += cA[level_pair[lt, lt]] * near_A[j, i, i] + sheet[lt] * gram[t, i, i]
                        if image_entry[j] >= 0:
                            for q in range(IMAGES):
                                z += cA[(2 + q) * n_pairs + level_pair[lt, lt]] * image_A[image_entry[j], q, i, i]
        else:
            z += extra_inductance[e - n_edges, e - n_edges] + extra[e - n_edges]
        for k in range(ptr[e], ptr[e + 1]):
            largest[tri[k]] = max(largest[tri[k]], value[k] ** 2 / abs(z))
    return largest


# ---------------------------------------------------------------- the tree
class BoxTree:
    """Elimination plan over the tree of `cells`.

    impedance     callable freq -> (sheet impedance per metal level [ohm], wall impedance of a via [ohm per
                  square])
    port_branches numbers of the extra branches that are port sources; they are never eliminated
    tol           relative accuracy of the skeletons
    ring          width of the ring around a box in which every unknown is a witness, in box diagonals
    far           lower limit for the expected number of witnesses
    image         vias see their mirror image in the ground plane

    Results of `plan`:
    levels           list of boxes per level, leaves first
    boxes            all boxes, in the same order
    port_places      place of each port source in the rest of the root
    extra_inductance (extra, extra) float32, inductance matrix of the extra branches / (mu0 LENGTH)
    sizes            per level: boxes, largest n, largest rest, total number of branches
    largest          largest n, pair_work and work of all boxes
    `wall_squares` (length / circumference of each extra branch) is there from the start.
    """

    def __init__(self, cells, impedance, port_branches, tol=3e-3, ring=0.3, far=300, threads=2, image=True):
        self.cells = cells
        self.impedance = impedance
        self.port_branches = np.asarray(port_branches, np.int64)
        self.tol = tol
        self.ring = max(ring, RING_MIN)
        self.far = far
        self.threads = threads
        self.image = image
        self.is_port = np.zeros(cells.n_branches, bool)
        self.is_port[cells.n_edges + self.port_branches] = True
        extra = cells.extra
        vertical = ~extra.lateral
        self.wall_squares = np.zeros(cells.n_extra)
        self.wall_squares[vertical] = ((extra.z1 - extra.z0) / (np.pi * extra.drill))[vertical]
        self._scratch = _Scratch(cells.n_cells)

    def form(self, table, sheet=None, wall=None):
        """FrequencyForm of a GreenTable, the reference impedance j w mu0 LENGTH, and the smooth parts in double
        precision as [(cubics, rows), ...], see `table_form`.

        Without impedances this is the witness form. It takes those of 5 GHz times the ratio of the
        frequencies, so that they weigh as much against the inductances as at 5 GHz. The witnesses are
        computed at the highest frequency only; with the impedances of that frequency the skeletons would
        hardly see the coupling through the sheets, which matters at low frequencies."""
        cells = self.cells
        omega = table.omega
        if sheet is None:
            ratio = omega / (2 * np.pi * SHEET_FREQ)
            sheet, wall = (ratio * z for z in self.impedance(SHEET_FREQ))
        n_pairs = len(cells.pair_dz2)
        n_levels, _, n_steps, _ = table.smooth.shape
        smooth = np.zeros((2 * n_pairs, 2 * n_steps, 8), np.float32)
        nodes = np.zeros((3 * n_pairs, cells.n_nodes, 4), np.float32)
        c = np.zeros((2, 2 + IMAGES, n_pairs), complex)  # (A or V, direct wave twice and images, pair)
        c[0, :2, cells.level_pair] = table.cA[..., None]
        c[1, :2, cells.level_pair] = table.cV[..., None]
        i, j = np.triu_indices(n_levels)
        cubics = [(table.smooth.reshape(-1, n_steps, 8), np.c_[i * n_levels + j, cells.level_pair[i, j]])]
        for i, j, distance, largest in self._images:
            p = cells.level_pair[i, j]
            factors, rest = table.split(i, j, distance, largest)
            c[:, 2:2 + len(distance), p] = factors.T
            cubics.append((rest[None], np.array([[0, n_pairs + p]])))
        c[1] *= -CHARGE_SCALE**2
        for values, rows in cubics:
            table_form(values, rows, LENGTH, -LENGTH * CHARGE_SCALE**2, smooth, nodes, NODE_STEP * 1e-3 * table.step)
        images = c[:, 2:].transpose(2, 1, 0).astype(np.complex64)  # (pair, image, A or V)
        nodes[2 * n_pairs:, :IMAGES] = np.ascontiguousarray(images).view(np.float32)
        z0 = 1j * omega * MU0 * LENGTH
        form = FrequencyForm(
            centre=cells.arrays.centre,
            level=cells.arrays.level,
            level_pair=cells.level_pair,
            table=smooth,
            nodes=nodes,
            step=np.float32(2e-3 * table.step),  # 1e-3: per sqrt(um), 2: the kernels' table has half steps
            cA=c[0].ravel().astype(np.complex64),
            cV=c[1].ravel().astype(np.complex64),
            pair_dz2=cells.pair_dz2,
            sheet=(np.asarray(sheet, complex) / z0).astype(np.complex64),
            extra=((wall * self.wall_squares + cells.extra.resistance) / z0).astype(np.complex64),
            coupling=np.float32(omega * np.sqrt(EPS0 * MU0) * LENGTH * CHARGE_SCALE))
        return form, z0, cubics

    def _find_images(self, tables):
        """Choose the images that are integrated in closed form, see `GreenTable.split`: for every pair of levels whose
        nearest image is much closer than the largest cell is long. Images further away are smooth enough.

        The distances nearest * IMAGE_RATIO ** k stay close to the nearest image. A thin film of high permittivity has
        its many reflections there, and spreading the images out to the cell size (ratio up to 2.5) left the
        least-squares fit of `GreenTable.split` ill-conditioned: C of a 40 nm film of eps_r 9 in eps_r 4.1 was +16 %, of
        24 nm with eps_r 12 -33 %, now +0.4..+2 %."""
        cells = self.cells
        n_levels = len(cells.arrays.level_z)
        size = np.zeros(n_levels)
        np.maximum.at(size, cells.level, cells.size)
        distances = np.zeros((IMAGES, n_levels, n_levels))
        self._images = []  # (level, level, distances, size of the largest cell)
        all_nearest = [table.nearest_image for table in tables if table.nearest_image is not None]
        for i, j in zip(*np.triu_indices(n_levels)):
            nearest = min((matrix[i, j] for matrix in all_nearest), default=np.inf)
            largest = max(size[i], size[j])
            if nearest < IMAGE_RANGE * largest:
                ratio = IMAGE_RATIO
                distance = nearest * ratio ** np.arange(IMAGES)
                distance = distance[distance < largest]
                distances[:len(distance), i, j] = distances[:len(distance), j, i] = distance
                self._images.append((i, j, distance, largest))
        cells.set_images(distances)

    def plan(self, low, high):
        """Plan the elimination from the GreenTables of the lowest and the highest frequency."""
        cells = self.cells
        self._find_images((low, high))
        self.extra_inductance = self._extra_inductance(low.tube_sections)
        # Witness edges share cells with the box. Their centre-to-centre values would be huge; near_witnesses
        # replaces them, and with a small height difference no digits are lost on the way.
        witness_form = self.form(high)[0]
        witness_form = witness_form._replace(pair_dz2=witness_form.pair_dz2 + WITNESS_DZ2)
        low_form = self.form(low, *self.impedance(low.omega / 2 / np.pi))[0]

        n_cells = cells.n_cells
        arrays = cells.arrays
        # what the boxes share while planning; boxes of one level write to different cells
        state = SimpleNamespace(witness_form=witness_form, low_form=low_form)
        state.anchor = np.arange(n_cells)
        state.chain = np.zeros((n_cells, cells.depth + 3), np.int64)
        state.chain[:, 0] = np.arange(n_cells)
        state.chain_length = np.ones(n_cells, np.int64)
        state.pivot_scale = _largest_admittance(
            cells.n_edges, cells.edge_cells, cells.cell_edges, arrays.level, cells.level_pair,
            arrays.near_ptr, arrays.near_idx, arrays.near_A, arrays.image_entry, arrays.image_A, arrays.gram,
            low_form.cA, low_form.sheet, self.extra_inductance, low_form.extra, cells.inc_ptr, cells.inc_cell,
            cells.inc_value, n_cells)

        self.levels = []
        boxes = self._leaves()
        with ThreadPoolExecutor(self.threads) as pool, one_blas_thread():
            for depth in range(cells.depth + 1):
                state.crossed = self._crossed_cells(depth)
                state.chain_length_before = state.chain_length.copy()
                state.active = None  # unknowns that are left at this level; the root has no outside
                if depth < cells.depth:
                    state.active = (np.concatenate([box.branches for box in boxes]),
                                    np.concatenate([box.charges for box in boxes]))
                list(pool.map(lambda box: self._plan_box(box, state), boxes))
                self.levels.append(boxes)
                boxes = self._parents(boxes)
        self._sort_rests()
        self._finish()
        return self

    # ---------------------------------------------------------------- tree and level data
    def _extra_inductance(self, sections):
        """Inductance matrix of the extra branches / (mu0 LENGTH); lateral sources have none.

        sections: (bottom, top, wavenumber or None) as from Stackup.via_sections. One section with an open top
        takes the closed formula of a rod and its image. Everything else goes through solver.via_impedance; of a wave
        between two planes only its reactance at the lowest frequency is kept (SkeletonSolver._check_vias)."""
        extra = self.cells.extra
        inductance = np.zeros((self.cells.n_extra, self.cells.n_extra))
        vertical = np.nonzero(~extra.lateral)[0]
        if len(vertical):
            z0, z1 = extra.z0[vertical], extra.z1[vertical]
            xy, drill = extra.xy[vertical], extra.drill[vertical]
            if len(sections) == 1 and sections[0][2] is None:
                bottom, top = sections[0][:2]
                ground = bottom if self.image else 0.0  # -inf without a ground plane
                z0, z1 = (np.clip(z, bottom, top) - ground for z in (z0, z1))
                part = rod_inductance(z0, z1, xy, drill / 2, self.image)
            else:
                vias = [SimpleNamespace(xy=p, drill=d) for p, d in zip(xy, drill)]
                part = via_impedance(vias, np.c_[z0, z1], 1.0, sections).imag / MU0
            inductance[np.ix_(vertical, vertical)] = part
        return (inductance / LENGTH).astype(np.float32)

    def _leaves(self):
        """Leaves with all their unknowns. A branch belongs to the leaf of its home cell."""
        cells = self.cells
        leaves = []
        for number in range(len(cells.leaf_start) - 1):
            first, last = int(cells.leaf_start[number]), int(cells.leaf_start[number + 1])
            branches = np.nonzero((cells.home_cell >= first) & (cells.home_cell < last))[0]
            own_cells = np.arange(first, last)
            leaves.append(Box(number, first, last, branches, own_cells, own_cells))
        return leaves

    @staticmethod
    def _parents(boxes):
        """Boxes of the next level: each takes what is left in two neighbours."""
        parents = []
        for number in range(len(boxes) // 2):
            a, b = boxes[2 * number], boxes[2 * number + 1]
            branches = np.r_[a.kept_branches, b.kept_branches]
            potentials = np.r_[a.kept_potentials, b.kept_potentials]
            charges = np.r_[a.kept_charges, b.kept_charges]
            box = Box(number, a.first, b.last, branches, potentials, charges, (a, b))
            a.parent = b.parent = box
            parents.append(box)
        return parents

    def _crossed_cells(self, depth):
        """Cells touched by a branch that belongs to another box of this level: it needs their potential."""
        cells = self.cells
        start = np.r_[cells.leaf_start[:-1:2**depth], cells.leaf_start[-1]]
        branch = np.repeat(np.arange(cells.n_branches), np.diff(cells.inc_ptr))
        cell_box = np.searchsorted(start, cells.inc_cell, side="right")
        home_box = np.searchsorted(start, cells.home_cell, side="right")
        crossed = np.zeros(cells.n_cells, bool)
        crossed[cells.inc_cell[cell_box != home_box[branch]]] = True
        return crossed

    def _cell_list(self, branches, charges):
        """_CellList of some branches and charges; extra branches are ignored."""
        cells = self.cells
        return _CellList(*_touched_cells(branches, charges, cells.n_edges, cells.edge_cells, cells.cell_edges,
                                         cells.arrays.level, len(cells.level_pair), self._scratch.cell_place,
                                         cells.sort_key))

    # ---------------------------------------------------------------- plan of one box
    def _plan_box(self, box, state):
        """The five steps for one box; all boxes of a level run in parallel.

        An unknown of the box is numbered in the order branches, potentials, charges."""
        cells = self.cells
        inside = (cells.first_cell[box.branches] >= box.first) & (cells.last_cell[box.branches] < box.last)
        free = inside & ~self.is_port[box.branches]  # only these branches may be eliminated here
        selection = self._select(box, free, state)
        merges, candidates, stay = self._split_potentials(box, free, state)
        order, n_first = self._elimination_order(box, selection, candidates, stay)
        self._build_lists(box, order, merges, selection.combinations, state)
        rest = self._eliminate_low(box, order, n_first, candidates, stay, state)
        self._store_kept(box, rest)

    def _select(self, box, free, state):
        """Step 1: choose the currents and charges that stay, by their couplings to witnesses outside."""
        cells = self.cells
        n_edges = cells.n_edges
        is_edge = box.branches < n_edges
        edges = np.nonzero(free & is_edge)[0]
        extra = np.nonzero(free & ~is_edge)[0]
        charges = np.arange(len(box.charges))
        if state.active is None:
            return _Selection(edges, extra, charges, np.zeros(0, int), [])
        (far_branches, branch_weight), (far_charges, charge_weight) = self._witnesses(box, state.active)
        is_edge = far_branches < n_edges
        far_edges, edge_weight = far_branches[is_edge], branch_weight[is_edge]
        far_extra, extra_weight = far_branches[~is_edge], branch_weight[~is_edge]

        edge_block, charge_block = self._witness_couplings(
            box.branches[edges], box.charges, far_edges, edge_weight, far_charges, charge_weight,
            state.witness_form)
        extra_block = self.extra_inductance[np.ix_(far_extra - n_edges, box.branches[extra] - n_edges)]
        kept_e, dropped_e, x_e = self._skeleton(edge_block, edges)
        kept_x, dropped_x, x_x = self._skeleton(extra_block * extra_weight[:, None], extra)
        kept_q, dropped_q, x_q = self._skeleton(charge_block, charges)
        combinations = [(kept, dropped, x, are_charges)
                        for kept, dropped, x, are_charges in ((kept_e, dropped_e, x_e, False),
                                                              (kept_x, dropped_x, x_x, False),
                                                              (kept_q, dropped_q, x_q, True))
                        if x is not None and len(kept) and len(dropped)]
        return _Selection(dropped_e, dropped_x, dropped_q, kept_q, combinations)

    def _witnesses(self, box, active):
        """Witnesses among the active branches and charges: ((branches, weights), (charges, weights)).

        In the ring each one is taken, further away with a probability that falls with the distance squared,
        but not below far / (number outside the box). The weight makes up for those left out."""
        cells = self.cells
        low = cells.centre[box.first:box.last].min(0)
        high = cells.centre[box.first:box.last].max(0)
        ring = self.ring * np.hypot(*(high - low))
        rng = np.random.default_rng([box.number, 0])

        def draw(ids, xy, home):
            outside = ids[(home < box.first) | (home >= box.last)]
            x = xy[outside]
            distance = np.hypot(*np.maximum(0, np.maximum(low - x, x - high)).T)
            floor = self.far / max(1, len(outside))
            p = np.minimum(1, np.maximum((ring / np.maximum(distance, ring + 1e-30)) ** 2, floor))
            taken = rng.random(len(outside)) < p
            return outside[taken], (p[taken] ** -0.5).astype(np.float32)

        branches, charges = active
        return (draw(branches, cells.branch_xy, cells.home_cell[branches]),
                draw(charges, cells.centre, charges))

    def _witness_couplings(self, edges, charges, far_edges, edge_weight, far_charges, charge_weight, form):
        """Weighted couplings (witnesses, unknowns) of the currents and of the charges.

        Real parts are above the imaginary parts.
        fill_box computes the first columns of a matrix over the unknowns of the box, then the witnesses."""
        cells = self.cells
        scratch = self._scratch
        n_unknowns = len(edges) + len(charges)
        n = n_unknowns + len(far_edges) + len(far_charges)
        places = np.split(np.arange(n), np.cumsum([len(edges), len(charges), len(far_edges)]))
        edge_place, charge_place, far_edge_place, far_charge_place = places
        rows = self._cell_list(edges, charges)
        cols = self._cell_list(far_edges, far_charges)

        ints = [NO_INTS] * N_INT_SECTIONS
        reals = [NO_REALS] * N_REAL_SECTIONS
        self._centre_lists(ints, reals, _Side(edges, charges, edge_place, charge_place), rows,
                           _Side(far_edges, far_charges, far_edge_place, far_charge_place), cols)
        ints, int_ptr = _pack(ints, np.int32)
        reals, real_ptr = _pack(reals, np.float32)
        scratch.reserve(n * n_unknowns, 2 * len(rows.cells) * len(cols.cells) + 2 * len(cols.cells), 0)
        fill_box(scratch.matrix, n, n_unknowns, NO_REST, NO_REST, ints, int_ptr, reals, real_ptr, *form,
                 False, scratch.pairs, scratch.work)
        near_witnesses(scratch.matrix, n, rows.cells, cols.cells, rows.edge_number, cols.edge_number,
                       edge_place, far_edge_place, _place_or_none(charge_place, rows.charge_number),
                       _place_or_none(far_charge_place, cols.charge_number), cells.arrays,
                       float(cells.thresholds[1]), cells.level_pair, form.table, form.step, form.cA, form.cV,
                       form.pair_dz2, form.sheet)

        first_charge = n_unknowns + len(far_edges)  # row of the first witness charge
        n_edges = len(edges)
        edge_block = scratch.block("edges", 2 * len(far_edges), n_edges)
        charge_block = scratch.block("charges", 2 * len(far_charges), len(charges))
        _weighted_block(scratch.matrix, n, n_unknowns, first_charge, 0, n_edges, edge_weight, edge_block)
        _weighted_block(scratch.matrix, n, first_charge, n, n_edges, n_unknowns, charge_weight, charge_block)
        return edge_block, charge_block

    def _skeleton(self, block, numbers):
        """Split `numbers` (one per column of the block) into kept and dropped ones.

        Third result: X with dropped columns = kept columns times X, None if there is nothing to select."""
        if not len(numbers) or not len(block):
            return np.zeros(0, int), numbers, None
        order, k, x = skeleton(np.asfortranarray(block, float), self.tol)
        return numbers[order[:k]], numbers[order[k:]], x

    def _split_potentials(self, box, free, state):
        """Step 2: join conductor pieces and divide the potentials: candidates for elimination, others.

        Needed further up are the anchor of every piece and all potentials that make up the potential of a
        crossed cell."""
        cells = self.cells
        chain, chain_length = state.chain, state.chain_length
        merges, anchors = _join_pieces(box.branches[free], cells.inc_ptr, cells.inc_cell, state.anchor,
                                       state.crossed, box.first, box.last, chain, chain_length)
        needed = np.zeros(cells.n_cells, bool)
        crossed = np.nonzero(state.crossed[box.first:box.last])[0] + box.first
        for u in range(chain.shape[1]):
            needed[chain[crossed[chain_length[crossed] > u], u]] = True
        needed[anchors] = True
        needed = needed[box.potentials]
        return merges, np.nonzero(~needed)[0], np.nonzero(needed)[0]

    @staticmethod
    def _elimination_order(box, selection, candidates, stay):
        """Step 3: number of the unknown at each place, and how many are eliminated in any case.

        Dropped currents, dropped charges, candidates among the potentials; then what stays."""
        n_branches, n_potentials = len(box.branches), len(box.potentials)
        kept = np.ones(n_branches, bool)
        kept[selection.dropped_edges] = False
        kept[selection.dropped_extra] = False
        order = np.concatenate([
            selection.dropped_edges,
            selection.dropped_extra,
            n_branches + n_potentials + selection.dropped_charges,
            n_branches + candidates,
            np.nonzero(kept)[0],
            n_branches + stay,
            n_branches + n_potentials + selection.kept_charges]).astype(np.int64)
        n_first = len(selection.dropped_edges) + len(selection.dropped_extra) + len(selection.dropped_charges)
        return order, n_first

    def _eliminate_low(self, box, order, n_first, candidates, stay, state):
        """Step 4: eliminate at the lowest frequency to see which potentials have a good pivot.

        Sets the final order in the lists of the box, `n`, `n_out` and `low_rest`; returns the unknowns of the
        rest in their order."""
        scratch = self._scratch
        n = len(order)
        scratch.reserve(n * n, box.pair_work, box.work)
        rest_1, rest_2 = (child.low_rest for child in box.children) if box.children else (NO_REST, NO_REST)
        fill_box(scratch.matrix, n, n, rest_1, rest_2, box.ints, box.int_ptr, box.reals, box.real_ptr,
                 *state.low_form, not box.children, scratch.pairs, scratch.work)
        for child in box.children:
            child.low_rest = None
        eliminate(scratch.matrix[:n * n].reshape(n, n).T, n, n_first)
        m = n - n_first
        rest = np.empty(m * m, np.complex64)
        copy_rest(scratch.matrix, n, n_first, rest)
        rest = rest.reshape(m, m).T

        # the diagonal is now the admittance seen by each potential: the scale grows with it
        diagonal = abs(np.diag(rest))
        first_stay = len(candidates) + np.count_nonzero(order[n_first + len(candidates):] < len(box.branches))
        candidate_cells, stay_cells = box.potentials[candidates], box.potentials[stay]
        scale = state.pivot_scale
        scale[candidate_cells] = np.maximum(scale[candidate_cells], diagonal[:len(candidates)])
        scale[stay_cells] = np.maximum(scale[stay_cells], diagonal[first_stay:first_stay + len(stay)])

        chosen = choose_pivots(rest, m, len(candidates), scale[candidate_cells], PIVOT_MIN).astype(bool)
        new = np.concatenate([np.nonzero(chosen)[0], np.nonzero(~chosen)[0], np.arange(len(candidates), m)])
        self._renumber(box, np.concatenate([np.arange(n_first), n_first + np.argsort(new)]))
        n_chosen = int(chosen.sum())
        box.n_out = n_first + n_chosen
        rest = reordered(rest, new)
        eliminate(rest, m, n_chosen)
        box.low_rest = np.ascontiguousarray(rest[n_chosen:, n_chosen:].T).ravel()
        return order[n_first:][new][n_chosen:]

    @staticmethod
    def _store_kept(box, rest):
        """Step 5: record what is left, sorted by kind. rest: number of the unknown at each of its places."""
        n_branches, n_potentials = len(box.branches), len(box.potentials)
        kind = (rest >= n_branches).astype(int) + (rest >= n_branches + n_potentials)
        box.order = np.argsort(kind, kind="stable")
        box.kept_branches = box.branches[rest[kind == 0]]
        box.kept_potentials = box.potentials[rest[kind == 1] - n_branches]
        box.kept_charges = box.charges[rest[kind == 2] - n_branches - n_potentials]

    # ---------------------------------------------------------------- lists for fill_box
    def _build_lists(self, box, order, merges, combinations, state):
        """All entries of the matrix of the box as flat lists: ints, reals and their section starts."""
        cells = self.cells
        n = len(order)
        place = np.empty(n, np.int64)
        place[order] = np.arange(n)
        branch_place, potential_place, charge_place = np.split(
            place, [len(box.branches), len(box.branches) + len(box.potentials)])
        cell_place = np.full(cells.n_cells, -1, np.int64)  # place of the potential of a cell
        cell_place[box.potentials] = potential_place
        ints = [NO_INTS] * N_INT_SECTIONS
        reals = [NO_REALS] * N_REAL_SECTIONS

        if box.children:  # couplings between the two children; the rests hold those within each of them
            a, b = box.children
            n_b, n_p, n_q = len(a.kept_branches), len(a.kept_potentials), len(a.kept_charges)
            rows = _Side(a.kept_branches, a.kept_charges, branch_place[:n_b], charge_place[:n_q])
            cols = _Side(b.kept_branches, b.kept_charges, branch_place[n_b:], charge_place[n_q:])
            parts = ((CHILD_1, a, rows, potential_place[:n_p]), (CHILD_2, b, cols, potential_place[n_p:]))
            for section, child, side, potentials in parts:
                places = np.empty(len(child.order), np.int64)
                places[child.order] = np.concatenate([side.branch_place, potentials, side.charge_place])
                ints[section] = places
            ints[MERGES] = cell_place[merges]
        else:  # the potentials of a leaf need no merging: its entries are written with the chains already
            rows = cols = _Side(box.branches, box.charges, branch_place, charge_place)
        same = not box.children

        box.pair_work = self._pair_lists(ints, reals, rows, cols, same, n)
        self._extra_lists(ints, reals, rows, cols, same, n)
        self._incidence_lists(ints, reals, box, rows, cols, cell_place, n, state)
        self._combination_lists(ints, reals, combinations, branch_place, charge_place)
        box.ints, box.int_ptr = _pack(ints, np.int32)
        box.reals, box.real_ptr = _pack(reals, np.float32)
        box.n = n
        box.work = max([0] + [(n + len(dropped)) * (len(kept) + len(dropped))
                              for kept, dropped, _, _ in combinations])

    def _centre_lists(self, ints, reals, rows, row_list, cols, col_list):
        """Sections of the couplings between cell centres. The branches of both sides are cell edges."""
        ints[ROW_CELLS] = row_list.cells
        ints[COL_CELLS] = col_list.cells
        ints[LEVEL_RUNS] = col_list.runs
        ints[ROW_EDGES] = rows.branch_place
        ints[ROW_EDGE_CELLS] = row_list.edge_cells
        ints[COL_EDGES] = cols.branch_place
        ints[COL_EDGE_CELLS] = col_list.edge_cells
        ints[ROW_CHARGES] = rows.charge_place
        ints[ROW_CHARGE_CELLS] = row_list.charge_cells
        ints[COL_CHARGES] = cols.charge_place
        ints[COL_CHARGE_CELLS] = col_list.charge_cells
        reals[ROW_MOMENT] = self.cells.edge_moment[rows.branches]
        reals[COL_MOMENT] = self.cells.edge_moment[cols.branches]

    def _pair_lists(self, ints, reals, rows, cols, same, n):
        """Couplings of cell edges and charges: centres and near-pair integrals. Returns box.pair_work."""
        cells = self.cells

        def edges_only(side):
            is_edge = side.branches < cells.n_edges
            return side._replace(branches=side.branches[is_edge], branch_place=side.branch_place[is_edge])

        rows, cols = edges_only(rows), edges_only(cols)
        row_list = self._cell_list(rows.branches, rows.charges)
        col_list = row_list if same else self._cell_list(cols.branches, cols.charges)
        self._centre_lists(ints, reals, rows, row_list, cols, col_list)
        thresholds = tuple(float(x) for x in cells.thresholds)
        lists = near_pairs(
            row_list.cells, col_list.cells, row_list.edge_number, col_list.edge_number, rows.branch_place,
            cols.branch_place, _place_or_none(rows.charge_place, row_list.charge_number),
            _place_or_none(cols.charge_place, col_list.charge_number), same, n, cells.arrays, thresholds,
            cells.level_pair, NODE_STEP, cells.n_nodes)
        (ints[NEAR_ZERO], ints[NEAR_PAIR], ints[NEAR_NODES], ints[NEAR_PTR], ints[NEAR_ENTRY],
         reals[NEAR_WEIGHT], ints[CHARGE_ENTRY], ints[CHARGE_NODE], ints[CHARGE_PTR], reals[CHARGE_STATIC],
         reals[CHARGE_WEIGHT], ints[SHEET_ENTRY], ints[SHEET_LEVEL], reals[SHEET_WEIGHT]) = lists
        return 2 * len(row_list.cells) * len(col_list.cells) + 2 * len(col_list.cells)

    def _extra_lists(self, ints, reals, rows, cols, same, n):
        """Inductances between extra branches, and in a leaf their own resistances."""
        n_edges = self.cells.n_edges
        row = np.nonzero(rows.branches >= n_edges)[0]
        col = np.nonzero(cols.branches >= n_edges)[0]
        if same:
            i, j = np.tril_indices(len(row))
        else:
            i, j = (x.ravel() for x in np.indices((len(row), len(col))))
        ints[EXTRA_ENTRY] = _entry(rows.branch_place[row[i]], cols.branch_place[col[j]], n)
        reals[EXTRA_WEIGHT] = self.extra_inductance[rows.branches[row[i]] - n_edges,
                                                    cols.branches[col[j]] - n_edges]
        if same:
            ints[EXTRA_DIAGONAL] = _entry(rows.branch_place[row], rows.branch_place[row], n)
            ints[EXTRA_NUMBER] = rows.branches[row] - n_edges

    def _incidence_lists(self, ints, reals, box, rows, cols, cell_place, n, state):
        """Entries between branches and potentials, and in a leaf between charges and potentials."""
        cells = self.cells
        incidence = cells.inc_ptr, cells.inc_cell, cells.inc_value
        if box.children:  # branches of one child at cells of the other, with the pieces of the level below
            a, b = box.children
            entries, weights = zip(*(
                _incidence_entries(side.branches, *incidence, other.first, other.last, state.chain,
                                   state.chain_length_before, cell_place, side.branch_place, n)
                for side, other in ((rows, b), (cols, a))))
            ints[INCIDENCE] = np.concatenate(entries)
            reals[INCIDENCE_WEIGHT] = np.concatenate(weights)
            return
        ints[INCIDENCE], reals[INCIDENCE_WEIGHT] = _incidence_entries(
            box.branches, *incidence, box.first, box.last, state.chain, state.chain_length, cell_place,
            rows.branch_place, n)
        length = state.chain_length[box.first:box.last]
        cell = np.repeat(np.arange(len(length)), length)
        link = np.arange(len(cell)) - np.repeat(np.cumsum(length) - length, length)
        potential = cell_place[state.chain[box.first + cell, link]]
        ints[CONTINUITY] = _entry(rows.charge_place[cell], potential, n)
        reals[CONTINUITY_WEIGHT] = np.ones(len(cell), np.float32)
        box.chain_length = length.copy()

    @staticmethod
    def _combination_lists(ints, reals, combinations, branch_place, charge_place):
        """Transformations that decouple dropped unknowns: first place, counts, places of the kept ones, X."""
        heads, places, weights = [], [NO_INTS], [NO_REALS]
        for kept, dropped, x, are_charges in combinations:
            place = charge_place if are_charges else branch_place
            by_place = np.argsort(place[kept])
            assert (np.diff(place[dropped]) == 1).all()  # `condense` takes them as one block
            heads += [place[dropped[0]], len(dropped), len(kept)]
            places.append(place[kept][by_place])
            weights.append(x[by_place].T.ravel())
        ints[CONDENSE] = np.array(heads, np.int32)
        ints[CONDENSE_ROWS] = np.concatenate(places)
        reals[CONDENSE_WEIGHT] = np.concatenate(weights)

    @staticmethod
    def _renumber(box, new_place):
        """Change the places in the lists of the box: new place = new_place[old place]."""
        new_place = new_place.astype(np.int32)
        for section in PLACE_SECTIONS:
            part = box.ints[box.int_ptr[section]:box.int_ptr[section + 1]]
            part[:] = new_place[part]
        for section in ENTRY_SECTIONS:
            _renumber_entries(box.ints[box.int_ptr[section]:box.int_ptr[section + 1]], box.n, new_place)

    # ---------------------------------------------------------------- after the last box
    def _sort_rests(self):
        """From the root down: give the rest of every box the order in which its parent uses it.

        The parent then reads the rest front to back, which keeps the assembly fast."""
        for boxes in self.levels[:0:-1]:
            for box in boxes:
                for section, child in zip((CHILD_1, CHILD_2), box.children):
                    places = box.ints[box.int_ptr[section]:box.int_ptr[section + 1]]
                    by_place = np.argsort(places)
                    new_place = np.arange(child.n)
                    new_place[child.n_out + by_place] = child.n_out + np.arange(len(by_place))
                    self._renumber(child, new_place)
                    places[:] = places[by_place]

    def _finish(self):
        """Ports, numbers of the boxes, sizes and the maps of the leaves."""
        root = self.levels[-1][0]
        root.low_rest = None
        assert not len(root.kept_charges)
        sources = self.cells.n_edges + self.port_branches
        kept_number = np.array([int(np.nonzero(root.kept_branches == s)[0][0]) for s in sources], np.int64)
        self.port_places = root.order[kept_number]
        self.boxes = [box for boxes in self.levels for box in boxes]
        for i, box in enumerate(self.boxes):
            box.id = i
        self.largest = (max(box.n for box in self.boxes), max(box.pair_work for box in self.boxes),
                        max(box.work for box in self.boxes))
        self.sizes = [(len(boxes), max(box.n for box in boxes), max(box.n - box.n_out for box in boxes),
                       sum(len(box.branches) for box in boxes)) for boxes in self.levels]
        for box in self.levels[0]:
            box.leaf_map = self._map_leaf(box)

    def _map_leaf(self, box):
        """(cell edges, extra branches, charges, cells, places): the unknowns of a leaf in the whole mesh.

        The places of the first three are in the sections ROW_EDGES, EXTRA_DIAGONAL (as diagonal entries:
        place = entry % n) and ROW_CHARGES of its lists. The potential of a cell is a sum over its chain: add
        the unknown at places[i] to cells[i] for all i."""
        is_edge = box.branches < self.cells.n_edges
        entries = box.ints[box.int_ptr[CONTINUITY]:box.int_ptr[CONTINUITY + 1]]
        charge_place = box.ints[box.int_ptr[ROW_CHARGES]:box.int_ptr[ROW_CHARGES + 1]]
        charge = np.repeat(np.arange(len(box.charges)), box.chain_length)
        row, col = entries % box.n, entries // box.n  # one of them is the charge, the other the potential
        places = np.where(row == charge_place[charge], col, row)
        return box.branches[is_edge], box.branches[~is_edge], box.charges, box.charges[charge], places
