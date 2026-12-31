"""Pre-corrected FFT operator: far couplings on a regular grid, for large sparse layouts (prototype, decision 43).

In the plane of the board every layered kernel depends on the distance only, so between two metal levels the couplings of
sources on a regular grid are a convolution, done by FFT. Sources are put on ORDER x ORDER grid nodes round their centre by
polynomial interpolation of the kernel at their 3-point-rule points; pairs closer than NEAR grid cells hold (exact - grid) in
a sparse matrix.

Currents are projected per RWG basis, charges per TRIANGLE: Z = j omega mu A + div^T K div / (j omega eps0), with K the
triangle-triangle operator (sparse correction + grid) and div the charge of the RWG and via unknowns. A loop current then has
exactly no charge, whatever the error of K. With the charge corrected per RWG pair, errors of K were amplified by 1/omega
(two GCPW lines: |dS| 5e-4 at 3 GHz, 4e-2 at 0.3 GHz and 400+ iterations). Vias need no dense rows: they act through their
pad charges in div. Frills, apertures, preconditioner and GMRES are HOperator's.

Side walls of thick metal (decision 30) have their halves on two levels: each half is a grid source of its own. Their
vertical currents couple through a sparse matrix, added after the grid part is taken out of the near pairs (decision 45).

Uneven meshes (decision 51): the grid does not follow the longest edge. Triangles larger than its cell are cut up for the
projection, every point with its own stencil, and pairs are near by the distance of their outlines.
"""

import time

import numpy as np
import scipy.fft as sfft
import scipy.sparse as sp
from scipy.spatial import cKDTree

from . import _fast
from .constants import EPS0, MU0
from .hmatrix import HOperator, _Cluster, _dist
from .integrals import TRI3_BARY, TRI3_W
from .nearinterp import NearInterp
from .sheetloss import wall_values

if _fast.ENABLED:
    import numba as nb

    @nb.njit(cache=True)
    def _nodes(t, S, w):
        """Lagrange weights w (S,) at t for nodes 0 .. S-1."""
        for a in range(S):
            w[a] = 1.0
            for b in range(S):
                if a != b:
                    w[a] *= (t - b) / (a - b)

    @nb.njit(parallel=True, cache=True)
    def _spread(ptr, p, w, S, org, box, wptr, out):
        """Node weights of sources whose points have a stencil each. ptr: points of each source; p (P, 2): in grid cells;
        w (P, C). First call with out empty: org, box; then out (sum of box areas, C) by wptr."""
        for k in nb.prange(ptr.size - 1):
            if not out.size:
                for d in range(2):
                    lo, hi = p[ptr[k], d], p[ptr[k], d]
                    for q in range(ptr[k], ptr[k + 1]):
                        lo, hi = min(lo, p[q, d]), max(hi, p[q, d])
                    org[k, d] = int(np.floor(lo)) - (S // 2 - 1)
                    box[k, d] = int(np.floor(hi)) - int(np.floor(lo)) + S
                continue
            wx, wy = np.empty(S), np.empty(S)
            for q in range(ptr[k], ptr[k + 1]):
                ix, iy = int(np.floor(p[q, 0])) - (S // 2 - 1), int(np.floor(p[q, 1])) - (S // 2 - 1)
                _nodes(p[q, 0] - ix, S, wx)
                _nodes(p[q, 1] - iy, S, wy)
                for a in range(S):
                    k0 = wptr[k] + (ix - org[k, 0] + a) * box[k, 1] + iy - org[k, 1]
                    for b in range(S):
                        for c in range(w.shape[1]):
                            out[k0 + b, c] += w[q, c] * wx[a] * wy[b]

    @nb.njit(parallel=True, cache=True)
    def _grid_values(indptr, indices, org, box, wptr, lev, W, T, val):
        """Grid value of every stored pair (i, j) whose second source has the smaller box or the same; the others follow from
        their mirror image. W (sum of box areas, C): node weights; T (nl, nl, nx, 2 ny - 1): kernel by absolute node offset in x and
        by offset + ny - 1 in y."""
        mid = T.shape[3] // 2
        C = W.shape[1]
        size = box[:, 0] * box[:, 1]
        for i in nb.prange(indptr.size - 1):
            p0, p1, li, bx, by = indptr[i], indptr[i + 1], lev[i], box[i, 0], box[i, 1]
            Wi = np.zeros((C, bx, by))
            for a in range(bx):
                for b in range(by):
                    for c in range(C):
                        Wi[c, a, b] = W[wptr[i] + a * by + b, c]
            for lj in range(T.shape[0]):
                x0 = y0 = 1 << 30
                x1 = y1 = -(1 << 30)
                for p in range(p0, p1):
                    j = indices[p]
                    if lev[j] == lj and size[j] <= size[i]:
                        x0, x1 = min(x0, org[j, 0]), max(x1, org[j, 0] + box[j, 0])
                        y0, y1 = min(y0, org[j, 1]), max(y1, org[j, 1] + box[j, 1])
                if x1 < x0:
                    continue
                F = np.zeros((C, x1 - x0, y1 - y0), np.complex128)  # potential of source i on the window of its neighbours
                for c in range(C):
                    for u in range(x1 - x0):
                        f = F[c, u]
                        for a in range(bx):
                            row = T[li, lj, abs(x0 + u - org[i, 0] - a)]
                            for b in range(by):
                                q, k0 = Wi[c, a, b], mid + y0 - org[i, 1] - b
                                if q != 0:
                                    t = row[k0:k0 + f.size]
                                    for v in range(f.size):
                                        f[v] += q * t[v]
                for p in range(p0, p1):
                    j = indices[p]
                    if lev[j] != lj or size[j] > size[i]:
                        continue
                    ox, oy, k = org[j, 0] - x0, org[j, 1] - y0, wptr[j]
                    z = 0j
                    for a in range(box[j, 0]):
                        for b in range(box[j, 1]):
                            for c in range(C):
                                z += W[k, c] * F[c, ox + a, oy + b]
                            k += 1
                    val[p] = z

    @nb.njit(parallel=True, cache=True)
    def _point_values(tri, q, org, box, wptr, lev, W, porg, pw, fn, T):
        """Grid value of the coupling between triangle tri[j] (_Sources data) and both functions of the point source q[j] (nodes
        porg, weights pw (S, S)); T (level, function, nx, ny): kernels by absolute node offset."""
        S = pw.shape[1]
        out = np.zeros((tri.size, 2), np.complex128)
        for j in nb.prange(tri.size):
            t, p = tri[j], q[j]
            k = wptr[t]
            for a in range(box[t, 0]):
                for b in range(box[t, 1]):
                    for c in range(S):
                        dx = abs(org[t, 0] + a - porg[p, 0] - c)
                        for d in range(S):
                            dy = abs(org[t, 1] + b - porg[p, 1] - d)
                            w = W[k, 0] * pw[p, c, d]
                            out[j, 0] += w * T[lev[t], fn[p, 0], dx, dy]
                            out[j, 1] += w * T[lev[t], fn[p, 1], dx, dy]
                    k += 1
        return out

    @nb.njit(parallel=True, cache=True)
    def _take_out(indptr, indices, data, mirror, box, val, scale):
        size = box[:, 0] * box[:, 1]
        for i in nb.prange(indptr.size - 1):
            for p in range(indptr[i], indptr[i + 1]):
                data[p] -= scale * val[p if size[indices[p]] <= size[i] else mirror[p]]


def _lagrange(t, S):
    """Lagrange weights (..., S) at t for nodes 0 .. S-1."""
    out = np.ones(t.shape + (S,))
    for a in range(S):
        for b in range(S):
            if a != b:
                out[..., a] *= (t - b) / (a - b)
    return out


class _Sources:
    """Grid sources: node weights W (sum of box areas, C) on a box (n, 2) of nodes from org (n, 2), and their level."""

    def __init__(self, org, box, W, lev):
        self.org, self.box, self.W, self.lev = org, box, W, lev
        self.wptr = np.r_[0, np.cumsum(box[:, 0] * box[:, 1])]

    def projector(self, shape, nl):
        """Sparse (C * nl * nx * ny, n) matrix: node values of each component."""
        nx, ny = shape
        n = self.wptr[1:] - self.wptr[:-1]
        k = np.repeat(np.arange(n.size), n)
        q = np.arange(self.wptr[-1]) - self.wptr[k]
        a, b = q // self.box[k, 1], q % self.box[k, 1]
        node = (self.org[k, 0] + a) * ny + self.org[k, 1] + b + self.lev[k] * nx * ny
        P = [sp.csr_matrix((w[w != 0], (node[w != 0], k[w != 0])), shape=(nl * nx * ny, n.size)) for w in self.W.T]
        return sp.vstack(P).tocsr()


def _extent(mesh, s0):
    """How much farther than a cell of edge s0 each triangle reaches from its centroid."""
    V = mesh.verts
    d = np.sqrt(((V - np.roll(V, 1, axis=1)) ** 2).sum(-1)).max(1)
    r = np.sqrt(((V - mesh.centroid[:, None]) ** 2).sum(-1)).max(1)
    return d, r * np.maximum(0.0, 1 - s0 / d)


def _load(mesh, s0):
    """(near triangle pairs, grid nodes) of PFFTOperator with cell size s0 (m); heights are ignored, so pairs are an upper bound."""
    h, (_, e), c = PFFTOperator.PITCH * s0, _extent(mesh, s0), mesh.centroid
    k = np.where(e > 0, np.floor(2 * np.log2(np.maximum(e, 1e-12 * s0) / s0)), -999)
    groups = [(cKDTree(c[k == i]), e[k == i].mean()) for i in np.unique(k)]
    pairs = sum(int(a.count_neighbors(b, PFFTOperator.NEAR * h + x + y)) for a, x in groups for b, y in groups)
    size = mesh.verts.max((0, 1)) - mesh.verts.min((0, 1))
    return pairs, np.prod(size / h + 2 * PFFTOperator.ORDER) * len(mesh.layer_names)


def cell_size(mesh):
    """Cell size (m) that makes PFFTOperator fastest: a small one has few near pairs but many grid nodes. Between the longest
    and the median edge; on an even mesh the longest edge."""
    d = _extent(mesh, 1.0)[0]
    top, low = d.max(), np.median(d)
    best = None
    for s in top * 0.8 ** np.arange(int(np.log(top / low) / np.log(1.25)) + 1):
        pairs, nodes = _load(mesh, s)
        cost = PFFTOperator.T_PAIR * pairs + PFFTOperator.T_NODE * nodes
        if best is None or cost < 0.95 * best[0]:  # the larger cell when it makes no difference: it is more accurate
            best = cost, s
    return best[1]


def near_share(mesh):
    """Share of all triangle pairs that PFFTOperator integrates exactly and stores."""
    return min(1.0, _load(mesh, cell_size(mesh))[0] / len(mesh.centroid) ** 2)


class PFFTOperator(HOperator):
    """HOperator with the far couplings on a grid of `pitch` (m; default PITCH x cell_size). Triangles larger
    than that cell are cut up for the grid."""

    ORDER = 6   # nodes per axis and source (4: |dS| 4e-4 at 1 GHz, 4e-2 at 0.1 GHz; 6: 3e-5, 3e-3: as good as the H-matrix)
    NEAR = 7.0  # pairs closer than this many grid cells are integrated exactly
    PITCH = 0.4
    T_PAIR, T_NODE = 3.3e-6, 0.2e-3  # s per frequency and near pair / grid node (8 threads), for cell_size
    split_charge = True
    NAME = "FFT"

    def __init__(self, solver, pitch=None, order=None, near=None, leaf=24, workers=8, **kw):
        if not _fast.ENABLED:
            raise NotImplementedError("the pre-corrected FFT operator needs numba")
        if not self.PREC_CHARGE:
            raise ValueError("the pre-corrected FFT operator needs PREC_CHARGE")
        self.S, m = order or self.ORDER, solver.mesh
        self.h, self.workers = float(pitch or self.PITCH * cell_size(m)), workers
        self.rnear = (near or self.NEAR) * self.h
        self.cell = self.h / self.PITCH
        self.tsize, self.ext = _extent(m, self.cell)
        # every near triangle pair must belong to a near leaf pair, and those are found by edge midpoints
        z = solver.zl
        mid, c = np.c_[m.edge_mid, z[m.edge_layer]], np.c_[m.centroid, z[m.tri_layer]]
        self.reach = np.max([np.linalg.norm(mid - c[t], axis=1) + self.ext[t] for t in (m.tp, m.tm)], axis=0)
        super().__init__(solver, leaf=leaf, **kw)
        # The walls' vertical part reaches farther than the near pairs (WALL_CUTOFF), so it must not enter `near`,
        # whose every entry gets the grid value subtracted.
        self.walls, self.geom.walls = self.geom.walls, None
        self._grid_setup()
        self.near_interp = NearInterp(self)

    def _root(self, pos, leaf, nodes):
        """One tree per size class, so that a large triangle does not make a cluster of small ones near to everything."""
        reach, rnear = self.reach, self.rnear  # a recursive function must not refer to self: it would keep the operator (decision 63)

        def tree(idx):
            c = _Cluster(idx, pos, reach)
            c.id = len(nodes)
            nodes.append(c)
            if idx.size > leaf or (idx.size > 1 and c.diam > rnear + 2 * c.smax):
                order = idx[np.argsort(pos[idx, int(np.argmax(c.hi - c.lo))], kind="stable")]
                c.children = [tree(order[:idx.size // 2]), tree(order[idx.size // 2:])]
            return c
        k = np.maximum(0, np.ceil(np.log2(self.reach / self.cell))).astype(int)
        parts = [np.nonzero(k == i)[0] for i in np.unique(k)]
        if len(parts) == 1:
            return tree(parts[0])
        top = _Cluster(np.arange(self.nb), pos, self.reach)
        top.id = len(nodes)
        nodes.append(top)
        top.children = [tree(p) for p in parts]
        return top

    def _split(self, root, eta, far, near):
        """All leaf pairs that may hold a near triangle pair are near; nothing goes to low-rank blocks."""
        rnear = self.rnear

        def walk(a, b):
            if _dist(a, b) > rnear + a.smax + b.smax:
                return
            if not a.children and not b.children:
                near.append((a, b))
            elif a.children and (not b.children or (a.diam, a.id) > (b.diam, b.id)):
                for c in a.children:
                    walk(c, b)
            else:
                for c in b.children:
                    walk(a, c)
        walk(root, root)

    def _pad_setup(self, near_factor, far_factor, block):
        self.pad_chunks = []

    def _near_pairs(self):
        """Triangle pairs (both ways, and each with itself) whose outlines may come closer than the near range."""
        m, e = self.solver.mesh, self.ext
        c = np.c_[m.centroid, self.solver.zl[m.tri_layer]]  # with height, as the leaf pairs: levels far apart are not near
        small, big = np.nonzero(e == 0)[0], np.nonzero(e)[0]
        ij = small[cKDTree(c[small]).query_pairs(self.rnear, output_type="ndarray")]
        i, j = [ij[:, 0]], [ij[:, 1]]
        if big.size:
            t = cKDTree(c)
            for q in np.array_split(big, max(1, big.size // 2000)):
                hit = t.query_ball_point(c[q], self.rnear + e[q] + e.max(), workers=self.workers)
                a, b = np.repeat(q, [len(x) for x in hit]), np.concatenate(hit).astype(np.int64)
                ok = (np.linalg.norm(c[a] - c[b], axis=1) <= self.rnear + e[a] + e[b]) & ((e[b] == 0) | (a < b))
                i.append(a[ok])
                j.append(b[ok])
        i, j, k = np.concatenate(i), np.concatenate(j), np.arange(len(c))
        return np.r_[i, j, k], np.r_[j, i, k]

    def _charge_setup(self):
        super()._charge_setup()  # pairs the preconditioner keeps
        ptr, ind = self._K
        nt = self.geom.nt
        keep = sp.csr_matrix((np.ones(ind.size), ind, ptr), shape=(nt, nt))
        i, j = self._near_pairs()
        K = sp.csr_matrix((np.ones(i.size), (i, j)), shape=(nt, nt))
        K.sort_indices()
        self._set_pattern(K)
        hit = np.zeros(K.nnz, bool)
        for w in self._where:
            for _, _, k in w:
                hit[k] = True
        if not hit.all():
            raise RuntimeError(f"FFT operator: {np.sum(~hit)} near triangle pairs are not integrated")
        idx = sp.csr_matrix((np.arange(1.0, K.nnz + 1), K.indices, K.indptr), shape=(nt, nt))
        sub = idx.multiply(keep > 0).tocsr()
        self._keep = np.zeros(K.nnz, bool)
        self._keep[sub.data.astype(np.int64) - 1] = True

    # ---------------------------------------------------------------- grid
    def _sources(self, tris, lev, weight, C):
        """_Sources of the triangle sets tris (n, k). weight(i, column, P (len(i), Q, 2)) -> (len(i), Q, C): density of
        the sources i at points of triangle tris[i, column]. Sources of small triangles have one stencil round their centre;
        larger ones are cut into n x n triangles with a stencil per point."""
        m, S, (n, k) = self.solver.mesh, self.S, tris.shape
        cut = np.maximum(1, np.ceil(self.tsize / self.cell * (1 - 1e-9))).astype(int)[tris]
        org, box = np.zeros((n, 2), np.int64), np.full((n, 2), S, np.int64)
        one = cut.max(1) == 1

        def points(i, col, q):
            """3-point rule on the q x q parts of triangle tris[i, col]: points and densities x weights."""
            a, b = np.meshgrid(np.arange(q), np.arange(q), indexing="ij")
            up, dn = a + b < q, a + b < q - 1
            L = np.stack([a, b], -1)
            bary = np.concatenate([(L[up][:, None] + TRI3_BARY[None, :, 1:]).reshape(-1, 2),
                                   (L[dn][:, None] + 1 - TRI3_BARY[None, :, 1:]).reshape(-1, 2)]) / q
            V = m.verts[tris[i, col]]
            P = V[:, None, 0] + bary[:, 0, None] * (V[:, None, 1] - V[:, None, 0]) + bary[:, 1, None] * (V[:, None, 2] - V[:, None, 0])
            w = np.tile(TRI3_W, q * q) / q**2
            return P, weight(i, col, P) * (w * m.area[tris[i, col]][:, None])[..., None]
        i1 = np.nonzero(one)[0]
        parts = [points(i1, c, 1) for c in range(k)]
        P, w = np.concatenate([x[0] for x in parts], 1), np.concatenate([x[1] for x in parts], 1)
        cen = np.mean([m.centroid[tris[i1, c]] for c in range(k)], axis=0)
        t = (cen - self.o) / self.h
        org[i1] = np.floor(t).astype(np.int64) - (S // 2 - 1) if S % 2 == 0 else np.rint(t).astype(np.int64) - S // 2
        p = (P - self.o) / self.h - org[i1][:, None]
        W1 = np.einsum("bkc,bkx,bky->bxyc", w, _lagrange(p[..., 0], S), _lagrange(p[..., 1], S), optimize=True).reshape(-1, C)
        i2 = np.nonzero(~one)[0]
        if i2.size:
            src, pp, ww = [], [], []
            for c in range(k):
                for q in np.unique(cut[i2, c]):
                    i = np.nonzero(cut[i2, c] == q)[0]
                    P, w = points(i2[i], c, q)
                    src.append(np.repeat(i, P.shape[1]))
                    pp.append(P.reshape(-1, 2))
                    ww.append(w.reshape(-1, C))
            src = np.concatenate(src)
            order = np.argsort(src, kind="stable")
            ptr = np.r_[0, np.cumsum(np.bincount(src, minlength=i2.size))]
            pp, ww = (np.concatenate(pp)[order] - self.o) / self.h, np.concatenate(ww)[order]
            o2, b2 = np.zeros((2, i2.size, 2), np.int64)
            _spread(ptr, pp, ww, S, o2, b2, ptr, np.empty((0, C)))
            wptr = np.r_[0, np.cumsum(b2[:, 0] * b2[:, 1])]
            W2 = np.zeros((wptr[-1], C))
            _spread(ptr, pp, ww, S, o2, b2, wptr, W2)
            org[i2], box[i2] = o2, b2
            size = box[:, 0] * box[:, 1]
            isbig = np.repeat(~one, size)
            W = np.empty((isbig.size, C))
            W[~isbig], W[isbig] = W1, W2
        else:
            W = W1
        return _Sources(org, box, W, np.asarray(lev, np.int64))

    def _grid_setup(self):
        m, g, S = self.solver.mesh, self.geom, self.S
        self.nl = len(m.layer_names)
        lo, hi = m.verts.min((0, 1)), m.verts.max((0, 1))
        if self.wave is not None:  # vias between planes may stand beside all copper
            lo, hi = np.minimum(lo, self.wave.xy.min(0)), np.maximum(hi, self.wave.xy.max(0))
        self.o = lo - S * self.h
        self.shape = tuple(int(k) for k in np.floor((hi - self.o) / self.h) + S + 1)
        self.tlev = np.asarray(m.tri_layer, np.int64)
        # current sources: every basis; of a side wall the half on its first level, the other halves follow as extras
        w, nb = np.nonzero(self.wall)[0], self.nb
        tris, opp = np.stack([m.tp, m.tm], 1), np.stack([m.vp, m.vm], 1)
        tris = np.r_[tris, tris[w]]
        cA = np.take_along_axis(g.cA[tris[:nb]], opp[..., None], 2)[..., 0].copy()
        cA, opp = np.r_[cA, cA[w]], np.r_[opp, opp[w]]
        cA[w, 1] = cA[nb:, 0] = 0

        def current(i, c, P):
            return cA[i, c][:, None, None] * (P - m.verts[tris[i, c], opp[i, c]][:, None])
        self.A = self._sources(tris, np.r_[self.hlayer[:, 0], self.hlayer[w, 1]], current, 2)
        self.PA = self.A.projector(self.shape, self.nl)
        self.Rw = None
        if w.size:
            self.Rw = sp.csr_matrix((np.ones(nb + w.size), (np.arange(nb + w.size), np.r_[np.arange(nb), w])))
            self.PA = (self.PA @ self.Rw).tocsr()
        self.V = self._sources(np.arange(g.nt)[:, None], self.tlev, lambda i, c, P: np.ones(P.shape[:2] + (1,)), 1)
        self.PV = self.V.projector(self.shape, self.nl)
        self.nk = self.nl  # planes of the charge grid: metal levels, then the via functions' kernels
        if self.wave is not None:
            self._wave_setup()
        self.PAT, self.PVT, self.divT = self.PA.T.tocsr(), self.PV.T.tocsr(), self.div.T.tocsr()
        self.fshape = tuple(sfft.next_fast_len(2 * k - 1) for k in self.shape)

    def _wave_setup(self):
        """Full-wave via functions as further `charges` of the grid: each is a point source on planes of its own (one per
        section, span and local function), seen at the metal levels through the D kernels of viawave.py."""
        w, m, S, (nx, ny), nt, nv = self.wave, self.solver.mesh, self.S, self.shape, self.geom.nt, self.geom.nv
        t = (w.xy - self.o) / self.h
        org = np.floor(t).astype(np.int64) - (S // 2 - 1)
        L = [_lagrange(t[:, d] - org[:, d], S) for d in (0, 1)]
        self.vorg, self.vw = org, L[0][:, :, None] * L[1][:, None, :]
        col = -np.ones(nv, int)  # column of a segment's linear function
        col[self.lin] = nv + np.arange(self.lin.size)
        node = ((org[:, :1, None] + np.arange(S)[None, :, None]) * ny + org[:, 1:, None] + np.arange(S)[None, None, :]).reshape(nv, -1)
        W = self.vw.reshape(nv, -1)
        tree = cKDTree(m.centroid)
        big = [tree] if not self.ext.any() else [cKDTree(m.centroid[self.ext == 0]), cKDTree(m.centroid[self.ext > 0])]
        idx = [np.arange(nt)] if len(big) == 1 else [np.nonzero(self.ext == 0)[0], np.nonzero(self.ext > 0)[0]]
        self.planes, self.vpairs, r, c, v, n = [], {}, [], [], [], 0
        for s, (spans, rows) in w.pieces.items():
            lev = [x for _, x in w.section_levels(s)]
            if not lev:
                continue
            seg, fn, co = w.piece_data(s)
            self.planes.append((s, n, 2 * len(spans)))
            for a, (cols, cf) in enumerate(((seg, np.ones(seg.size)), (col[seg], co[:, 0]), (col[seg], co[:, 1]))):
                ok = np.nonzero(cols >= 0)[0]
                f = fn[ok, 1 if a == 2 else 0]
                r.append((node[seg[ok]] + (n + f)[:, None] * nx * ny).ravel())
                c.append(np.repeat(cols[ok], S * S))
                v.append((W[seg[ok]] * cf[ok, None]).ravel())
            n += 2 * len(spans)
            # pairs of a triangle and a piece that are integrated exactly
            T, Q = [], []
            for tr, ix in zip(big, idx):
                hit = tr.query_ball_point(w.xy[seg], self.rnear + self.ext[ix].max())
                Q.append(np.repeat(np.arange(seg.size), [len(x) for x in hit]))
                T.append(ix[np.concatenate(hit).astype(np.int64)])
            T, Q = np.concatenate(T), np.concatenate(Q)
            ok = (np.hypot(*(m.centroid[T] - w.xy[seg[Q]]).T) <= self.rnear + self.ext[T]) & np.isin(m.tri_layer[T], lev)
            self.vpairs[s] = T[ok], Q[ok]
        nve = self.nv
        r, c, v = (np.concatenate([np.zeros(0, t)] + q) for q, t in ((r, np.int64), (c, np.int64), (v, float)))  # no pieces: vias between planes only
        PW = sp.csr_matrix((v, (r, c)), shape=(n * nx * ny, nve))
        self.nk = self.nl + n
        self.PV = sp.block_diag([self.PV, PW], format="csr")
        self.div = sp.vstack([self.div, sp.hstack([sp.csr_matrix((nve, self.nb)), sp.identity(nve)])]).tocsr()

    def _wave_blocks(self, greens, IVpad, zs):
        KK = self.wave.kernels(greens.freq)
        nv = self.geom.nv
        return np.zeros((2 * nv, self.nb), complex), self.wave.own(greens, KK, zs)

    def _wave_near(self, TV):
        """Near pairs of triangles and via functions: (exact - grid, exact) (nt, nve)."""
        w, nv, V = self.wave, self.geom.nv, self.V
        col = -np.ones(nv, int)
        col[self.lin] = nv + np.arange(self.lin.size)
        r, c, d, e = [], [], [], []
        for s, n, nf in self.planes:
            tri, q = self.vpairs[s]
            seg, fn, co = w.piece_data(s)
            x = w.local_fields(s, tri, q)
            y = x - _point_values(tri, q, V.org, V.box, V.wptr, V.lev, V.W, self.vorg[seg], self.vw[seg], fn,
                                  np.ascontiguousarray(TV[:self.nl, self.nl + n:self.nl + n + nf]))
            k = col[seg[q]]
            ok = k >= 0
            r += [tri, tri[ok]]
            c += [seg[q], k[ok]]
            for out, z in ((d, y), (e, x)):
                out += [z[:, 0], (co[q, 0] * z[:, 0] + co[q, 1] * z[:, 1])[ok]]
        ij, sh = (np.concatenate(r), np.concatenate(c)), (self.geom.nt, self.nv)
        return tuple(sp.csr_matrix((np.concatenate(x), ij), shape=sh) for x in (d, e))

    @staticmethod
    def _correct(M, src, T, scale):
        """M -= scale * grid value, pair by pair (M csr with a symmetric pattern)."""
        ptr, ind = M.indptr.astype(np.int64), M.indices.astype(np.int64)
        n = M.shape[0]
        t = sp.csr_matrix((np.arange(1, M.nnz + 1), ind, ptr), shape=(n, n)).T.tocsr()
        assert np.array_equal(t.indices, ind)
        val = np.zeros(M.nnz, complex)
        T = np.concatenate([T[..., :0:-1], T], axis=-1)
        _grid_values(ptr, ind, src.org, src.box, src.wptr, src.lev, src.W, T, val)
        _take_out(ptr, ind, M.data, t.data - 1, src.box, val, scale)

    def _charge_done(self, K, inv_jwe):
        self.Kc = K.tocsr()
        ptr, ind = self._K
        assert self.Kc.nnz == ind.size
        self.Kc.sort_indices()
        self._Kp = sp.csr_matrix((np.where(self._keep, self.Kc.data, 0), ind, ptr), shape=K.shape)
        if self.wave is None:  # else after _wave_near
            super()._charge_done(self._Kp, inv_jwe)

    def _wall_matrix(self, omega, zs):
        """Vertical-current part of the side walls, as in HOperator.assemble."""
        W, n = self.walls, self.nb
        M = sp.csr_matrix((1j * omega * W["L"], (W["rows"], W["cols"])), shape=(n, n))
        if np.any(zs):
            z = wall_values(zs, W["idx"]) * W["hl"]
            M = M + sp.csr_matrix((z, (W["idx"], W["idx"])), shape=(n, n))
        return (0.5 * (M + M.T)).tocsr()

    def _wall_pairs(self, near):
        """Near pairs with an extra wall half on either side, as a zero matrix over the grid sources."""
        R, nb = self.Rw, self.nb
        P = sp.csr_matrix((np.ones(near.nnz, np.float32), near.indices, near.indptr), shape=near.shape)
        top = P @ R[nb:].T  # basis x extra half
        low = R[nb:] @ P
        E = sp.bmat([[None, top], [low, low @ R[nb:].T]], format="csr").astype(complex)
        E.data[:] = 0
        E.sort_indices()
        return E

    def assemble(self, greens, zs=0.0, zs_via=None):
        super().assemble(greens, zs, zs_via)  # near: exact magnetic part; Kc: exact charge part
        t0 = time.time()
        omega, (nx, ny), nl = greens.omega, self.shape, self.nl
        jwmu, self.inv_jwe = 1j * omega * MU0, 1 / (1j * omega * EPS0)
        r = self.h * np.hypot(np.arange(nx)[:, None], np.arange(ny)[None, :])
        r[0, 0] = 0.5 * self.h  # any finite value: these pairs are all corrected
        r = np.minimum(r, self.solver.rho_max)
        TA, TV = np.zeros((2, nl, nl, nx, ny), complex)
        for i in range(nl):
            for j in range(nl):
                pr = greens.pair(i, j)
                if not getattr(pr, "zero", False):
                    TA[i, j], TV[i, j] = pr.gA(r), pr.gV(r)
        if self.wave is not None:
            nk = self.nk
            TV = np.pad(TV, ((0, nk - nl), (0, nk - nl), (0, 0), (0, 0)))
            for s, n, nf in self.planes:
                for i, lev in self.wave.section_levels(s):
                    for f in range(nf):
                        TV[lev, nl + n + f] = TV[nl + n + f, lev] = self.wave.secs[s].D(f, i, r)
        fx, fy = self.fshape

        def spec(T):
            c = np.zeros(T.shape[:2] + (fx, fy), complex)
            ix, iy = np.r_[0:nx, fx - nx + 1:fx], np.r_[0:ny, fy - ny + 1:fy]
            jx, jy = np.r_[0:nx, nx - 1:0:-1], np.r_[0:ny, ny - 1:0:-1]
            c[:, :, ix[:, None], iy[None, :]] = T[:, :, jx[:, None], jy[None, :]]
            return sfft.fft2(c, workers=self.workers)
        self.GA, self.GV = jwmu * spec(TA), spec(TV)
        Zw = None if self.walls is None else self._wall_matrix(omega, zs)
        self.near_full = self.near.copy() if Zw is None else self.near + Zw  # for the preconditioner
        self.near.sort_indices()
        self._correct(self.near, self.A, TA, jwmu)
        self._correct(self.Kc, self.V, TV[:nl, :nl], 1 + 0j)
        if self.wave is not None:
            D, E = self._wave_near(TV)
            keep = self._via_kept()[E.nonzero()]
            i, j = E.nonzero()
            E = sp.csr_matrix((np.asarray(E[i, j]).ravel()[keep], (i[keep], j[keep])), shape=E.shape)
            HOperator._charge_done(self, sp.bmat([[self._Kp, E], [E.T, None]], format="csr"), self.inv_jwe)
            self.Kc = sp.bmat([[self.Kc, D], [D.T, None]], format="csr")
        if Zw is not None:
            E = self._wall_pairs(self.near)
            self._correct(E, self.A, TA, jwmu)
        if Zw is not None:
            self.near = (self.near + self.Rw.T @ E @ self.Rw + Zw).tocsr()
        self.Zxb = sp.csr_matrix(self.Zxb)
        self.stats.update(t_far=time.time() - t0, far_entries=self.GA.size + self.GV.size + self.Kc.nnz)
        return self

    def _preconditioner(self):
        if self._prec is None:
            (near, Zxb), (self.near, self.Zxb) = (self.near, self.Zxb), (self.near_full, self.Zxb.toarray())
            self._Qvv = 0.0
            try:
                super()._preconditioner()
            finally:
                self.near, self.Zxb = near, Zxb
                self.near_full = None
        return self._prec

    def _grid(self, P, PT, G, x):
        """PT G P x, x (n,) or (n, k): the grid part of a product."""
        nl, (nx, ny) = len(G), self.shape
        k = x.shape[1:]
        f = np.ascontiguousarray((P @ x).T).reshape(-1, nl, nx, ny)
        f = sfft.fft2(f, s=self.fshape, workers=self.workers)
        f = f * G[0, 0] if nl == 1 else np.einsum("ijxy,cjxy->cixy", G, f)
        f = sfft.ifft2(f, workers=self.workers, overwrite_x=True)[..., :nx, :ny]
        return PT @ f.reshape(k + (-1,)).T

    def matvec(self, x):
        y = super().matvec(x)  # magnetic correction, vias' own impedance, frills, apertures
        y[:self.nb] += self._grid(self.PA, self.PAT, self.GA, x[:self.nb])
        n = self.div.shape[1]
        q = self.div @ x[:n]
        y[:n] += self.inv_jwe * (self.divT @ (_fast.csr_dot(self.Kc, q) + self._grid(self.PV, self.PVT, self.GV, q)))
        return y
