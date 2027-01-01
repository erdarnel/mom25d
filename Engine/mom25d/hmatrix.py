"""Hierarchical-matrix (H-matrix) operator and iterative solve for large models.

The dense solver stores Z (16 N^2 bytes) and factors it in O(N^3); beyond
~10^4 unknowns that is the limit. Here Z is never formed:

- the RWG unknowns are grouped in a cluster tree (bisection of their edge
  midpoints along the largest extent, `leaf` unknowns per leaf);
- cluster pairs that are well separated (max diameter <= eta * distance)
  are "far": their block is a low-rank product U V^T, built by adaptive
  cross approximation (ACA, partial pivoting) from a few rows / columns of
  entries evaluated with a 3-point rule on the full layered kernels, then
  recompressed (QR + SVD) to the tolerance; each unordered pair once (Z is
  symmetric);
- the other (leaf) pairs are "near": computed exactly by the same tiered
  integration as the dense `assemble` (singularity extraction, 7 / 3 / 1
  point rules), restricted to the neighbouring leaves, and stored as one
  sparse matrix;
- via and antipad unknowns (few) stay dense, computed exactly.

Solve: GMRES preconditioned by a sparse LU of the strongest near couplings
(all right-hand sides, incl. lumped gaps). Dropping whole matrix entries
gives charge-free (loop) currents a spurious charge term ~ 1/omega and
hundreds of iterations at low frequency; the charge part is therefore
truncated by triangle pairs, div^T K div, which keeps loops free of charge
(decision 43). Memory and fill time grow roughly
as N log N.
"""

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import _fast
from .backref import BackRef
from .constants import C0, EPS0, MU0
from .integrals import TRI3_BARY, TRI3_W, TRI7_W, potential_integrals, quad_points
from .sheetloss import gram_loss, wall_values

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # BLAS keeps its threads
    from contextlib import nullcontext

    def threadpool_limits(*_):
        return nullcontext()


class _Cluster:
    __slots__ = ("idx", "lo", "hi", "children", "id", "smax")

    def __init__(self, idx, pos, size):
        self.idx = idx
        self.lo, self.hi = pos[idx].min(0), pos[idx].max(0)
        self.smax = float(size[idx].max())  # largest triangle of its unknowns
        self.children = []

    @property
    def diam(self):
        return float(np.linalg.norm(self.hi - self.lo))


def _tree(idx, pos, size, leaf, out):
    c = _Cluster(idx, pos, size)
    c.id = len(out)
    out.append(c)
    if idx.size > leaf:
        ax = int(np.argmax(c.hi - c.lo))
        order = idx[np.argsort(pos[idx, ax], kind="stable")]
        h = order.size // 2
        c.children = [_tree(order[:h], pos, size, leaf, out), _tree(order[h:], pos, size, leaf, out)]
    return c


ADM_SIZES = 5.0  # far blocks must also be this many triangle sizes apart


def _dist(a, b):
    gap = np.maximum(0.0, np.maximum(a.lo - b.hi, b.lo - a.hi))
    return float(np.linalg.norm(gap))


def _partition(a, b, eta, far, near):
    """Block partition of (a, b). Symmetric by construction: which cluster
    gets split depends on the pair, not on its order (ties in diameter --
    common on regular grid meshes -- are broken by cluster id), so (a, b)
    and (b, a) produce mirrored blocks. An asymmetric partition covered
    parts of Z twice when far blocks are applied with their transpose."""
    d = _dist(a, b)
    # well separated, and far enough from the triangles' own size for the
    # far-field quadrature (on long thin cells a cluster's diameter alone
    # admitted pairs 2 cell lengths apart: 2e-3 error in S)
    if max(a.diam, b.diam) <= eta * d and d >= ADM_SIZES * max(a.smax, b.smax):
        far.append((a, b))
    elif not a.children and not b.children:
        near.append((a, b))
    elif a.children and (not b.children or (a.diam, a.id) > (b.diam, b.id)):
        for c in a.children:
            _partition(c, b, eta, far, near)
    else:
        for c in b.children:
            _partition(a, c, eta, far, near)


def _aca(row, col, m, n, tol, kmax):
    """Adaptive cross approximation with partial pivoting: block ~ U V^T.
    row(i) / col(j) return the exact i-th row / j-th column. Returns (U, V)
    or None if the rank would exceed kmax."""
    U = np.zeros((m, kmax), complex)
    V = np.zeros((n, kmax), complex)
    k = 0
    used_r, used_c = np.zeros(m, bool), np.zeros(n, bool)
    i, norm2 = 0, 0.0
    for _ in range(kmax):
        r = row(i) - V[:, :k] @ U[i, :k]
        used_r[i] = True
        rr = np.where(used_c, 0.0, np.abs(r))
        j = int(np.argmax(rr))
        if rr[j] == 0.0:
            free = np.nonzero(~used_r)[0]
            if not free.size:
                break
            i = int(free[0])
            continue
        v = r / r[j]
        c = col(j) - U[:, :k] @ V[j, :k]
        used_c[j] = True
        nu, nv = np.linalg.norm(c), np.linalg.norm(v)
        if k:
            norm2 += 2 * np.abs((c.conj() @ U[:, :k]) * (v.conj() @ V[:, :k])).sum()  # |vdot(u, c) vdot(v', v)|
        norm2 += (nu * nv) ** 2
        U[:, k], V[:, k] = c, v
        k += 1
        if nu * nv <= tol * np.sqrt(norm2):
            break
        cc = np.where(used_r, 0.0, np.abs(c))
        i = int(np.argmax(cc))
        if cc[i] == 0.0:
            break
    else:
        return None
    if not k:
        return np.zeros((m, 0), complex), np.zeros((n, 0), complex)
    return _recompress(U[:, :k], V[:, :k], tol)


def _recompress(U, V, tol):
    qu, ru = np.linalg.qr(U)
    qv, rv = np.linalg.qr(V)
    w, s, xh = np.linalg.svd(ru @ rv.T)
    k = max(1, int(np.sum(s > tol * s[0]))) if s.size and s[0] > 0 else 0
    return qu @ (w[:, :k] * s[:k]), qv @ xh[:k].T


def _sparse_factor(P):
    """(solve, kind) of the sparse preconditioner matrix P."""
    P = P.tocsc()
    try:
        # complex symmetric pattern: minimum degree without pivoting has 3x less fill than COLAMD with
        # pivoting and is ~5x faster; checked with one solve
        with threadpool_limits(1, "blas"):  # its blocks are small: threads do not help, and beside other jobs they waited
            # for each other (5 -> 40 s with three jobs at a time)
            lu = spla.splu(P, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        v = np.random.default_rng(0).standard_normal(P.shape[0]).astype(complex)
        # 1e-3: good enough for GMRES, which checks the solution. With 1e-6 stitched boards took the slow way below 0.3 GHz (2 -> 14 s)
        if np.linalg.norm(P @ lu.solve(v) - v) < 1e-3 * np.linalg.norm(v):
            return lu.solve, "sparse LU"
    except (MemoryError, RuntimeError):
        pass
    try:
        return spla.splu(P, permc_spec="COLAMD").solve, "sparse LU (pivoted)"
    except (MemoryError, RuntimeError):
        return spla.spilu(P, drop_tol=1e-5, fill_factor=20).solve, "ILU"


def _threads():
    if _fast.ENABLED:
        import numba

        return numba.get_num_threads()
    return min(8, os.cpu_count() or 1)


class _Bordered:
    """Inverse of [[A, X^T], [X, D]] with sparse A and dense D (the plane openings' couplings): sparse LU of A and dense LU of
    D - X A^-1 X^T. A sparse LU of the whole matrix works through D on one thread, several times slower."""

    CHUNK = 64  # right-hand sides of A at a time

    def __init__(self, A, X, D):
        self.n, self.X = A.shape[0], X.tocsr()
        self.A, self.kind = _sparse_factor(A)
        S = D
        J = np.unique(self.X.indices)  # unknowns of A that couple to the border
        XJ = self.X[:, J]
        if XJ.nnz > 0.2 * XJ.shape[0] * J.size:  # mostly filled: dense, for BLAS
            XJ = XJ.toarray()
        by_border = J.size >= len(D)  # solve for A^-1 X^T, else for (A^-1)[J, J]
        G = None if by_border else np.empty((J.size, J.size), complex)

        def columns(k):
            if by_border:
                b = self.X[k:k + self.CHUNK].T.toarray().astype(complex)
                S[:, k:k + b.shape[1]] -= XJ @ self.A(b)[J]
            else:
                j = J[k:k + self.CHUNK]
                b = np.zeros((self.n, j.size), complex)
                b[j, np.arange(j.size)] = 1.0
                G[:, k:k + j.size] = self.A(b)[J]

        with threadpool_limits(1, "blas"), ThreadPoolExecutor(_threads()) as pool:  # SuperLU itself has one thread
            list(pool.map(columns, range(0, len(D) if by_border else J.size, self.CHUNK)))
        if not by_border:
            S -= (XJ @ G) @ XJ.T
        if len(S) > 30000:  # scipy's LAPACK has 32-bit indices (N^2 overflows), numpy's may not
            inv = np.linalg.inv(S)
            self.S = lambda r: inv @ r
        else:
            lu = sla.lu_factor(S, overwrite_a=True, check_finite=False)
            self.S = lambda r: sla.lu_solve(lu, r, check_finite=False)

    def __call__(self, b):
        y = self.A(b[:self.n])
        x = self.S(b[self.n:] - self.X @ y)
        return np.concatenate([y - self.A(self.X.T @ x), x])


class HOperator:
    """Compressed MoM operator for a Solver's mesh (same unknown order as
    the dense Z: RWG, via segments, antipad rings)."""

    solver = BackRef()
    SMALL = 64  # far blocks with a side <= SMALL are stored dense (ACA would not pay)
    CEN = 10.0  # centroid rule for far blocks this many triangle sizes apart (dense far tier)
    WARN_LOW = 0.1  # warns where the model is less than WARN_LOW / k across
    LOW = 3.0  # far blocks more accurate where the model is less than LOW / k across (_far_rules)
    ACCEPT = 1.0  # a stalled GMRES solve is accepted at residual <= ACCEPT * tol
    NAME = "H-matrix"
    split_charge = False  # charge coupling kept apart, by triangle pairs (pfft.py)
    PREC_CHARGE = True  # preconditioner with the charge part truncated by triangle pairs; False: plain entries
    PREC_SIZES = 6.0  # plain preconditioner: near entries within this many cell sizes (3: 30x more GMRES its)
    PREC_SIZES_CHARGE = 2.0  # the same for the charge-consistent one (3: 7 instead of 9 its, more fill)
    REUSE = 1.2  # the preconditioner of another frequency is kept up to this ratio of frequencies while it saves time (1: never)
    PREC_AP_DENSE = 1000  # more opening unknowns than this: their dense block is factorised apart (_Bordered)

    def __init__(self, solver, leaf=48, eta=1.0, tol=1e-4, near_factor=3.0, far_factor=10.0,
                 block=32, verbose=True):
        from .solver import AssemblyGeometry

        t0 = time.time()
        self.solver, self.tol, self.verbose = solver, tol, verbose
        self.near_interp = None  # nearinterp.NearInterp: near couplings interpolated over frequency
        self._prec = self._pinfo = None  # preconditioner and where it comes from (solve)
        m = solver.mesh
        st = solver.stack
        via_z = {n: st.level_z(n) for n in m.layer_names + list(getattr(m, "planes", []))}
        via_z["gnd"] = 0.0
        section = [st.section(n) for n in m.layer_names]
        self.geom = g = AssemblyGeometry(m, block, near_factor, far_factor, zl=solver.zl, via_z=via_z,
                                         section=section, blocks=False, walls=getattr(solver, "_walls", None))
        self.nb, self.nv = nb, nv = m.n_basis, m.n_vias
        self.nf = getattr(m, "n_frills", 0)
        self.na = getattr(m, "n_ap", 0)  # aperture M unknowns (aperture.py), after the frills
        # Full-wave vias: a linear current function per segment follows the pulses as an unknown of the operator only
        # (viawave.py; the dense solver eliminates them)
        self.wave, self.nl_via = None, 0
        if nv:
            self.Dvia = g.Dvia
            if getattr(solver, "vias_full", False):
                from .viawave import ViaWave

                self.wave = ViaWave(solver, g)
                self.lin = np.nonzero(self.wave.lin)[0]
                self.nl_via = self.lin.size
                self.Dvia = np.hstack([g.Dvia, np.abs(g.Dvia[:, self.lin])])
                self.nv = nv = nv + self.nl_via
        self.N = m.n_unknowns + self.nl_via
        # basis data for the far-field (3-point) entry evaluator
        V, A = m.verts, m.area
        P3 = quad_points(V, TRI3_BARY)
        w3 = TRI3_W[None, :] * A[:, None]
        tri = np.stack([m.tp, m.tm], 1)
        loc = np.stack([m.vp, m.vm], 1)
        cA = g.cA[tri, loc]
        cV = g.cV[tri, loc]
        self.pts = P3[tri].reshape(nb, 6, 2)
        self.bpos = np.c_[m.edge_mid, solver.zl[m.edge_layer]]
        rho = P3[tri] - V[tri, loc][:, :, None, :]  # (nb,2,3,2)
        self.u6 = (w3[tri][..., None] * cA[:, :, None, None] * rho).reshape(nb, 6, 2)
        self.q6 = (w3[tri] * cV[:, :, None]).reshape(nb, 6)
        # centroid (1-point) data for well-separated blocks: 4 kernel evaluations per entry
        cen = m.centroid[tri]  # (nb,2,2)
        self.pts1 = cen
        self.u1 = A[tri][..., None] * cA[..., None] * (cen - V[tri, loc])
        self.q1 = A[tri] * cV
        self._warned = False
        self._extent_xy = float(np.hypot(*np.ptp(m.nodes, axis=0)))
        self._eps_max = max(np.real(d.eps_r) for d in st.layers)
        self.bsize = g.size[tri].max(1)  # largest triangle of each basis
        self.blayer = m.edge_layer
        self.wall = getattr(m, "wall", np.zeros(nb, bool))  # thick metal: halves on two levels
        self.hlayer = m.tri_layer[tri]  # (nb, 2) level of each half
        # cluster tree / block partition over the RWG unknowns
        pos = np.c_[m.edge_mid, solver.zl[m.edge_layer]]
        self.section = None if g.section is None else np.asarray(g.section)[m.edge_layer]  # of each unknown
        nodes = []
        root = self._root(pos, leaf, nodes)
        far, near = [], []
        self._split(root, eta, far, near)
        seen, self.far = set(), []
        for a, b in far:  # each unordered pair once
            key = (min(a.id, b.id), max(a.id, b.id))
            if key not in seen and (self.section is None or self.section[a.idx[0]] == self.section[b.idx[0]]):  # else zero
                seen.add(key)
                self.far.append((a, b))
        nbr = {}
        for a, b in near:
            nbr.setdefault(a.id, (a, []))[1].append(b)
        self._near_setup(nbr, near_factor, far_factor, block)
        self._near_index()
        self._pad_setup(near_factor, far_factor, block)
        if self.PREC_CHARGE:
            self._charge_setup()
        if verbose:
            print(f"  {self.NAME}: {len(nodes)} clusters, {len(self.far)} far blocks, "
                  f"{len(near)} near leaf pairs, setup {time.time() - t0:.1f}s")

    def _root(self, pos, leaf, nodes):
        """One tree per section of the stack. Planes leave no coupling between sections: a block with unknowns of two of them falls apart,
        and the cross approximation stopped after one of the parts (decision 110)."""
        if self.section is None or np.ptp(self.section) == 0:
            return _tree(np.arange(self.nb), pos, self.bsize, leaf, nodes)
        top = _Cluster(np.arange(self.nb), pos, self.bsize)
        top.id = len(nodes)
        nodes.append(top)
        top.children = [_tree(np.nonzero(self.section == s)[0], pos, self.bsize, leaf, nodes) for s in np.unique(self.section)]
        return top

    def _split(self, root, eta, far, near):
        _partition(root, root, eta, far, near)

    # ------------------------------------------------------------ geometry
    def _chunks(self, test, src, near_factor, far_factor, block):
        """Test-triangle chunks (one layer each, <= block) against source
        triangles `src`, with near / mid / far groups (local source indices)
        and the closed-form near integrals -- as in AssemblyGeometry."""
        g, m = self.geom, self.solver.mesh
        tl, cen, size, V = m.tri_layer, m.centroid, g.size, g.V
        out = []
        for lt in np.unique(tl[test]):
            on = test[tl[test] == lt]
            for p0 in range(0, on.size, block):
                pb = on[p0:p0 + block]
                r = g.qpts[pb].reshape(-1, 2)
                groups = []
                for ls in np.unique(tl[src]):
                    if g.section is not None and g.section[ls] != g.section[lt]:
                        continue
                    loc = np.nonzero(tl[src] == ls)[0]
                    s = src[loc]
                    dz = abs(g.zl[lt] - g.zl[ls])
                    dist = np.linalg.norm(cen[pb][:, None, :] - cen[None, s, :], axis=-1)
                    rel = np.min(np.sqrt(dist**2 + dz**2) / np.maximum(size[pb][:, None], size[None, s]), axis=0)
                    nr, md, fr = rel < near_factor, (rel >= near_factor) & (rel < far_factor), rel >= far_factor
                    if nr.any():
                        I0, I1 = potential_integrals(V[s[nr]], r, dz)
                        static = (I0 / (4 * np.pi), (r[None] * I0[..., None] + I1) / (4 * np.pi))
                        groups.append((ls, loc[nr], g.qpts[s[nr]], g.qw[s[nr]], static))
                    for sel, pts, w in ((md, g.mpts, g.mw), (fr, g.fpts, g.fw)):
                        if sel.any():
                            groups.append((ls, loc[sel], pts[s[sel]], w[s[sel]], None))
                wo = g.qw[pb]
                Xw = (g.qpts[pb][:, None, :, :] - V[pb][:, :, None, :]) * wo[:, None, :, None]
                out.append((lt, pb, r, groups, wo, Xw))
        return out

    def _near_setup(self, nbr, near_factor, far_factor, block):
        m, b = self.solver.mesh, self.geom.b
        self.leaves = []
        for aid, (a, blist) in nbr.items():
            rows = a.idx
            cols = np.unique(np.concatenate([c.idx for c in blist]))
            test = np.unique(np.r_[m.tp[rows], m.tm[rows]])
            src = np.unique(np.r_[m.tp[cols], m.tm[cols]])
            rpos = -np.ones(self.nb, int)
            rpos[rows] = np.arange(rows.size)
            cpos = -np.ones(self.nb, int)
            cpos[cols] = np.arange(cols.size)
            chunks = self._chunks(test, src, near_factor, far_factor, block)
            bs = b[src]
            col_loc = np.where(bs >= 0, cpos[np.maximum(bs, 0)], -1)
            ch = []
            for lt, pb, r, groups, wo, Xw in chunks:
                bt = b[pb]
                row_loc = np.where(bt >= 0, rpos[np.maximum(bt, 0)], -1)
                ch.append((lt, pb, r, groups, wo, Xw, row_loc))
            self.leaves.append((rows, cols, src, col_loc, ch))

    def _pad_setup(self, near_factor, far_factor, block):
        g = self.geom
        self.pad_chunks = []
        if self.nv:
            alltri = np.arange(g.nt)
            self.pad_chunks = self._chunks(g.pad_tris, alltri, near_factor, far_factor, block)
            self.src_chunks = self._chunks(alltri, g.pad_tris, near_factor, far_factor, block)

    def _kept(self, i, j, sizes):
        d = np.linalg.norm(self.bpos[i] - self.bpos[j], axis=1)
        return d <= sizes * np.maximum(self.bsize[i], self.bsize[j])

    def _charge_setup(self):
        """Triangle pairs K whose charge coupling the preconditioner keeps: all pairs of triangles of two RWGs that are
        within PREC_SIZES_CHARGE cell sizes. Their integrals come for free from the near fill (`where` per chunk)."""
        g, nt = self.geom, self.geom.nt
        ii, jj = [], []
        for rows, cols, _, _, _ in self.leaves:
            i, j = np.repeat(rows, cols.size), np.tile(cols, rows.size)
            k = self._kept(i, j, self.PREC_SIZES_CHARGE)
            ii.append(i[k])
            jj.append(j[k])
        ii, jj = np.concatenate(ii), np.concatenate(jj)
        kept = sp.csr_matrix((np.ones(ii.size, np.float32), (ii, jj)), shape=(self.nb, self.nb))
        inc = abs(sp.csr_matrix(g.Cdiv)).tocsr()
        inc.data = np.ones(inc.data.size, np.float32)
        K = (inc @ kept @ inc.T).tocsr()
        K = (K + K.T).tocsr()
        K.sort_indices()
        self._set_pattern(K)

    def _set_pattern(self, K):
        """Triangle-pair pattern K (csr) and, per chunk of the near fill, where its integrals go."""
        g, nt = self.geom, self.geom.nt
        self._K = (K.indptr, K.indices)
        idx = sp.csr_matrix((np.arange(1, K.nnz + 1), K.indices, K.indptr), shape=(nt, nt))
        self._Kt = idx.T.tocsr().data - 1  # position of each pair's mirror image
        self._where = []
        for rows, cols, src, _, ch in self.leaves:
            w = []
            for c in ch:
                M = idx[c[1]][:, src].tocoo()
                w.append((M.row, M.col, M.data - 1))
            self._where.append(w)
        self.div = sp.csr_matrix(g.Cdiv)
        if self.nv:
            D = sp.coo_matrix(self.Dvia)
            self.div = sp.hstack([self.div, sp.csr_matrix((D.data, (g.pad_tris[D.row], D.col)), shape=(nt, self.nv))]).tocsr()

    # ------------------------------------------------------------ assembly
    def _chunk(self, greens, lt, pb, r, groups, wo, Xw, src, need_A=True):
        """IA (npb, nS, 3, 3) and IV (npb, nS) of a test chunk against src."""
        from .solver import _cmatmul, _source_potentials

        K = TRI7_W.size
        nS, npb = src.size, pb.size
        K0A = np.zeros((nS, npb * K), complex)
        K1A = np.zeros((nS, npb * K, 2), complex)
        K0V = np.zeros((nS, npb * K), complex)
        for ls, sel, pts, w, static in groups:
            K0A[sel], K1A[sel], K0V[sel] = _source_potentials(greens.pair(lt, ls), r, pts, w, static)
        IV = np.einsum("qpk,pk->pq", K0V.reshape(nS, npb, K), wo)
        if not need_A:
            return None, IV
        K0A = K0A.reshape(nS, npb, K).transpose(1, 0, 2)
        K1A = K1A.reshape(nS, npb, K, 2).transpose(1, 0, 2, 3)
        T1 = _cmatmul(K1A.reshape(npb, nS, 2 * K), Xw.reshape(npb, 3, 2 * K).transpose(0, 2, 1))
        T2 = _cmatmul(K0A, Xw.transpose(0, 2, 1, 3).reshape(npb, K, 6)).reshape(npb, nS, 3, 2)
        IA = T1[..., None] - np.einsum("pqid,qjd->pqij", T2, self.geom.V[src], optimize=True)
        return IA, IV

    def _eval(self, greens, R, C, centroid=False):
        """Far-field entries Z[R, C]: 3-point rule on both sides, or the
        centroid rule (well-separated blocks, like the dense far tier)."""
        omega = greens.omega
        jwmu, inv_jwe = 1j * omega * MU0, 1 / (1j * omega * EPS0)
        if self.wall[R].any() or self.wall[C].any():
            return self._eval_halves(greens, R, C, centroid, jwmu, inv_jwe)
        out = np.zeros((R.size, C.size), complex)
        for lr in np.unique(self.blayer[R]):
            ri = np.nonzero(self.blayer[R] == lr)[0]
            for lc in np.unique(self.blayer[C]):
                ci = np.nonzero(self.blayer[C] == lc)[0]
                pr = greens.pair(lr, lc)
                if getattr(pr, "zero", False):
                    continue
                P, U, Q = (self.pts1, self.u1, self.q1) if centroid else (self.pts, self.u6, self.q6)
                if _fast.ENABLED:
                    x, c = _fast.spline_data(pr)
                    Rr, Cc = R[ri], C[ci]
                    _fast.far_entries(out, ri, ci, P[Rr], U[Rr], Q[Rr], P[Cc], U[Cc], Q[Cc], x, c,
                                      complex(pr.cA), complex(pr.cV), float(pr.dz), jwmu, inv_jwe)
                    continue
                pa, pb = P[R[ri]], P[C[ci]]  # (r,k,2), (c,l,2)
                d = pa[:, None, :, None, :] - pb[None, :, None, :, :]
                rho = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)  # (r,c,k,l)
                gA, gV = pr.gA(rho), pr.gV(rho)
                ua, ub = U[R[ri]], U[C[ci]]
                dot = np.einsum("rkd,cld->rckl", ua, ub)
                za = np.einsum("rckl,rckl->rc", dot, gA)
                zv = np.einsum("rk,cl,rckl->rc", Q[R[ri]], Q[C[ci]], gV)
                out[np.ix_(ri, ci)] = jwmu * za + inv_jwe * zv
        return out

    def _eval_halves(self, greens, R, C, centroid, jwmu, inv_jwe):
        """_eval for blocks holding side-wall bases (thick metal), whose two
        triangles lie on different levels: per pair of half-bases, each
        with its own level's kernels."""
        P, U, Q = (self.pts1, self.u1, self.q1) if centroid else (self.pts, self.u6, self.q6)
        k = P.shape[1] // 2
        out = np.zeros((R.size, C.size), complex)
        for a in (0, 1):
            Pa, Ua, Qa = (np.ascontiguousarray(X[R][:, a * k:(a + 1) * k]) for X in (P, U, Q))
            for c in (0, 1):
                Pc, Uc, Qc = (np.ascontiguousarray(X[C][:, c * k:(c + 1) * k]) for X in (P, U, Q))
                hr, hc = self.hlayer[R, a], self.hlayer[C, c]
                for lr in np.unique(hr):
                    ri = np.nonzero(hr == lr)[0]
                    for lc in np.unique(hc):
                        ci = np.nonzero(hc == lc)[0]
                        pr = greens.pair(lr, lc)
                        if getattr(pr, "zero", False):
                            continue
                        if _fast.ENABLED:
                            x, cc = _fast.spline_data(pr)
                            tmp = np.zeros((ri.size, ci.size), complex)
                            _fast.far_entries(tmp, np.arange(ri.size), np.arange(ci.size), Pa[ri], Ua[ri], Qa[ri],
                                              Pc[ci], Uc[ci], Qc[ci], x, cc, complex(pr.cA), complex(pr.cV),
                                              float(pr.dz), jwmu, inv_jwe)
                            out[np.ix_(ri, ci)] += tmp
                            continue
                        d = Pa[ri][:, None, :, None, :] - Pc[ci][None, :, None, :, :]
                        rho = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)
                        gA, gV = pr.gA(rho), pr.gV(rho)
                        za = np.einsum("rckl,rckl->rc", np.einsum("rkd,cld->rckl", Ua[ri], Uc[ci]), gA)
                        zv = np.einsum("rk,cl,rckl->rc", Qa[ri], Qc[ci], gV)
                        out[np.ix_(ri, ci)] += jwmu * za + inv_jwe * zv
        return out

    def _near_fill(self, greens):
        """Near matrix (data in the pattern of _near_index), without metal losses and walls, and the charge integrals of the
        pairs self._K."""
        omega, g = greens.omega, self.geom
        jwmu, inv_jwe = 1j * omega * MU0, 1 / (1j * omega * EPS0)
        cA, cV = g.cA, g.cV
        vv = []
        Kd = np.zeros(self._K[1].size, complex) if self.PREC_CHARGE else None
        for kl, (rows, cols, src, col_loc, ch) in enumerate(self.leaves):
            blk = np.zeros((rows.size, cols.size), complex)
            for kc, (lt, pb, r, groups, wo, Xw, row_loc) in enumerate(ch):
                if _fast.ENABLED:
                    vals, IV = _fast.chunk_vals(greens, lt, pb, r, groups, wo, g.V, cA, cV, src, omega, jwmu,
                                                0j if self.split_charge else inv_jwe)
                    _fast.scatter(blk, vals, row_loc, col_loc)
                else:
                    IA, IV = self._chunk(greens, lt, pb, r, groups, wo, Xw, src)
                if Kd is not None:
                    a, c, k = self._where[kl][kc]
                    Kd[k] = IV[a, c]
                if _fast.ENABLED:
                    continue
                vals = (jwmu * cA[pb][:, None, :, None] * cA[src][None, :, None, :] * IA
                        + inv_jwe * cV[pb][:, None, :, None] * cV[src][None, :, None, :] * IV[:, :, None, None])
                Rl = np.broadcast_to(row_loc[:, None, :, None], vals.shape)
                Cl = np.broadcast_to(col_loc[None, :, None, :], vals.shape)
                ok = (Rl >= 0) & (Cl >= 0)
                np.add.at(blk, (Rl[ok], Cl[ok]), vals[ok])
            vv.append(blk.ravel())
        d = np.concatenate(vv)[self._near_order]
        if not self._near_done:  # pairs that never couple (either side of a plane) are left out from the first fill on
            self._near_done, nz = True, (d != 0) | (d[self._near_mirror] != 0)
            if not nz.all():
                M = sp.csr_matrix((self._near_order + 1, self._near_ind, self._near_ptr), shape=(self.nb, self.nb))
                M.data[~nz] = 0
                M.eliminate_zeros()
                self._near_pattern(M)
                d = d[nz]
        return 0.5 * (d + d[self._near_mirror]), Kd  # exact Galerkin Z is symmetric

    def _near_index(self):
        """Pattern of the near matrix (csr) and the place of its entries in the leaves' blocks."""
        i = np.concatenate([np.repeat(r, c.size) for r, c, *_ in self.leaves]).astype(np.int32)
        j = np.concatenate([np.tile(c, r.size) for r, c, *_ in self.leaves]).astype(np.int32)
        M = sp.csr_matrix((np.arange(1, i.size + 1), (i, j)), shape=(self.nb, self.nb))
        M.sort_indices()
        assert M.nnz == i.size  # every pair once
        self._near_done = False
        self._near_pattern(M)

    def _near_pattern(self, M):
        T = sp.csr_matrix((np.arange(M.nnz), M.indices, M.indptr), shape=M.shape).T.tocsr()
        assert np.array_equal(T.indices, M.indices)  # in both orders
        self._near_ptr, self._near_ind, self._near_order, self._near_mirror = M.indptr, M.indices, M.data - 1, T.data

    def assemble(self, greens, zs=0.0, zs_via=None):
        """Near sparse matrix, far low-rank blocks and dense via / antipad
        parts at greens' frequency. zs: a number or one per RWG basis
        (zs_via: via walls, default zs); thick-metal side walls (geom.walls)
        go into the near matrix."""
        t0 = time.time()
        omega = greens.omega
        jwmu, inv_jwe = 1j * omega * MU0, 1 / (1j * omega * EPS0)
        self.inv_jwe = inv_jwe
        g = self.geom
        cA, cV = g.cA, g.cV
        near, Kd = (self.near_interp or self._near_fill)(greens)
        self.near = sp.csr_matrix((near, self._near_ind, self._near_ptr), shape=(self.nb, self.nb))
        ii, jj, vv = [], [], []
        if np.any(zs):
            gi, gj, _ = g.gram
            ii.append(gi)
            jj.append(gj)
            vv.append(gram_loss(zs, g.gram))
        W = g.walls
        if W is not None:
            ii.append(W["rows"])
            jj.append(W["cols"])
            vv.append(jwmu / MU0 * W["L"])
            if np.any(zs):
                ii.append(W["idx"])
                jj.append(W["idx"])
                vv.append(wall_values(zs, W["idx"]) * W["hl"])
        if vv:
            M = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), shape=self.near.shape)
            self.near = (self.near + 0.5 * (M + M.T)).tocsr()
        t1 = time.time()
        # far blocks
        self.lowrank = []
        dense = []  # blocks stored as they are: folded into one sparse matrix below
        nent = 0
        tol, centroid = self._far_rules(greens) if self.far else (self.tol, True)  # none: FFT solver
        with threadpool_limits(1, "blas"):  # thousands of small products: one thread is faster, and with two jobs at a time
            # the threads waited for each other (1.5 -> 17 s at N 3125)
            for a, b in self.far:
                R, C = a.idx, b.idx
                # centroid rule once the clusters are >= 8 triangle sizes apart
                cen = centroid and _dist(a, b) >= self.CEN * max(self.bsize[R].max(), self.bsize[C].max())
                res = None
                if min(R.size, C.size) > self.SMALL:
                    res = _aca(lambda i: self._eval(greens, R[i:i + 1], C, cen)[0],
                               lambda j: self._eval(greens, R, C[j:j + 1], cen)[:, 0],
                               R.size, C.size, tol, max(2, min(R.size, C.size) // 3))
                if res is None:  # small or not low rank: store the block itself
                    Bk = self._eval(greens, R, C, cen)
                    dense.append((R, C, Bk))
                    nent += Bk.size
                else:
                    U, Vv = res
                    self.lowrank.append((R, C, U, Vv))
                    nent += U.size + Vv.size
        # dense far blocks (small or not low rank; most of them in a board with many
        # small clusters) as one sparse matrix F (each block once; the matvec adds
        # F x + F^T x): a single sparse product instead of thousands of small BLAS
        # calls per matvec (16 s -> 0.3 s at N 3.2e4, 6800 of 8200 far blocks dense).
        # Filled into preallocated int32 / complex arrays to keep the peak memory low.
        if dense:
            n = sum(B.size for _, _, B in dense)
            ri, ci = np.empty(n, np.int32), np.empty(n, np.int32)
            vals = np.empty(n, complex)
            k = 0
            while dense:
                R, C, B = dense.pop()
                m = B.size
                ri[k:k + m], ci[k:k + m], vals[k:k + m] = np.repeat(R, C.size), np.tile(C, R.size), B.ravel()
                k += m
            self.fard = sp.csr_matrix((vals, (ri, ci)), shape=(self.nb, self.nb))
            del ri, ci, vals
        else:
            self.fard = None
        t2 = time.time()
        # dense extra unknowns: via segments and antipad rings
        nx = self.nv + self.nf + self.na
        self.Zxb = np.zeros((nx - self.na, self.nb), complex)  # via / frill rows (dense)
        self.Zab = None  # aperture rows: sparse (na x nb)
        self.Zxx = np.zeros((nx, nx), complex)
        IVvv = None
        if self.nv:
            from .solver import _via_blocks

            IVpad = np.zeros((g.pad_tris.size, g.nt), complex)
            alltri = np.arange(g.nt)
            for lt, pb, r, groups, wo, Xw in self.pad_chunks:
                if _fast.ENABLED:
                    _, IV = _fast.chunk_vals(greens, lt, pb, r, groups, wo, g.V, cA, cV, alltri, omega, jwmu,
                                             inv_jwe)
                else:
                    _, IV = self._chunk(greens, lt, pb, r, groups, wo, Xw, alltri, need_A=False)
                IVpad[g.pad_pos[pb]] = IV
            if self.pad_chunks:  # averaged with the pads as sources, like the near field (decision 44)
                IVsrc = np.zeros_like(IVpad)
                for lt, pb, r, groups, wo, Xw in self.src_chunks:
                    if _fast.ENABLED:
                        _, IV = _fast.chunk_vals(greens, lt, pb, r, groups, wo, g.V, cA, cV, g.pad_tris, omega, jwmu,
                                                 inv_jwe)
                    else:
                        _, IV = self._chunk(greens, lt, pb, r, groups, wo, Xw, g.pad_tris, need_A=False)
                    IVsrc[:, pb] = IV.T
                IVpad = 0.5 * (IVpad + IVsrc)
            zv = zs if zs_via is None else zs_via
            if self.wave is None:
                Zvb, Zvv = _via_blocks(g, greens, IVpad, zv)
            else:
                Zvb, Zvv = self._wave_blocks(greens, IVpad, zv)
                k = np.r_[np.arange(g.nv), g.nv + self.lin]
                Zvb, Zvv = Zvb[k], Zvv[np.ix_(k, k)]
            IVvv = np.asarray(self.Dvia.T @ IVpad[:, g.pad_tris] @ self.Dvia)
            self.Zxb[:self.nv] = Zvb
            self.Zxx[:self.nv, :self.nv] = Zvv
        if self.nf:
            from .antipad import FrillModel

            sol = self.solver
            if getattr(sol, "_frills", None) is None:
                sol._frills = FrillModel(sol)
            Cf, F = sol._frills.blocks(greens, omega)
            nb, nv = self.nb, self.nv
            if self.wave is not None:
                Cf = np.vstack([Cf, self.wave.frill_coupling(sol._frills, greens)])
            nf = self.nf
            self.Zxb[nv:nv + nf] = -Cf[:nb].T
            self.Zxx[nv:nv + nf, :nv] = -Cf[nb:nb + nv].T
            self.Zxx[:nv, nv:nv + nf] = -Cf[nb:nb + nv]
            self.Zxx[nv:nv + self.nf, nv:nv + self.nf] = -0.5 * (F + F.T)
        if self.na:
            B, Y = self.solver.apertures().blocks(greens.freq)
            nb, a0 = self.nb, self.nv + self.nf
            if self.solver.apertures().via_loss is not None:
                v, D = self.solver.apertures().via_loss
                self.Zxx[np.ix_(v - nb, v - nb)] += D
            self.Zab = B[:nb].T.tocsr()
            Bx = B[nb:].toarray()
            if self.nl_via:  # the linear functions follow the pulses here, there the antipads
                k = len(Bx) - self.nl_via
                Bx = np.vstack([Bx[:g.nv], Bx[k:], Bx[g.nv:k]])
            self.Zxx[a0:, :a0] = Bx.T
            self.Zxx[:a0, a0:] = Bx
            self.Zxx[a0:, a0:] = Y
        self.Zxx = 0.5 * (self.Zxx + self.Zxx.T)
        self.stats = dict(near_nnz=self.near.nnz, far_entries=nent, dense_equiv=self.N**2,
                          t_near=t1 - t0, t_far=t2 - t1, t_extra=time.time() - t2)
        if Kd is not None:  # div^T K div / (j omega eps0): RWG and via unknowns
            # not K + K.T, which drops pairs that are exactly zero (levels on either side of a plane)
            K = sp.csr_matrix((0.5 * (Kd + Kd[self._Kt]), self._K[1], self._K[0]), shape=(g.nt, g.nt))
            self._charge_done(K, inv_jwe)
            self._Qvv = None if IVvv is None else 0.5 * inv_jwe * (IVvv + IVvv.T)
        old, self._freq = self._pinfo, greens.omega / (2 * np.pi)
        if old is None or old["done"] or max(self._freq / old["freq"], old["freq"] / self._freq) >= self.REUSE:
            self._prec = self._pinfo = None
        self._prec_old = self._prec is not None  # of an earlier assembly
        return self

    def _size(self, freq):
        """k D: size of the model in radians at its largest permittivity."""
        return 2 * np.pi * freq / C0 * np.sqrt(self._eps_max) * self._extent_xy

    def _far_rules(self, greens):
        """(ACA tolerance, whether distant blocks may take the centroid rule) at greens' frequency.

        The charges of a current loop cancel, and what a block leaves of them counts 1 / (k D)^2 against the loop's inductance,
        D the size of the model. The centroid rule in one block and three points in the next leave some for a triangle in both."""
        x = self._size(greens.omega / (2 * np.pi)) / self.LOW
        if x * self.LOW < self.WARN_LOW and not self._warned:
            self._warned = True
            warnings.warn(f"H-matrix solver at {greens.omega / 2e9 / np.pi:.3g} GHz: the model is too small against the wavelength for its far "
                          "couplings, S-parameters may be off by 0.001 to 0.2 (linear). method='pfft' or 'dense' has no such limit.", RuntimeWarning)
        return self.tol * min(1.0, max(x * x, 1e-7)), x >= 1.0

    def _wave_blocks(self, greens, IVpad, zs):
        return self.wave.extended(greens, IVpad, zs)

    def _via_kept(self, sizes=4.0):
        """Triangles near each via function, whose field the preconditioner keeps: (nt, nv + nl_via)."""
        m, w = self.solver.mesh, self.wave
        xy = w.xy[np.r_[:self.geom.nv, self.lin]]
        d = np.hypot(m.centroid[:, None, 0] - xy[None, :, 0], m.centroid[:, None, 1] - xy[None, :, 1])
        return d <= sizes * self.geom.size[:, None]

    def _charge_done(self, K, inv_jwe):
        self._Q = (inv_jwe * (self.div.T @ K @ self.div)).tocsr()

    # --------------------------------------------------------------- solve
    def matvec(self, x):
        """Z x, x (N,) or (N, k)."""
        nb = self.nb
        xb, xx = x[:nb], x[nb:]
        yb = _fast.csr_dot(self.near, xb)
        if getattr(self, "fard", None) is not None:
            yb += _fast.csr_dot(self.fard, xb) + self.fard.T @ xb
        for R, C, U, Vv in self.lowrank:
            if Vv is None:  # dense block (older operators)
                yb[R] += U @ xb[C]
                yb[C] += U.T @ xb[R]
            elif U.shape[1]:
                yb[R] += U @ (Vv.T @ xb[C])
                yb[C] += Vv @ (U.T @ xb[R])
        if xx.size:
            a0 = self.Zxb.shape[0]
            yb = yb + self.Zxb.T @ xx[:a0]
            yx = self.Zxx @ xx
            yx[:a0] += self.Zxb @ xb
            if self.Zab is not None:
                yb += self.Zab.T @ xx[a0:]
                yx[a0:] += self.Zab @ xb
            return np.r_[yb, yx]
        return yb

    def _preconditioner(self):
        if self._prec is None:
            t0 = time.time()
            nb, nx = self.nb, self.nv + self.nf + self.na
            # LU of the whole near matrix filled in badly (99 s at N 10^4);
            # the dominant local couplings are enough to precondition
            nr = self.near.tocoo()
            keep = self._kept(nr.row, nr.col, self.PREC_SIZES_CHARGE if self.PREC_CHARGE else self.PREC_SIZES)
            Pm = sp.csr_matrix((nr.data[keep], (nr.row[keep], nr.col[keep])), shape=nr.shape)
            nv = self.nv
            if self.PREC_CHARGE:  # exact where kept, elsewhere the charge part of the kept triangle pairs
                Q = self._Q[:nb, :nb]
                if not self.split_charge:  # already in the kept entries
                    Q = Q - Q.multiply(sp.csr_matrix((np.ones(Pm.nnz), Pm.indices, Pm.indptr), shape=Pm.shape))
                Pm = Pm + Q
            border = None
            if nx:  # couple the extras through their strongest entries only
                Zxb = self.Zxb.copy()
                thr = 1e-3 * np.abs(Zxb).max(axis=1, keepdims=True)
                Zxb[np.abs(Zxb) < thr] = 0
                Zxx = self.Zxx
                Xs = sp.csr_matrix(Zxb)
                if self.PREC_CHARGE and nv:  # vias couple to the traces by charge only
                    Xv = self._Q[nb:, :nb]
                    if self.wave is not None and not self.split_charge:  # and by the field of their current, cut off by triangles: loops keep no charge
                        ID = self.wave.ID[:, np.r_[:self.geom.nv, self.geom.nv + self.lin]]
                        ID = sp.csr_matrix(np.where(self._via_kept(), ID, 0))
                        Xv = Xv + self.inv_jwe * (self.div[:, :nb].T @ ID).T
                    Xs = sp.vstack([Xv, Xs[nv:]])
                    Zxx = Zxx.copy()
                    Zxx[:nv, :nv] += self._Q[nb:, nb:].toarray() - self._Qvv
                    if self.wave is not None and not self.split_charge:  # the same cut at the pads, else loops through vias keep a charge
                        g = self.geom  # (0.5 GHz, 4 filaments per via: 33 -> 8 iterations)
                        P = self.Dvia.T @ np.where(self._via_kept(), 0, self.wave.ID[:, np.r_[:g.nv, g.nv + self.lin]])[g.pad_tris]
                        Zxx[:nv, :nv] -= self.inv_jwe * (P + P.T)
                if self.Zab is not None:
                    Za = self.Zab.tocoo()
                    rmax = np.zeros(Za.shape[0])
                    np.maximum.at(rmax, Za.row, np.abs(Za.data))
                    # Loops of magnetic current see only what the couplings of a charge and of the current feeding it leave of each other,
                    # a part (k D)^2 of them: 0.1 GHz, 12 mm, 1e-3 throughout 125 steps, now 4 (decision 102)
                    keep = np.abs(Za.data) >= 1e-3 * min(1.0, self._size(self._freq) ** 2) * rmax[Za.row]
                    Xs = sp.vstack([Xs, sp.csr_matrix((Za.data[keep], (Za.row[keep], Za.col[keep])),
                                                      shape=Za.shape)])
                if self.na > self.PREC_AP_DENSE:  # the openings' block is dense: kept apart from the sparse part
                    border = Xs, np.array(Zxx, complex)
                else:
                    Pm = sp.bmat([[Pm, Xs.T], [Xs, sp.csr_matrix(Zxx)]])
            t = time.time()
            if border is None:
                self._prec, kind = _sparse_factor(Pm)
                nnz = f"{Pm.nnz / 1e6:.1f} M nnz"
            else:
                self._prec = _Bordered(Pm, *border)
                kind, nnz = f"{self._prec.kind} + dense LU", f"{Pm.nnz / 1e6:.1f} M nnz, {len(border[1])} dense unknowns"
            self.stats["precond"] = f"{kind} {time.time() - t:.1f}s ({nnz})"
            self._prec_old = False
            self._pinfo = dict(freq=self._freq, setup=time.time() - t0, steps=None, spent=0.0, used=0, done=False)
        return self._prec

    BLOCK = 16  # right-hand sides solved together

    def solve(self, B, rtol=1e-6, maxiter=600):
        """Z^-1 B (columns of B) by preconditioned block GMRES (blockgmres.py), BLOCK columns together, at most maxiter
        steps. A column that stalls just above rtol is accepted, with a warning, if its residual is within the operator's own
        accuracy, else it raises."""
        B = np.asarray(B, complex)
        own = np.r_[0:self.nb + self.nv - self.nl_via, self.nb + self.nv:self.N]  # the solver's unknowns among the operator's
        if self.nl_via:
            B = np.insert(B, [self.nb + self.nv - self.nl_via] * self.nl_via, 0, axis=0)
        X = None
        if self._prec is not None and self._prec_old:
            self.stats["precond"] = f"kept from {self._pinfo['freq'] / 1e9:g} GHz"
            X, its = self._solve_with_old(B, rtol, maxiter)
        if X is None:
            X, its = self._solve_with_own(B, rtol, maxiter)
        self.stats["gmres_iterations"] = its
        return X[own]

    def _solve_with_own(self, B, rtol, maxiter):
        """solve() with the preconditioner of this frequency."""
        return self._iterate(B, self._preconditioner(), rtol, maxiter)

    def _iterate(self, B, prec, rtol, maxiter):
        from .blockgmres import block_gmres

        X, its, t, steps, stalled = np.empty_like(B), [], time.time(), 0, False
        for k in range(0, B.shape[1], self.BLOCK):
            b = B[:, k:k + self.BLOCK]
            X[:, k:k + self.BLOCK], res, n = block_gmres(self.matvec, b, prec, rtol, maxiter)
            if res.max() > self.ACCEPT * self.tol:
                raise RuntimeError(f"GMRES did not converge ({n.max()} iterations, rhs {k + int(res.argmax())}, "
                                   f"residual {res.max():.1e})")
            if res.max() > rtol:
                stalled = True
                warnings.warn(f"GMRES stopped at residual {res.max():.1e} (target {rtol:g}) after {n.max()} iterations: "
                              f"accepted (operator tolerance {self.tol:g})", RuntimeWarning, stacklevel=4)
            its += [int(i) for i in n]
            steps += int(n.max())
            if self.verbose:
                print(f"    GMRES rhs {k + 1}-{k + b.shape[1]} of {B.shape[1]}: {n.max()} iterations", flush=True)
        if steps:
            self._pinfo.update(steps=steps, rhs=B.shape[1], step=(time.time() - t) / steps, spent=self._pinfo["setup"], used=1,
                               done=stalled)  # an older one would not reach rtol either
        return X, its

    def _solve_with_old(self, B, rtol, maxiter):
        """solve() with the preconditioner of another frequency: the same tolerances, more iterations. (None, None), and no
        preconditioner any more, if a block needs more than twice the iterations (+ 10) or misses rtol. The preconditioner is
        given up for the next frequency once its extra iterations cost more than set-up and extra iterations per use so far."""
        from .blockgmres import block_gmres

        q = self._pinfo
        if q["steps"] is None or q["rhs"] != B.shape[1]:
            self._prec = self._pinfo = None
            return None, None
        nblk = -(-B.shape[1] // self.BLOCK)
        limit = min(maxiter, 2 * -(-q["steps"] // nblk) + 10)
        X, its, steps = np.empty_like(B), [], 0
        for k in range(0, B.shape[1], self.BLOCK):
            b = B[:, k:k + self.BLOCK]
            X[:, k:k + self.BLOCK], res, n = block_gmres(self.matvec, b, self._prec, rtol, limit)
            if res.max() > rtol:
                self._prec = self._pinfo = None
                return None, None
            its += [int(i) for i in n]
            steps += int(n.max())
            if self.verbose:
                print(f"    GMRES rhs {k + 1}-{k + b.shape[1]} of {B.shape[1]}: {n.max()} iterations", flush=True)
        extra = max(0, steps - q["steps"]) * q["step"]
        q["spent"] += extra
        q["used"] += 1
        q["done"] = extra > q["spent"] / q["used"]
        return X, its

    def summary(self):
        s = self.stats
        za = self.Zab.nnz if getattr(self, "Zab", None) is not None else 0
        ratio = (s["near_nnz"] + s["far_entries"] + self.Zxb.size + self.Zxx.size + za) / s["dense_equiv"]
        return (f"{self.NAME}: near {s['near_nnz'] / 1e6:.1f} M + far {s['far_entries'] / 1e6:.1f} M entries "
                f"({100 * ratio:.1f} % of dense), near {s['t_near']:.1f}s far {s['t_far']:.1f}s "
                f"extra {s['t_extra']:.1f}s, {s.get('precond', '')}, "
                f"GMRES its {s.get('gmres_iterations', '')}")
