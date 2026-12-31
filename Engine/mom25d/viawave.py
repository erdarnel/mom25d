"""Full-wave vertical via currents (Solver(vias="full")).

A vertical current s(z) (upward) only drives the TM transmission line of the stack. With E_t = grad F (a vertical current
has no curl-type transverse field), F~ = -w / (jw eps0) and TL current jk i, layer k (eps_r = e, u^2 = k^2 - e k0^2):

    dw/dz = -(u^2 / e) i + s / e,     di/dz = -e w,      w = 0 on PEC,  i = w / u0 under an air half-space,
                                                         i = -w / u0 above one (Stackup(bottom="air"))
    E_z~ = -(s - k^2 i) / (jw eps0 e)

So every reaction of a via is one scalar kernel (no xz, yz components needed):

    via - RWG :  -(1 / jw eps0) <div f, w_n(z_level)>
    via - via :   (1 / jw eps0) K_mn,  K~_mn = sum_layers (1/e) Int s_m (s_n - k^2 i_n) dz

both exact in the stack: vector potential of the via at the traces, retardation, surface and parallel-plate waves,
barrel charge. Each segment carries a pulse p (the existing unknown, current down) and a linear function l (down at the
top, up at the bottom), eliminated by a Schur complement, so the unknowns of the solver stay the same. Via ports drive the
middle of their segment (l = 0 there).

The charge that enters / leaves at a copper level is spread over the triangles in the hole (solver._via_blocks) through
gV. The kernels tabulated here are what is left after taking the same charge as a ring of the drill radius off the
filament ("D": seen at a level; "K": via - via):

    D_n(level i) = -w_n(i) - sum_a d_na gV(i, a)
    K^_mn        = K_mn - sum_ab d_ma d_nb gV(a, b) - sum_a d_ma D_n(a) - sum_b d_nb D_m(b)

(d: +1 where the unit current leaves the copper, -1 where it arrives). They fall like k^-2 or faster; the k^-2, k^-3, k^-4
tails are taken out in closed form. Spatial arguments: axis to axis, at least the drill radius (thin-wire kernel).

Antipads: the plate current of a linear function (barrel charge between two planes, part of the capacitance of a caged via)
enters the frill equations in frill_columns; the uniform part is antipad.FrillModel's.

Shielding box: the walls add the images of vertical current and charge, minus one per reflection (SectionKernels.images,
decision 76).

Not covered: the vertical current of thick-metal
side walls sees the vias through the charges at its two levels only, not through their vector potential (decision 60: up to 2 deg in
the phase of a via at 30 GHz with 35 um copper, 0.8 dB in a coupling of -43 dB).

The H-matrix and FFT solvers (decision 52) keep the linear functions as unknowns of their own instead of
eliminating them; the FFT solver has the D kernels on its grid (pfft.py).
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import k0 as bk0
from scipy.special import k1 as bk1

from . import _fast
from .bessel import j0 as bj0
from .bessel import jv
from .box import SIGNS, BoxTable
from .aperture import _hankel, _path, _rho_table
from .constants import C0, EPS0
from .greens import _csqrt_re_pos
from .integrals import TRI7_BARY, TRI7_W, quad_points
from .layered import LayeredGreens


def _j0(x):
    return jv(0, x) if np.any(x.imag) else bj0(x.real)


ENDS = {"p": (-1.0, -1.0), "l": (1.0, -1.0)}  # upward current at the bottom, top of the piece


ZTOL = 5e-12  # [m] heights closer than this are the same interface; section_pieces rounds them to 1e-12


class SectionKernels:
    """Kernels of the via pieces of one stack section (a Stackup without inner planes) at one frequency.

    spans : [(zb, zt)] distinct pieces, on interfaces, measured from the section's bottom. Functions are numbered
    2 * span + (0: p, 1: l). levels : metal level names of the section. rho_max None: no tables (plate_current only).
    box : (a, b, reach) of a shielding box: images() for the walls (box.BoxTable)."""

    def __init__(self, freq, sec, spans, rho_max, box=None):
        self.k0 = k0 = 2 * np.pi * freq / C0
        self.levels = list(sec.metals)
        g = LayeredGreens.__new__(LayeredGreens)  # spectral part only
        g.stack, g.levels, g.k0 = sec, self.levels, k0
        g.zl = np.array([sec.level_z(n) for n in self.levels])
        g.il = np.array([sec.metals[n] for n in self.levels], int)
        g.epsc = np.array([d.eps_r * (1 - 1j * d.tand) for d in sec.layers])
        g.kk, g.t = k0 * np.sqrt(g.epsc), np.array([d.t for d in sec.layers])
        self.g, self.pec_top = g, sec.top == "pec"
        self.z = np.r_[0.0, np.cumsum(g.t)]
        self.spans = [tuple(s) for s in spans]
        N, nf = len(g.t), 2 * len(self.spans)
        self.nf, self.nl = nf, len(self.levels)
        # current of each function per layer: a + b z' (z' from the layer's bottom)
        self.a, self.b = np.zeros((nf, N)), np.zeros((nf, N))
        self.d = np.zeros((nf, self.nl))  # ring charges at the levels
        tol = ZTOL
        for q, (zb, zt) in enumerate(self.spans):
            if max(abs(self.z - zb).min(), abs(self.z - zt).min()) >= tol:  # its current would be dropped without a word
                raise ValueError(f"via piece from {zb * 1e3:.6g} to {zt * 1e3:.6g} mm does not end on layer interfaces")
            for f, fn in enumerate("pl"):
                sb, st = ENDS[fn]
                for k in range(N):
                    if self.z[k] > zb - tol and self.z[k + 1] < zt + tol:
                        self.b[2 * q + f, k] = (st - sb) / (zt - zb)
                        self.a[2 * q + f, k] = sb + (self.z[k] - zb) * (st - sb) / (zt - zb)
                for i, zi in enumerate(g.zl):
                    if abs(zi - zt) < tol:
                        self.d[2 * q + f, i] = -st
                    if abs(zi - zb) < tol:
                        self.d[2 * q + f, i] = sb
        if rho_max is None:
            return
        tmin = g.t.min()
        kmax_r = max(np.abs(g.kk).max(), k0)
        self.beta = 1.0 / tmin
        K = np.array([22.0, 30.0, 42.0]) / tmin
        M = np.stack([1 / (K ** 2 + self.beta ** 2) ** p for p in (1.0, 1.5, 2.0)], 1)
        self.C = np.linalg.solve(M, self._spectral(K.astype(complex)).T)  # (3, nker)
        rho = _rho_table(rho_max, tmin, 2 * np.pi / kmax_r)

        def rem(kr):
            q = kr ** 2 + self.beta ** 2
            return self._spectral(kr) - (self.C[0][:, None] / q + self.C[1][:, None] / q ** 1.5
                                         + self.C[2][:, None] / q ** 2)

        self.spl = CubicSpline(rho, _hankel(rho, rem, _path(k0, kmax_r, tmin, rho_max), 0).T)
        if box is not None:  # vertical currents and charges alike change sign with every reflection
            self.box = box
            self.tab = BoxTable(self._spectral, box[0], box[1], kmax_r, k0, box[2], odd=range(self.C.shape[1]))

    def plate_current(self, kr, top):
        """k^2 i - s (nf, K) at the PEC below (top=False) or above the section: with the conduction current s it is the
        total (conduction + displacement) upward current density at the plate, which an antipad's frill sees."""
        kr = np.asarray(kr, complex)
        X, u, y, E = self._solve(kr)
        if top:
            s = self.a[:, -1] + self.b[:, -1] * self.g.t[-1]
            i = s[:, None] / u[-1] ** 2 + y[-1] * (X[:, -2] * E[-1] - X[:, -1])
        else:
            s = self.a[:, 0]
            i = s[:, None] / u[0] ** 2 + y[0] * (X[:, 0] - X[:, 1] * E[0])
        return kr ** 2 * i - s[:, None], s

    def _spectral(self, kr):
        """(nf * nl + nf^2, K): D~ of every function at every level, then K^~."""
        return self._solve(kr, True)

    def _solve(self, kr, kernels=False):
        g, N, nf, nl = self.g, len(self.g.t), self.nf, self.nl
        e, t, nk = g.epsc, g.t, kr.size
        u = np.stack([_csqrt_re_pos(kr ** 2 - k ** 2) for k in g.kk])  # (N, K)
        E = np.exp(-u * t[:, None])
        y = e[:, None] / u
        # unknowns per layer: A (up-going, from the bottom), B (from the top)
        A = np.zeros((nk, 2 * N, 2 * N), complex)
        R = np.zeros((nk, 2 * N, nf), complex)
        wp = -(self.b[:, :, None] / (e[:, None] * u ** 2))  # particular: constant w, i = s / u^2
        ib = self.a[:, :, None] / u ** 2
        it = (self.a + self.b * t)[:, :, None] / u ** 2
        u0 = np.sqrt(kr ** 2 - self.k0 ** 2)
        if g.stack.bottom == "gnd":
            A[:, 0, 0], A[:, 0, 1] = 1.0, E[0]
            R[:, 0] = -wp[:, 0].T
        else:  # i = -w / u0
            A[:, 0, 0], A[:, 0, 1] = 1 + u0 * y[0], E[0] * (1 - u0 * y[0])
            R[:, 0] = -(wp[:, 0] + u0 * ib[:, 0]).T
        for k in range(N - 1):
            r = 2 * k + 1
            A[:, r, 2 * k], A[:, r, 2 * k + 1], A[:, r, 2 * k + 2], A[:, r, 2 * k + 3] = E[k], 1.0, -1.0, -E[k + 1]
            R[:, r] = (wp[:, k + 1] - wp[:, k]).T
            s = u[k]  # scale of the current rows
            A[:, r + 1, 2 * k], A[:, r + 1, 2 * k + 1] = s * y[k] * E[k], -s * y[k]
            A[:, r + 1, 2 * k + 2], A[:, r + 1, 2 * k + 3] = -s * y[k + 1], s * y[k + 1] * E[k + 1]
            R[:, r + 1] = (s * (ib[:, k + 1] - it[:, k])).T
        r = 2 * N - 1
        if self.pec_top:
            A[:, r, 2 * N - 2], A[:, r, 2 * N - 1] = E[-1], 1.0
            R[:, r] = -wp[:, -1].T
        else:  # i = w / u0
            A[:, r, 2 * N - 2], A[:, r, 2 * N - 1] = E[-1] * (u0 * y[-1] - 1), -(u0 * y[-1] + 1)
            R[:, r] = (wp[:, -1] - u0 * it[:, -1]).T
        X = np.linalg.solve(A, R).transpose(2, 1, 0)  # (nf, 2N, K)
        if not kernels:
            return X, u, y, E
        Aw, Bw = X[:, 0::2], X[:, 1::2]
        w = Aw * E + Bw + wp  # at the top of every layer
        wl = w[:, g.il - 1] if nl else np.zeros((nf, 0, nk), complex)
        # Int s_m e^{-u z'} and Int s_m e^{-u (t - z')}
        J0 = (1 - E) / u
        J1 = (1 - E * (1 + u * t[:, None])) / u ** 2
        Fm = self.a[:, :, None] * J0 + self.b[:, :, None] * J1
        Bm = (self.a + self.b * t)[:, :, None] * J0 - self.b[:, :, None] * J1
        ss = np.einsum("mk,nk,k->mnk", self.a, self.a, t) + np.einsum("mk,nk,k->mnk", self.b, self.b, t ** 3 / 3)
        ss += np.einsum("mk,nk,k->mnk", self.a, self.b, t ** 2 / 2) + np.einsum("mk,nk,k->mnk", self.b, self.a, t ** 2 / 2)
        Kmn = -self.k0 ** 2 * np.einsum("mnk,kq->mnq", ss, 1 / u ** 2)
        Kmn = Kmn - kr ** 2 * (np.einsum("mkq,nkq,kq->mnq", Fm, Aw, 1 / u) - np.einsum("mkq,nkq,kq->mnq", Bm, Bw, 1 / u))
        if nl:
            gV = g.spectral(kr)[1]  # (nl, nl, K)
            D = -wl - np.einsum("na,iaq->niq", self.d, gV)
            Kmn = Kmn - np.einsum("ma,nb,abq->mnq", self.d, self.d, gV)
            dD = np.einsum("ma,naq->mnq", self.d, D)
            Kmn = Kmn - dD - dD.transpose(1, 0, 2)
        else:
            D = wl
        Kmn = 0.5 * (Kmn + Kmn.transpose(1, 0, 2))
        return np.concatenate([D.reshape(nf * nl, nk), Kmn.reshape(nf * nf, nk)])

    def _eval(self, rho, sel):
        """Kernels number sel (array broadcast against rho) at rho > 0."""
        b = self.beta
        C = self.C[:, sel]
        x = b * rho
        S = np.empty(np.shape(rho), complex)
        i = np.clip(np.searchsorted(self.spl.x, rho, side="right") - 1, 0, self.spl.x.size - 2)
        h = rho - self.spl.x[i]
        c = self.spl.c
        S = ((c[0][i, sel] * h + c[1][i, sel]) * h + c[2][i, sel]) * h + c[3][i, sel]
        far = x < 600
        xx = np.where(far, x, 600.0)
        return S + np.where(far, C[0] * bk0(xx) + C[1] * np.exp(-xx) / b + C[2] * rho * bk1(xx) / (2 * b), 0.0) / (2 * np.pi)

    def D(self, f, level, rho):
        return self._eval(np.asarray(rho, float), f * self.nl + level)

    def K(self, m, n, rho):
        return self._eval(np.asarray(rho, float), self.nf * self.nl + m * self.nf + n)

    def images(self, p, q, m, level=None, n=None):
        """What the walls of the box add to D(m, level) or K(m, n) between points p and q (.., 2), from the corner of the box."""
        sel = m * self.nl + level if n is None else self.nf * self.nl + m * self.nf + n
        x, y, x1, y1, sel = np.broadcast_arrays(p[..., 0], p[..., 1], q[..., 0], q[..., 1], sel)
        shape, (x, y, x1, y1) = x.shape, (np.ascontiguousarray(v, float).ravel() for v in (x, y, x1, y1))
        sel, (a, b, _) = np.ascontiguousarray(sel, np.int64).ravel(), self.box
        out = 0.0
        for sx, sy in SIGNS:
            dx, dy = np.abs(x - sx * x1), np.abs(y - sy * y1)
            dx, dy = np.where(dx > a, 2 * a - dx, dx), np.where(dy > b, 2 * b - dy, dy)
            t = _fast.box_pick(self.tab.c, self.tab.h, dx, dy, sel)
            if (sx, sy) != (1, 1):
                t = t + self._eval(np.maximum(np.hypot(dx, dy), 1e-3 * self.g.t.min()), sel)
            out = out + sx * sy * t
        return out.reshape(shape)


def section_pieces(st, via_spans):
    """{section: (spans, rows)} of the via segments: distinct (zb, zt) from the section's bottom; per piece the
    segment, the number of its span and the coefficients of the segment's l on the piece's p and l."""
    out, tol = {}, 1e-12
    for s in range(len(st.bounds) - 1):
        z0, z1 = float(st.z[st.bounds[s]]), float(st.z[st.bounds[s + 1]])
        spans, rows = [], []
        for k, (a, b) in enumerate(via_spans):
            lo, hi = max(a, z0), min(b, z1)
            if hi - lo <= tol:
                continue
            key = (round(lo - z0, 12), round(hi - z0, 12))
            if key not in spans:
                spans.append(key)
            x0, x1 = (2 * (q - a) / (b - a) - 1 for q in (lo, hi))
            rows.append((k, spans.index(key), 0.5 * (x0 + x1), 0.5 * (x1 - x0)))
        if rows:
            out[s] = (spans, rows)
    return out


class ViaWave:
    """Via rows of Z with full-wave vertical currents for one solver (geometry part reused over frequency)."""

    def __init__(self, solver, geom=None):
        self.st = st = solver.stack
        m = self.mesh = solver.mesh
        self.geom = geom = geom or solver.geometry()
        self.rho_max = solver.rho_max
        b = solver.box
        self.box = None if b is None else (b[2] - b[0], b[3] - b[1], solver._box_reach)
        self.org = np.zeros(2) if b is None else np.array(b[:2], float)
        nv = geom.nv
        # segments with a linear function; not those that pass a plane without an antipad: their barrel charge would sit against
        # the edge of a hole of the barrel's own size (transition through one plane: |S11| 0.66 instead of 0.22 at 15 GHz)
        zp = [float(st.z[k]) for k in st.planes.values()]
        self.lin = ~np.array([any(a + 1e-9 < z < b - 1e-9 for z in zp) for a, b in geom.via_spans], bool)
        self.lin &= np.array([b - a > 1e-12 for a, b in geom.via_spans], bool)  # the current of a port's hole has no length
        self.xy = np.array([v.xy for v in geom.vias], float).reshape(-1, 2)
        self.rad = np.array([0.5 * v.drill for v in geom.vias])
        # pieces per section: (segment, span index, coefficient of the global l on the local p, l)
        self.pieces = section_pieces(st, geom.via_spans)
        self.qp = quad_points(m.verts, TRI7_BARY)
        self.qw = TRI7_W[None, :] * m.area[:, None]
        self.size = geom.size

    def kernels(self, freq):
        """Kernels of every section at one frequency (self.secs); KK (2 nv, 2 nv): pulses, then linear functions."""
        nv = self.geom.nv
        KK = np.zeros((2 * nv, 2 * nv), complex)
        d0 = np.linalg.norm(self.xy[:, None] - self.xy[None], axis=-1)
        rr = np.maximum(d0, np.maximum(self.rad[:, None], self.rad[None, :]))
        self.secs = {}
        for s, (spans, rows) in self.pieces.items():
            sec = SectionKernels(freq, self.st.at(freq).section_stack(s), spans, self.rho_max, self.box)
            self.secs[s] = sec
            seg, fn, co = self.piece_data(s)
            r = rr[np.ix_(seg, seg)]
            Kl = [[sec.K(fn[:, None, a], fn[None, :, b], r) for b in range(2)] for a in range(2)]
            if self.box is not None:
                p = self.xy[seg] - self.org
                for a in range(2):
                    for b in range(2):
                        Kl[a][b] = Kl[a][b] + sec.images(p[:, None], p[None], fn[:, None, a], n=fn[None, :, b])
            KK[np.ix_(seg, seg)] += Kl[0][0]
            T = Kl[0][0] * co[None, :, 0] + Kl[0][1] * co[None, :, 1]
            KK[np.ix_(seg, nv + seg)] += T
            KK[np.ix_(nv + seg, seg)] += T.T
            KK[np.ix_(nv + seg, nv + seg)] += (co[:, None, 0] * (Kl[0][0] * co[None, :, 0] + Kl[0][1] * co[None, :, 1])
                                               + co[:, None, 1] * (Kl[1][0] * co[None, :, 0] + Kl[1][1] * co[None, :, 1]))
        return KK

    def piece_data(self, s):
        """Of the pieces in section s: segment, local functions (p, l), coefficients of the segment's l on them."""
        rows = self.pieces[s][1]
        return (np.array([r[0] for r in rows]), np.array([[2 * r[1], 2 * r[1] + 1] for r in rows]),
                np.array([[r[2], r[3]] for r in rows]))

    def section_levels(self, s):
        """(number in the section, number in the mesh) of the metal levels of section s that carry copper."""
        names = self.mesh.layer_names
        return [(i, names.index(n)) for i, n in enumerate(self.st.section_stack(s).metals) if n in names]

    def local_fields(self, s, tri, q):
        """Int over triangle tri[j] of the D kernels of piece q[j] of section s: (pairs, 2) for its p and l."""
        m, sec = self.mesh, self.secs[s]
        seg, fn, _ = self.piece_data(s)
        out = np.zeros((tri.size, 2), complex)
        c = self.xy[seg[q]]
        near = np.hypot(*(m.centroid[tri] - c).T) < 12 * self.size[tri]  # 4: |dS| 2e-4 at 30 GHz (122 vias)
        for i, lev in self.section_levels(s):
            on = m.tri_layer[tri] == lev
            for sel, P, W in ((on & near, self.qp, self.qw), (on & ~near, m.centroid[:, None], m.area[:, None])):
                k = np.nonzero(sel)[0]
                for k in np.array_split(k, k.size // 200000 + 1):
                    if not k.size:
                        continue
                    p = P[tri[k]] - c[k][:, None]
                    rho = np.maximum(np.hypot(p[..., 0], p[..., 1]), self.rad[seg[q[k]]][:, None])
                    for a in range(2):
                        v = sec.D(fn[q[k], a][:, None], i, rho)
                        if self.box is not None:
                            v = v + sec.images(P[tri[k]] - self.org, c[k][:, None] - self.org, fn[q[k], a][:, None], level=i)
                        out[k, a] = (v * W[tri[k]]).sum(-1)
        return out

    def fields(self):
        """ID (nt, 2 nv): Int over each triangle of the D kernels (pulses, then linear functions). Call after kernels()."""
        nv, m = self.geom.nv, self.mesh
        ID = np.zeros((self.geom.nt, 2 * nv), complex)
        for s in self.pieces:
            seg, _, co = self.piece_data(s)
            tri = np.nonzero(np.isin(m.tri_layer, [lev for _, lev in self.section_levels(s)]))[0]
            for q in np.array_split(np.arange(seg.size), tri.size * seg.size // 2000000 + 1):
                if not tri.size or not q.size:
                    continue
                v = self.local_fields(s, np.tile(tri, q.size), np.repeat(q, tri.size)).reshape(q.size, tri.size, 2)
                ID[np.ix_(tri, seg[q])] += v[:, :, 0].T
                ID[np.ix_(tri, nv + seg[q])] += (co[q, 0, None] * v[:, :, 0] + co[q, 1, None] * v[:, :, 1]).T
        return ID

    def own(self, greens, KK, zs):
        """Zv (2 nv, 2 nv) without the charges at the copper: the currents among themselves and the wall loss."""
        return KK / (1j * greens.omega * EPS0) + self.wall_loss(zs)

    def wall_loss(self, zs):
        """(2 nv, 2 nv): loss of the barrels with surface impedance zs (or 0)."""
        if not zs:
            return 0.0
        r = zs * np.array([z1 - z0 for z0, z1 in self.geom.via_spans]) / (np.pi * np.array([v.drill for v in self.geom.vias]))
        return np.diag(np.r_[r, r / 3])

    def extended(self, greens, IVpad, zs=0.0):
        """Zb (2 nv, nb), Zv (2 nv, 2 nv): via rows of Z for the pulses, then the linear functions."""
        geom, inv_jwe = self.geom, 1 / (1j * greens.omega * EPS0)
        Zv = self.own(greens, self.kernels(greens.omega / (2 * np.pi)), zs)
        self.ID = ID = self.fields()
        # end charges on the pad triangles: p +1 at the top, -1 at the bottom; l +1 at both
        DD = np.hstack([geom.Dvia, np.abs(geom.Dvia)])
        Y = (geom.Cdiv.T @ IVpad.T).T
        Zb = inv_jwe * (DD.T @ Y + (geom.Cdiv.T @ ID).T)
        P = DD.T @ ID[geom.pad_tris]
        return Zb, Zv + inv_jwe * (DD.T @ IVpad[:, geom.pad_tris] @ DD + P + P.T)

    def rows(self, greens, IVpad, zs=0.0):
        """(Zvb, Zvv, U, S): via rows for the pulses and the Schur update Z -= U S^-1 U^T of the linear functions,
        U (nb + nv, n_lin)."""
        nv = self.geom.nv
        Zb, Zv = self.extended(greens, IVpad, zs)
        L = nv + np.nonzero(self.lin)[0]
        U = np.vstack([Zb[L].T, Zv[:nv][:, L]])
        self.schur = U, Zv[np.ix_(L, L)]
        return Zb[:nv], Zv[:nv, :nv], *self.schur

    def frill_columns(self, fm, greens, C, F):
        """C and F of antipad.FrillModel after the elimination of the linear functions. Call after rows() at the same
        frequency."""
        Cl = self.frill_coupling(fm, greens)
        U, S = self.schur
        X = np.linalg.solve(S, Cl)
        self.frill_x = X
        return C - U @ X, F + Cl.T @ X

    def opening_columns(self, B, Bl, Y):
        """B and Y of aperture.ApertureModel after the elimination of the linear functions, whose rows are Bl. Call after rows()
        and frill_columns() at the same frequency."""
        U, S = self.schur
        n = len(U)
        B, X = B.copy(), np.linalg.solve(S, Bl)
        B[:n] -= U @ X
        if len(B) > n:  # antipad frills
            B[n:] += self.frill_x.T @ Bl
        return B, Y - Bl.T @ X

    def frill_coupling(self, fm, greens):
        """Antipad frills and the linear functions (barrel charge next to a plane): (n_lin, nf), as C of
        antipad.FrillModel. Call after kernels() at the same frequency."""
        from .antipad import section_greens

        k0, nv = greens.omega / C0, self.geom.nv
        Cl = np.zeros((nv, fm.nf), complex)
        bmax, amin = max(fr["b"] for fr in fm.frills), min(fr["a"] for fr in fm.frills)
        cache = {}
        for k, fr in enumerate(fm.frills):
            o, nr, nodes = fm.offset[k], fr["nr"], fm.nodes[k]
            for sd, s, eps, _, _, plate in fm.sides[k]:
                if s not in self.pieces:
                    continue
                if (s, sd) not in cache:
                    sub = section_greens(greens, s)
                    kr, wk = fm._path(sub, eps, k0, 400.0 / amin, bmax)
                    cache[s, sd] = (kr, wk, *fm.piece_current(self.secs[s], sub, kr, sd, plate))
                kr, wk, pc, sp = cache[s, sd]
                key = (s, sd, tuple(nodes))
                if key not in cache:
                    cache[key] = fm.ring_spectra(kr, nodes) * (wk * kr / (2 * np.pi))
                    cache[key, "R"] = {}
                wt, Rs = cache[key], cache[key, "R"]
                rows = self.pieces[s][1]
                seg = np.array([r[0] for r in rows])
                dist = np.round(np.hypot(*(self.xy[seg] - np.asarray(fr["xy"])).T), 12)
                for d in np.unique(dist):
                    if d > fr["b"] + 15 * float(np.sum(self.secs[s].g.t)):
                        continue
                    if d not in Rs:
                        Rs[d] = (wt * _j0(kr * d)) @ pc.T  # (nr, functions)
                        Rs[d][0] += sp * (d <= nodes[0] * (1 + 1e-6))
                    R = Rs[d]
                    for q in np.nonzero(dist == d)[0]:
                        v, sn, c0, c1 = rows[q]
                        Cl[v, o:o + nr] += sd * (c0 * R[:, 2 * sn] + c1 * R[:, 2 * sn + 1])
        Cl += fm.lin_ends  # FrillModel.blocks ran just before at the same frequency
        if fm.uneven is not None:
            Cl += fm._uv[nv:]
        return Cl[self.lin]
