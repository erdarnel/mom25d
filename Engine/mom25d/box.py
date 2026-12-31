"""Rectangular shielding box: PEC side walls through the whole stack-up (Layout.add_box).

The open layered kernels g(rho) become, in a box 0 < x < a, 0 < y < b with PEC side walls (the waveguide-mode
expansion of e.g. Makarenko et al., arXiv:2605.18492, eqs 30-32, in mixed-potential form: our spectral gA~, gV~ give
their Z^xx, Z^yy, Z^xy to machine precision)

    G_V   = sum_{sx, sy = +-1} sx sy F_V(x - sx x', y - sy y')
    G_Axx = sum sy F_A(...),   G_Ayy = sum sx F_A(...)
    F(X, Y) = 1/(4ab) sum_{m, n = -inf..inf} g~(k_mn) e^{j (m pi X / a + n pi Y / b)}     (periodic: 2a x 2b)

i.e. the four terms are the source and its mirror images: an image is MINUS the mirrored basis function per reflection,
for current and charge alike, so the fill only mirrors source triangles.

F = g + D: g is the open kernel, already tabulated with its singularity in closed form; D (all the other images) is
smooth on the cell |X| <= a, |Y| <= b. D is found without any slowly converging sum by a spectral filter

    W(k) = e^{-u} sum_{n < 6} u^n / n!,  u = (k / 2E)^2:      D = [mode sum of W g~] - [Sommerfeld integral of W g~].

What is dropped, the images of the (1 - W) part, is local: 1 - W ~ u^6 / 720 vanishes at the poles and branch points of
g~, and E is large enough for the rest (~ e^{-(E R)^2}) at the nearest image.

Box resonances are the modes for which g~(k_mn) has a pole, so they are in the solution. Vias: the parallel-plate TEM
wave gets the same treatment, evanescent and quasi-static parts get their nearest images.
"""

import dataclasses

import numpy as np
from scipy.ndimage import spline_filter
from scipy.special import hankel2

from .bessel import j0, jv
from .constants import MU0
from .greens import _gauss_panels

NF = 6  # terms of the filter
UMAX = 45.0  # W(UMAX) ~ 1e-13
PAD = 12  # grid nodes beyond the largest argument used (the spline's end condition decays 0.27 per node)
SIGNS = ((1, 1), (-1, 1), (1, -1), (-1, -1))


def _filter(k, E):
    u = (k / (2 * E)) ** 2
    s = t = np.ones_like(u)
    for n in range(1, NF):
        t = t * u / n
        s = s + t
    return np.exp(-u) * s


class BoxTable:
    """D(X, Y) = F - g of spectral functions spec(kr) -> (nf, K) on a grid, as cubic B-spline coefficients.

    kp: largest wavenumber of the poles / branch points; k0: smallest medium wavenumber (path lift). odd: functions that are
    only used in the sum over sx sy (charges, vertical currents), where the modes with m = 0 or n = 0 cancel."""

    def __init__(self, spec, a, b, kp, k0, reach=1.1, odd=()):
        self.a, self.b = a, b
        s = min(a, b)
        E = max(2.24 * kp, 7.0 / ((1.8 - reach) * s))  # nearest dropped image: 2 - reach - PAD h / s
        kmax = 2 * E * np.sqrt(UMAX)
        self.h = h = min(2 * np.pi / kp / 60, s / 60)
        nx, ny = (int(np.ceil(reach * q / h)) + PAD + 1 for q in (a, b))
        X, Y = h * np.arange(nx), h * np.arange(ny)
        # modes
        kx = np.pi / a * np.arange(int(kmax * a / np.pi) + 1)
        ky = np.pi / b * np.arange(int(kmax * b / np.pi) + 1)
        K = np.hypot(kx[:, None], ky[None])
        # m = n = 0 cancels in the four-term sums (any finite value will do; g~V is 0/0 there)
        K[0, 0] = 1e-2 * np.pi / max(a, b)
        on = K <= kmax
        G = spec(K[on].astype(complex)) * _filter(K[on], E)
        # Modes that cancel in the four-term sum may have any finite value: keep them off their poles. Else what the table and
        # the quadrature leave of them is a false resonance (|dS| 3e-3 at the TM20 frequency of a 20 x 12 mm box)
        pole = ((np.arange(kx.size)[:, None] == 0) | (np.arange(ky.size)[None] == 0))[on] & (K[on] < 1.5 * kp)
        if len(odd) and pole.any():
            k15 = np.array([1.5 * kp])
            G[np.ix_(list(odd), np.nonzero(pole)[0])] = (spec(k15.astype(complex)) * _filter(k15, E))[list(odd)]
        nf = len(G)
        em = np.where(np.arange(kx.size) > 0, 2.0, 1.0)
        en = np.where(np.arange(ky.size) > 0, 2.0, 1.0)
        cx = np.cos(np.outer(X, kx)) * em
        cy = np.cos(np.outer(ky, Y)) * en[:, None]
        # Sommerfeld integral of the filtered kernel, lifted over the poles
        rmax = np.hypot(X[-1], Y[-1])
        T = 1.3 * kp + k0
        lift = min(0.5 * k0, 1.0 / rmax)
        t, w = _gauss_panels(0.0, T, int(np.clip(np.ceil(2 * T / lift), 100, 3000)), 12)
        k1 = t + 1j * lift * np.sin(np.pi * t / T)
        w1 = w * (1 + 1j * lift * np.pi / T * np.cos(np.pi * t / T))
        k2, w2 = _gauss_panels(T, kmax, int(np.ceil((kmax - T) / min(np.pi / rmax, E))), 8)
        # the filtered kernel varies on the scale 1 / (2 E sqrt(NF)) near r = 0, on that of D beyond ~8 / E
        r1 = min(8 / E, rmax)
        r = np.linspace(0, r1, int(np.ceil(r1 * 2 * E * np.sqrt(NF) / 0.08)) + 1)
        if rmax > r1:
            r = np.r_[r, np.linspace(r1, rmax, int(np.ceil((rmax - r1) / (0.25 * h))) + 1)[1:]]
        low = np.zeros((r.size, nf), complex)
        for k, wt, bes in ((k1, w1, lambda q: jv(0, q)), (k2, w2, lambda q: j0(q))):
            C = (spec(k.astype(complex)) * _filter(k, E) * wt * k / (2 * np.pi)).T
            step = max(1, int(4e6 // k.size))
            for s0 in range(0, r.size, step):
                low[s0:s0 + step] += bes(np.outer(r[s0:s0 + step], k)) @ C
        from scipy.interpolate import CubicSpline

        lowf = CubicSpline(r, low)(np.hypot(X[:, None], Y[None]))
        self.c = np.empty((nx, ny, nf), complex)
        for f in range(nf):
            M = np.zeros(K.shape, complex)
            M[on] = G[f]
            D = cx @ M @ cy / (4 * a * b) - lowf[..., f]
            self.c[..., f] = (spline_filter(D.real, 3, mode="mirror")
                              + 1j * spline_filter(D.imag, 3, mode="mirror"))

    def __call__(self, X, Y):
        """D at |X| <= 1.1 a, |Y| <= 1.1 b, (..., nf)."""
        X, Y = np.broadcast_arrays(np.abs(np.asarray(X, float)), np.abs(np.asarray(Y, float)))
        out = 0.0
        ix, wx = _bspline(X / self.h)
        iy, wy = _bspline(Y / self.h)
        for p in range(4):
            for q in range(4):
                out = out + (wx[p] * wy[q])[..., None] * self.c[np.abs(ix + p), np.abs(iy + q)]
        return out

    def component(self, X, Y, comp):
        """D[..., comp] at |X| <= 1.1 a, |Y| <= 1.1 b: compiled, and without the other components."""
        from . import _fast

        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
        if not _fast.ENABLED:
            return self(X, Y)[..., comp]
        return _fast.box_component(self.c, self.h, X.ravel(), Y.ravel(), comp).reshape(X.shape)


def _bspline(t):
    i = np.floor(t).astype(int)
    f = t - i
    g = 1 - f
    return i - 1, (g ** 3 / 6, 2 / 3 - f * f * (1 - 0.5 * f), 2 / 3 - g * g * (1 - 0.5 * g), f ** 3 / 6)


class BoxedGreens:
    """The open kernels of `greens` (GroundedSlabGreens / LayeredGreens / SectionedGreens) inside a box
    (x0, y0, x1, y1). `pair` stays the open kernel; `table(i, j)` holds [D_A, D_V, D_W]."""

    def __init__(self, greens, box, reach=1.1):
        self.reach = reach  # largest |X| / a used: 1 + cell / min(a, b)
        self.open = greens
        self.box = tuple(float(c) for c in box)
        self.a, self.b = self.box[2] - self.box[0], self.box[3] - self.box[1]
        self._tab = {}
        self._tem = {}

    def __getattr__(self, name):  # omega, k0, h, levels, pair, via_sections, ...
        if name == "open":
            raise AttributeError(name)
        return getattr(self.open, name)

    def _sub(self, i, j):
        """(spectral greens, local level indices) or None for levels in different stack sections."""
        g = self.open
        if hasattr(g, "sec"):
            if g.sec[i] != g.sec[j]:
                return None
            s = g._sub[g.sec[i]]
            return s, s.index(g.levels[i]), s.index(g.levels[j])
        return g, i, j

    def table(self, i, j):
        g = self.open
        if hasattr(g, "index"):
            i, j = g.index(i), g.index(j)
        if (i, j) in self._tab:
            return self._tab[i, j]
        sub = self._sub(i, j)
        if sub is None:
            self._tab[i, j] = None
            return None
        s, li, lj = sub
        single = not hasattr(s, "kk")  # GroundedSlabGreens
        kk = np.array([s.k1]) if single else s.kk
        zs = s.zs_ground

        def spec(kr):
            G = np.array(s.spectral(kr)) if single else np.stack([q[li, lj] for q in s.spectral(kr)])
            if zs:  # loss of floor and cover: the transform of the open kernels' spatial term
                G[0] = G[0] + zs / (1j * s.omega * MU0) * (np.exp(-kr * 2 * s.h) if single else s.plane_loss_spectral(li, lj, kr))
            return G

        kp = max(np.abs(kk).max(), s.k0)
        self._tab[i, j] = BoxTable(spec, self.a, self.b, kp, s.k0, self.reach, odd=(1, 2))
        return self._tab[i, j]

    # ------------------------------------------------------------------ vias
    def local(self, xy):
        return np.asarray(xy, float) - np.array(self.box[:2])

    def image_offsets(self, xy, shifts=1):
        """[(sign, rho (n, n)), ...] between points and the mirror images of all points (the points
        themselves excluded), `shifts` box periods to each side."""
        p = self.local(xy)
        out = []
        for sx, sy in SIGNS:
            dx = p[:, None, 0] - sx * p[None, :, 0]
            dy = p[:, None, 1] - sy * p[None, :, 1]
            for m in range(-shifts, shifts + 1):
                for n in range(-shifts, shifts + 1):
                    if (sx, sy, m, n) != (1, 1, 0, 0):
                        out.append((sx * sy, np.hypot(dx + 2 * m * self.a, dy + 2 * n * self.b)))
        return out

    def tem(self, k, xy, rho_self):
        """Box version of H0(2)(k rho) / 4j, the 2-D (parallel-plate TEM) kernel, between vertical currents at
        points xy; rho_self (n, n): direct distances with the wire radius on the diagonal."""
        k = complex(k)
        if k not in self._tem:
            self._tem[k] = BoxTable(lambda kr: 1 / (kr ** 2 - k ** 2)[None], self.a, self.b, abs(k), self.open.k0, odd=(0,))
        D = self._tem[k]
        p = self.local(xy)
        out = hankel2(0, k * rho_self) / 4j
        for sx, sy in SIGNS:
            dx = np.abs(p[:, None, 0] - sx * p[None, :, 0])
            dy = np.abs(p[:, None, 1] - sy * p[None, :, 1])
            dx, dy = np.where(dx > self.a, 2 * self.a - dx, dx), np.where(dy > self.b, 2 * self.b - dy, dy)
            t = D(dx, dy)[..., 0]
            if (sx, sy) != (1, 1):
                t = t + hankel2(0, k * np.hypot(dx, dy)) / 4j
            out = out + sx * sy * t
        return out

    # ---------------------------------------------------------- line voltage
    def line_voltage_kernel(self, i, j, r, pts):
        """gW of the box minus the open gW between observers r (M, 2) on level i and points pts (..., 2)."""
        tab, pr = self.table(i, j), self.pair(i, j)
        r, p = self.local(r), self.local(pts)
        r = r.reshape((1,) * (p.ndim - 1) + (-1, 2))
        out = 0.0
        for sx, sy in SIGNS:
            dx = np.abs(r[..., 0] - sx * p[..., None, 0])
            dy = np.abs(r[..., 1] - sy * p[..., None, 1])
            dx, dy = np.where(dx > self.a, 2 * self.a - dx, dx), np.where(dy > self.b, 2 * self.b - dy, dy)
            t = tab.component(dx, dy, 2)
            if (sx, sy) != (1, 1):
                R = np.hypot(dx, dy)
                t = t + pr.smooth_w(R) + pr.cW / (4 * np.pi * np.sqrt(R * R + pr.dz ** 2))
            out = out + sx * sy * t
        return out


# --------------------------------------------------------------------- fill
def add_box_terms(vals, IV, geom, greens, lt, pb, near_factor=3.0, far_factor=10.0):
    """Add the box terms (images with the open kernel, and D for all four classes) to a block of half-basis
    entries vals (npb, 3, Nt, 3) and IV (npb, Nt) of test triangles pb on mesh layer lt, as _fast.chunk_vals."""
    from . import _fast

    omega = greens.omega
    from .constants import EPS0

    o = np.array(greens.box[:2])
    if getattr(geom, "_box_src", None) is None:
        cen = geom.V.mean(1)
        geom._box_src = (geom.V - o, geom.qpts - o, geom.mpts - o, cen - o)
    V, q7, q3, cen = geom._box_src
    for ls in range(len(geom.levels)):
        src = np.nonzero(geom.tri_layer == ls)[0]
        tab = greens.table(lt, ls)
        if not src.size or tab is None:
            continue
        pr = greens.pair(lt, ls)
        x, c = _fast.spline_data(pr)
        _fast.box_vals(vals, IV, pb, src, V, geom.cA, geom.cV, q7, geom.qw, q3, geom.mw, cen, geom.fw[:, 0],
                       geom.size, x, c, complex(pr.cA), complex(pr.cV), float(pr.dz), tab.c, tab.h, greens.a, greens.b,
                       1j * omega * MU0, 1 / (1j * omega * EPS0), near_factor, far_factor)


# ------------------------------------------------------------------- ports
NEIGHBOURS = 3.0  # wall ports closer than this many distances to the nearest plane are calibrated together (0.1 fF left there)


def port_capacitances(solver, ports):
    """Capacitance matrix [F] of the delta gaps of these internal ports (0 for all but box ports): its product with the port
    voltages is the current to be taken off. Ports side by side on one wall are calibrated together (decision 92)."""
    n, box, st = len(ports), solver.box, solver.stack
    C = np.zeros((n, n), complex)
    todo = [k for k, p in enumerate(ports) if p["kind"] == "box" and p.get("deembed")]

    def place(k):
        """(wall, position along it, half width, height of the level, its distance to the nearest plane)"""
        p = ports[k]
        d = [abs(p["at"][a % 2] - box[a]) for a in range(4)]
        wall, z = int(np.argmin(d)), st.level_z(p["layer"])
        h = min(z, float(st.z[-1]) - z) if st.top == "pec" else z
        return wall, p["at"][1 - wall % 2], p["width"] / 2, z, h

    at = {k: place(k) for k in todo}
    while todo:
        group = [todo.pop(0)]
        for a in group:  # grows while it is gone through
            for b in list(todo):
                (wa, ya, ha, za, da), (wb, yb, hb, zb, db) = at[a], at[b]
                if wa == wb and max(abs(ya - yb) - ha - hb, 0.0) < NEIGHBOURS * max(da, db) and abs(za - zb) < NEIGHBOURS * max(da, db):
                    group.append(b)
                    todo.remove(b)
        C[np.ix_(group, group)] = port_capacitance(solver, [ports[k] for k in group])
    return C


def port_capacitance(solver, ports, length=None):
    """Capacitance matrix [F] (complex: dielectric loss) of the delta gaps of box ports on one wall, from two sets of straight
    lines of the ports' widths from wall to wall in the same stack and cross-section, one twice as long: with T the chain
    matrices, T1 T2^-1 T1 is the product of the gaps alone, [[1, 0], [2 Y, 1]] (the double-delay method). The gap's field is
    much smaller than a wavelength, so one low frequency is enough: C falls by 3 % up to 20 GHz (0.55 mm line, 0.254 mm of
    eps_r 3.66)."""
    from .mesh import Layout
    from .solver import Solver

    mesh, box, n = solver.mesh, solver.box, len(ports)
    st = dataclasses.replace(solver.stack, sigma=None, layers=[dataclasses.replace(d, f_ref=None) for d in solver.stack.layers])
    out = np.zeros((n, n), complex)
    cells = getattr(mesh, "cells", None)
    if cells is None:
        return out
    at0, w0 = np.array(ports[0]["at"]), ports[0]["width"]
    ax = 0 if min(abs(at0[0] - box[0]), abs(at0[0] - box[2])) < 1e-3 * w0 else 1  # the lines run along this axis
    lo, B = box[1 - ax], box[3 - ax] - box[1 - ax]
    lines, size = [], []
    for k, port in enumerate(ports):
        at, w = np.array(port["at"]), port["width"]
        y = at[1 - ax] - lo
        if y - w / 2 < 1e-3 * w or y + w / 2 > B - 1e-3 * w:  # copper from side wall to side wall: no line to calibrate with
            continue
        # cells at the wall: they set the capacitance (+12 fF for half the size, where the whole is 52 fF)
        li = mesh.layer_names.index(port["layer"])
        e = np.nonzero(mesh.on_box & (mesh.edge_layer == li) & (np.abs(mesh.edge_mid[:, ax] - at[ax]) < 1e-3 * w)
                       & (np.abs(mesh.edge_mid[:, 1 - ax] - at[1 - ax]) < w / 2))[0]
        tri = np.nonzero((mesh.tri_basis[..., None] == e).any((1, 2)))[0]
        size.append(np.median(np.abs(mesh.verts[tri][..., ax] - at[ax]).max(1)))
        lines.append((k, y, w, port["layer"]))
    if not lines:
        return out
    d = min(size)
    H = float(st.z[-1]) if st.top == "pec" else np.inf
    if length is None:
        length = max(3 * min(B, H) / np.pi, 6 * d, 2 * max(q[2] for q in lines))
    kw = dict(cells)
    if kw["edge_cell"] is None and d > 0.7 * kw["max_cell"]:
        kw["max_cell"] = d
    else:
        kw["edge_cell"] = d
    er = max(abs(q.eps_r) for q in st.layers)
    f = np.array([3e8 / np.sqrt(er) / (40 * length)])
    m = len(lines)
    T = []
    for L in (length, 2 * length):
        lay = Layout()
        lay.add_box(0.0, 0.0, *((L, B) if ax == 0 else (B, L)))
        for _, y, w, name in lines:
            p, q = (0.0, max(y - w / 2, 0.0)), (L, min(y + w / 2, B))
            lay.add_rect(*(p + q if ax == 0 else p[::-1] + q[::-1]), layer=name)
        for x in (0.0, L):
            for k, y, w, name in lines:
                lay.add_box_port(f"{k} {x}", (x, y) if ax == 0 else (y, x), w, name, deembed=False)
        S = Solver(lay.mesh(**{**kw, "max_cell": min(kw["max_cell"], 0.15 * min(length, B))}), st, verbose=False).sweep(f, interp=None).S[0]
        Y = np.linalg.solve(np.eye(2 * m) + S, np.eye(2 * m) - S) / 50
        b = -np.linalg.inv(Y[m:, :m])
        a, c = b @ Y[m:, m:], Y[:m, :m] @ b
        T.append(np.block([[a, b], [Y[:m, m:] + Y[:m, :m] @ a, c]]))
    X = T[0] @ np.linalg.solve(T[1], T[0])
    C = X[m:, :m] / (4j * np.pi * f[0])
    C = 0.5 * (C + C.T)
    k = [q[0] for q in lines]
    out[np.ix_(k, k)] = C.real if st.lossless else C
    return out
