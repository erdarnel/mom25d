"""Closed shielding box: matrix and port voltages between a few exact fills (decision 65).

Without a radiating top every kernel of the box is a sum of modes, each a function of x = w^2 whose only poles are the box
resonances x_p. So, with q(x) = prod (1 - x / x_p) over the resonances in and near the band, q times

    A = (magnetic part of Z) / jw,   K = <div f, gV div f'>,   W = port voltage per triangle charge

is smooth, and a polynomial in x through a few fills gives it at every other frequency:

    Z = jw A + K / (jw eps0) + Zs G + Zs,floor M        (Zs terms: conductor loss, exact at every frequency; G, M constant).

The kernels are known mode by mode in closed form, so the error of the interpolation is worked out before anything is
filled: number of fills, number of poles, and the frequencies that still need a fill of their own (error above TOL).
A and K are interpolated apart, so a loop current keeps no charge.

Full-wave vias (viawave.py): jw Z of their rows is a function of x with the same poles. It is interpolated as a whole, before the
linear functions are eliminated (that step is not linear in Z), with the same weights, so loops through vias keep no charge either.
"""

import numpy as np

from .backref import BackRef
from .constants import C0, EPS0
from .freqinterp import _available_memory
from .sheetloss import gram_loss


def _light_greens(sub_stack, levels, freq):
    """LayeredGreens without its tables: spectral() only."""
    from .layered import LayeredGreens

    g = object.__new__(LayeredGreens)
    g.stack, g.levels = sub_stack, levels
    g.k0 = 2 * np.pi * freq / C0
    g.il = np.array([sub_stack.metals[n] for n in levels])
    g.epsc = np.array([d.eps_r * (1 - 1j * d.tand) for d in sub_stack.layers])
    g.kk = g.k0 * np.sqrt(g.epsc)
    g.t = np.array([d.t for d in sub_stack.layers])
    return g


def _admittance(eps, t, li, k0, kr, tm):
    """Total TE / TM admittance at interface li between PEC floor and cover, times u-free factors: zero at a resonance."""
    u = np.sqrt(kr ** 2 - np.multiply.outer(eps, np.asarray(k0) ** 2) + 0j)
    e = eps.reshape((-1,) + (1,) * np.ndim(k0))
    u = np.where(u == 0, 1e-9 * kr, u)
    y = e / u if tm else u
    T = np.tanh(u * t.reshape(e.shape))
    dn = y[0] / T[0]
    for k in range(1, li):
        dn = y[k] * (dn + y[k] * T[k]) / (y[k] + dn * T[k])
    up = y[-1] / T[-1]
    for k in range(len(t) - 2, li - 1, -1):
        up = y[k] * (up + y[k] * T[k]) / (y[k] + up * T[k])
    return dn + up


def box_modes(stack, a, b, fmax):
    """Resonances up to fmax of a box a x b [m] with this closed stack (no inner planes): sorted [(f, m, n, "TM" / "TE")], f [Hz]
    complex when a dielectric has loss."""
    epsc = np.array([d.eps_r * (1 - 1j * d.tand) for d in stack.layers])
    eps, t = epsc.real, np.array([d.t for d in stack.layers])
    out = []
    err = np.seterr(divide="ignore", invalid="ignore")  # bisection may end on a pole of the admittance
    k0 = np.linspace(0.01, 1, 1200) * 2 * np.pi * fmax / C0
    kmax = k0[-1] * np.sqrt(eps.max())
    for m in range(int(kmax * a / np.pi) + 1):
        for n in range(int(kmax * b / np.pi) + 1):
            kr = np.pi * np.hypot(m / a, n / b)
            if m + n == 0 or kr > kmax:
                continue
            for tm in ((True, False) if m and n else (False,)):
                found = []
                for li in range(1, len(t)):  # a mode can have its null at one interface
                    d = _admittance(eps, t, li, k0, kr, tm).real
                    for i in np.nonzero(d[1:] * d[:-1] < 0)[0]:
                        lo, hi, s = k0[i], k0[i + 1], np.sign(d[i])
                        for _ in range(50):
                            mid = 0.5 * (lo + hi)
                            if np.sign(_admittance(eps, t, li, mid, kr, tm).real) == s:
                                lo = mid
                            else:
                                hi = mid
                        # a zero, not a pole of the admittance
                        if abs(_admittance(eps, t, li, lo, kr, tm)) < abs(d[i]) + abs(d[i + 1]) and all(
                                abs(lo - q) > 1e-6 * lo for q in found):
                            found.append(lo)
                            p, dp = lo + 0j, 1e-6 * lo
                            if np.any(epsc.imag):  # Newton from the lossless resonance
                                for _ in range(8):
                                    F, F1 = (_admittance(epsc, t, li, q, kr, tm) for q in (p, p + dp))
                                    p = p - F * dp / (F1 - F)
                            f = p * C0 / (2 * np.pi)
                            out.append((complex(f) if np.any(epsc.imag) else float(f.real), m, n, "TM" if tm else "TE"))
    np.seterr(**err)
    return sorted(out, key=lambda q: abs(q[0]))


class _ViaRows:
    """Stands in for a ViaWave in assemble(): keeps the via rows of a lossless wall apart, nothing eliminated."""

    def __init__(self, wave):
        self.wave = wave

    def rows(self, greens, IVpad, zs=0.0):
        nv, nb = self.wave.geom.nv, self.wave.geom.nb
        self.Zb, self.Zv = self.wave.extended(greens, IVpad)
        return np.zeros((nv, nb), complex), np.zeros((nv, nv), complex), np.zeros((nb + nv, 0), complex), np.zeros((0, 0), complex)


class _At:
    """What a sweep needs of a kernel object at an interpolated frequency."""

    def __init__(self, freq):
        self.freq, self.omega = freq, 2 * np.pi * freq
        self.k0 = self.omega / C0


class BoxInterp:
    solver = BackRef()
    TOL = 1e-4  # largest error of a mode's kernel relative to the largest mode (0: always fill). |dS| comes out about as large or less
    NOISE = 1e-6  # error of a fill itself, multiplied by the sum of the weights
    VIA_TOL = 1e-2  # the same for the via kernels, relative to their change from the static ones (inductance of loops through vias)
    BESIDE = 1e-3  # distance (in w^2) of a fill from a resonance
    MAX_FILLS = 20
    MEMORY = 0.4  # part of the available memory the fills may take

    def __init__(self, solver):
        self.solver, self.data = solver, None
        self.fills = self.used = 0

    @staticmethod
    def why_not(solver):
        """None, or why every frequency of this model is filled."""
        m, st = solver.mesh, solver.stack
        if solver.box is None or solver.method != "dense":
            return "no shielding box"
        if st.top != "pec":
            return "box open at the top"
        if getattr(m, "n_frills", 0) or getattr(m, "n_ap", 0) or st.planes:
            return "inner planes"
        if m.n_vias and not solver.vias_full:
            return "quasi-static vias"
        if st.dispersive:
            return "permittivity changes with frequency"
        return None

    # ---------------------------------------------------------------- plan
    def _nodes(self, x, n, xp):
        """n values of w^2 for the fills: Chebyshev points, with one of them moved next to every resonance in the band. Without
        that the small errors of the fills come out multiplied by 1 / q near a resonance (|dS| 1e-3 at 0.3 %, 1e-2 at 0.1 %)."""
        c = np.cos(np.pi * (np.arange(n) + 0.5) / n) / np.cos(np.pi / 2 / n)
        out, free = 0.5 * (x[0] + x[-1]) - 0.5 * (x[-1] - x[0]) * c, list(range(n))
        for p in np.real(xp):
            if x[0] < p < x[-1] and free:
                i = min(free, key=lambda k: abs(out[k] - p))
                free.remove(i)
                out[i] = p * (1 - self.BESIDE)
        return np.sort(out)

    @staticmethod
    def _q(x, xp):
        return np.prod(1 - np.asarray(x)[..., None] / xp, -1) if len(xp) else np.ones(np.shape(x))

    def _weights(self, x, nodes, xp):
        """(len(x), n): value at x = weights @ values at the nodes."""
        L = np.ones((np.size(x), len(nodes)), complex)
        for i, z in enumerate(nodes):
            for k, y in enumerate(nodes):
                if k != i:
                    L[:, i] *= (np.ravel(x) - y) / (z - y)
        return L * self._q(nodes, xp) / self._q(np.ravel(x), xp)[:, None]

    def _kernels(self, freqs):
        """(len(freqs), kernels, modes): the spectral kernels of all level pairs at the box's lowest modes. Charges see the
        modes with m and n >= 1 only (sin sin), so gV and gW are 0 at the others."""
        s = self.solver
        kb = 2 * np.pi * self.fmax / C0 * np.sqrt(max(d.eps_r for d in s.stack.layers))
        a, b = s.box[2] - s.box[0], s.box[3] - s.box[1]
        kmax = 2 * kb + 4 * np.pi / min(a, b)
        m, n = np.arange(int(kmax * a / np.pi) + 1), np.arange(int(kmax * b / np.pi) + 1)
        k = np.hypot(m[:, None] * np.pi / a, n[None] * np.pi / b).ravel()
        sinsin = ((m[:, None] > 0) & (n[None] > 0)).ravel()
        on = (k > 0) & (k <= kmax)
        k, sinsin = k[on], sinsin[on]
        out = []
        for f in freqs:
            G = _light_greens(s.stack, s.mesh.layer_names, f).spectral(k)
            out.append(np.concatenate([g.reshape(-1, k.size) * (sinsin if i else 1) for i, g in enumerate(G)]))
        return np.array(out)

    def _via_kernels(self, freqs):
        """The same for the kernels of the full-wave vias (None without vias)."""
        s = self.solver
        if not s.mesh.n_vias:
            return None
        from .viawave import SectionKernels

        a, b = s.box[2] - s.box[0], s.box[3] - s.box[1]
        kmax = 4 * np.pi * self.fmax / C0 * np.sqrt(max(d.eps_r for d in s.stack.layers)) + 4 * np.pi / min(a, b)
        k = np.pi * np.hypot(np.arange(1, int(kmax * a / np.pi) + 2)[:, None] / a, np.arange(1, int(kmax * b / np.pi) + 2)[None] / b).ravel()
        k = k[(k <= kmax) | (k == k.min())].astype(complex)
        spans = s.via_wave().pieces[0][0]
        return np.array([SectionKernels(f, s.stack, spans, None)._spectral(k) for f in freqs])

    def errors(self, freqs, nodes, xp, exact, via=None):
        """Interpolation error at freqs: largest over kernels and modes, relative to the kernel's largest mode, plus the
        error of the fills."""
        x = (2 * np.pi * np.asarray(freqs)) ** 2
        V = self._kernels(np.sqrt(nodes) / (2 * np.pi))
        w = self._weights(x, nodes, xp)
        Y = np.tensordot(w, V, 1)
        err = self.NOISE * np.abs(w).sum(1) + (np.abs(Y - exact).max(2) / np.maximum(np.abs(exact).max(2), 1e-300)).max(1)
        if via is not None:
            E = np.abs(np.tensordot(w, self._via_kernels(np.sqrt(nodes) / (2 * np.pi)), 1) - via).max(2)
            size, change = np.abs(via).max(2), np.abs(via - self.via0).max(2)
            size, change = (np.maximum(v, 1e-6 * v.max(1, keepdims=True)) for v in (size, change))  # some kernels are zero but for rounding
            err = np.maximum(err, np.maximum((E / size).max(1), (E / change).max(1) * self.TOL / self.VIA_TOL))
        return err

    def plan(self, freqs, adaptive=False):
        """Choose fills and poles for the sweep's frequencies; False if exact fills are as fast."""
        s, f = self.solver, np.unique(np.asarray(freqs, float))
        if self.TOL <= 0 or len(f) < 8 or f[0] <= 0:
            return False
        self.fmax = f[-1]
        a, b = s.box[2] - s.box[0], s.box[3] - s.box[1]
        modes = [q[0] for q in box_modes(s.stack, a, b, 2.0 * f[-1])]
        ec = [d.eps_r * (1 - 1j * d.tand) for d in s.stack.layers]
        if s.mesh.n_vias and np.ptp(ec) == 0:  # one dielectric: the modes with a vertical field only, which vias excite and flat copper does not
            m = np.arange(1, 2 + int(4 * f[-1] / C0 * np.sqrt(ec[0].real) * max(a, b)))[:, None]
            v = (C0 / 2 / np.sqrt(ec[0]) * np.hypot(m / a, m.T / b)).ravel()
            modes = sorted(modes + [q if ec[0].imag else q.real for q in v if abs(q) < 2.0 * f[-1]], key=abs)
        inband = sum(abs(q) <= f[-1] for q in modes)
        t = f if len(f) <= 60 else f[np.unique(np.linspace(0, len(f) - 1, 60).astype(int))]
        exact, best = self._kernels(t), None
        via = self._via_kernels(t)
        self.via0 = None if via is None else self._via_kernels([1e-3 * f[0]])[0]
        x = (2 * np.pi * f) ** 2
        solved = min(len(f), 12) if adaptive else len(f)  # frequencies that will be solved
        for n in range(3, self.MAX_FILLS + 1):
            for k in range(inband, min(inband + 3, len(modes)) + 1) if n > inband else ():
                xp = (2 * np.pi * np.array(modes[:k])) ** 2
                nodes = self._nodes(x, n, xp)
                if np.diff(nodes).min() < 1e-6 * nodes[0]:
                    continue
                e = self.errors(t, nodes, xp, exact, via)
                cost = n + np.mean(e > self.TOL) * solved
                if best is None or (cost, e.max()) < best[:2]:
                    best = cost, e.max(), nodes, xp
        if best[0] > 0.7 * solved:
            return False
        N, nt = s.geometry().nb, len(s.mesh.tris)
        npt = sum(len(p.vpts) for p in s.pm)
        self.real = not any(d.tand for d in s.stack.layers)
        size = (8 if self.real else 16) * (2 * N * N + npt * nt)
        if (len(best[2]) + 1) * size + 16 * nt * nt > self.MEMORY * _available_memory():
            return False
        self.nodes, self.xp = best[2:]
        self.f, self.err = f, (self.errors(f, self.nodes, self.xp, exact, via) if len(t) == len(f) else
                             self.errors(f, self.nodes, self.xp, self._kernels(f), self._via_kernels(f)))
        return True

    def covers(self, f):
        i = np.searchsorted(self.f, f)
        return i < len(self.f) and self.f[i] == f and self.err[i] <= self.TOL

    # --------------------------------------------------------------- fills
    def _pieces(self, f, floor=False):
        """A, K, W at one frequency; with floor also the loss of the ground plane per ohm of its surface impedance."""
        from .box import BoxedGreens
        from .solver import assemble

        s, geom = self.solver, self.solver.geometry()
        w, nt = 2 * np.pi * f, geom.nt
        g = BoxedGreens(s._open_greens(f, ground_loss=False), s.box, s._box_reach)
        IV = np.empty((nt, nt), complex)
        rows = _ViaRows(s.via_wave()) if geom.nv else None
        Z = assemble(s.mesh, g, 0.0, geom=geom, charges=IV, wave=rows)[:geom.nb, :geom.nb]
        P = geom.Cdiv
        K = P.T @ (P.T @ (0.5 * (IV + IV.T))).T
        del IV
        K = 0.5 * (K + K.T)
        W = [s.line_voltage(g, None, pm.vpts, p.layer) for pm, p in zip(s.pm, s.ports)]
        W = np.concatenate(W) if W else np.zeros((0, nt), complex)
        M = None
        if floor:
            gl = BoxedGreens(s._open_greens(f), s.box, s._box_reach)
            M = ((assemble(s.mesh, gl, 0.0, geom=geom, wave=rows and _ViaRows(rows.wave))[:geom.nb, :geom.nb] - Z)
                 / s.stack.surface_impedance(f)).real
        A = (Z - K / (1j * w * EPS0)) / (1j * w)
        out = [A, K, W]
        if rows is not None:
            out += [1j * w * rows.Zb, 1j * w * rows.Zv]
        return [y.real.copy() if self.real else y for y in out], M

    def fill(self):
        fl = np.sqrt(self.nodes) / (2 * np.pi)
        st = self.solver.stack
        floor = bool(st.ground_loss and st.sigma)
        self.floor, self.data = None, []
        for i, f in enumerate(fl):
            d, M = self._pieces(f, floor and i == len(fl) - 1)
            self.data.append(d)
            self.floor = M if M is not None else self.floor
            self.fills += 1
        if self.solver.verbose:
            print(f"  box: {len(fl)} fills, {len(self.xp)} resonances taken out, {np.mean(self.err <= self.TOL):.0%} of the "
                  f"frequencies interpolated (kernel error <= {self.err[self.err <= self.TOL].max():.0e})", flush=True)

    def greens(self, f):
        return _At(f)

    def _sum(self, f, k):
        c = self._weights(np.array([(2 * np.pi * f) ** 2]), self.nodes, self.xp)[0]
        c = c.real if self.real else c
        out = c[0] * self.data[0][k]
        for ci, d in zip(c[1:], self.data[1:]):
            out += ci * d[k]
        return out

    def impedance(self, f):
        """Z at f (complex128), as Solver.impedance."""
        if self.data is None:
            self.fill()
        self.used += 1
        s, w = self.solver, 2 * np.pi * f
        A, K = self._sum(f, 0), self._sum(f, 1)
        if self.real:
            Z = np.zeros(A.shape, complex)
            Z.imag = w * A - K / (w * EPS0)
        else:
            Z = 1j * w * A + K / (1j * w * EPS0)
        zs, _ = s._zs(f)
        if np.any(zs):
            gram = s.geometry().gram
            np.add.at(Z, gram[:2], gram_loss(zs, gram))
        if self.floor is not None:
            Z += s.stack.surface_impedance(f) * self.floor
        return Z if len(self.data[0]) == 3 else self._with_vias(Z, f)

    def _with_vias(self, Z, f):
        """Z with the rows of the via segments, as assemble() and ViaWave.rows() leave it."""
        s, jw = self.solver, 2j * np.pi * f
        wave, geom = s.via_wave(), s.geometry()
        nb, nv = geom.nb, geom.nv
        Zb, Zv = self._sum(f, 3) / jw, self._sum(f, 4) / jw
        Zv = 0.5 * (Zv + Zv.T) + wave.wall_loss(s._zs(f)[1])
        L = nv + np.nonzero(wave.lin)[0]
        out = np.empty((nb + nv, nb + nv), complex)
        out[:nb, :nb], out[nb:, :nb], out[:nb, nb:], out[nb:, nb:] = Z, Zb[:nv], Zb[:nv].T, Zv[:nv, :nv]
        if L.size:
            U = np.vstack([Zb[L].T, Zv[:nv][:, L]])
            SU = np.linalg.solve(Zv[np.ix_(L, L)], U.T)
            for c in range(0, nb + nv, 1024):
                out[:, c:c + 1024] -= U @ SU[:, c:c + 1024]
        return 0.5 * (out + out.T)

    def line_voltage(self, f, q, ports):
        """Solver.line_voltage at the sample points of these ports, one after the other."""
        ends = np.cumsum([0] + [len(p.vpts) for p in self.solver.pm])
        W = self._sum(f, 2)
        return np.concatenate([W[ends[p]:ends[p + 1]] for p in ports]) @ q
