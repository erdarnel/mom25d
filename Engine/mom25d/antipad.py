"""Antipads: vias passing a solid inner plane through a clearance hole.

The hole (drill radius a, antipad radius b, b << wavelength) is closed with
PEC and replaced by equivalent magnetic currents carrying an axisymmetric
aperture field E_r(r) = -dU/dr, a < r < b. The potential profile U(r) is
expanded in `nr` piecewise-linear radial functions w_j (nodes from a to b,
closer together towards b; w_0 = 1 inside the barrel radius a, U(b) = 0 at the
plate edge) with unknown amplitudes V_j -- V_0 is the barrel-to-plane
voltage. M = E x n faces each section (+M above, -M below). The via is split
into two segments at the plane (no charge there). Testing the continuity of
tangential H across the aperture with each w_j gives, by Ampere-Maxwell
around the via axis (circulation of H at the plate = conduction current
through the loop + jw x induced plate charge inside it),

    sum_m C_mj I_m + jw sum_l C_jl V_l = 0,   C_mj = sum over the two sides of
        delta_j0 (I_m along n) + jw Int sigma_m w_j dA

with n the plate normal into the section and sigma_m the charge unknown m
induces on that plate surface. Only w_0 sees the via current (the tents
integrate dw/dr to zero). Charges couple through Phi_j(r) = Int sigma_1 w_j
dA (sigma_1: plate charge of a unit point charge on a metal level, full-wave
TM transfer of the section); vertical via currents also through their E_z at
the plate (closed homogeneous sections: TEM / TM_n modes; other sections, with
full-wave vias: the section's transmission line, `_vertical_layers`). C_jl are the frequency-dependent
capacitances Int Y(k) w~_j w~_l J0(k d) k dk / 2 pi with the section's TM
input admittance Y = eps0 k^2 y_in; in a closed section they include the
radial TEM wave launched into the plate cavity (radiation).

With Z = -<f, E(J)> the current rows read Z I - C V = e; negating the
frill rows keeps the system symmetric: [[Z, -C], [-C^T, -jw C_ff]].

One ring function (the coax-like profile) is only right while b - a is
small next to the distance to other conductors; the default 8 rings let the
aperture field take its own shape. The plane has zero thickness (as in
the openEMS references): the gap capacitance then grows only like
ln(1/gap) as b -> a, so even a 2 um clearance does not short the via to
the plane (checked: |S21| 0.94 at 9 GHz vs 0 for connect=); a real plate
of thickness t adds ~2 pi eps t / ln(b/a), which is not modelled.

The part of the field that varies round the via is in uneven.py.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import hankel2, ive, kv, kve, struve

from .bessel import int_j0, j0, j1, jv
from .backref import BackRef
from .constants import C0, EPS0, MU0
from .greens import _csqrt_re_pos, _gauss_panels
from .integrals import TRI7_BARY, TRI7_W, quad_points
from .radial import Radial, hankel_sum, radii

_RQ, _WQ = np.polynomial.legendre.leggauss(24)


def ring_nodes(a, b, nr):
    """Radii of the ring functions, closer together towards the plate's edge b, where the field goes like 1 / sqrt(b - r)."""
    return a * (b / a) ** (1 - (1 - np.arange(nr + 1) / nr) ** 2)


def ring_weight(j, r, nodes):
    """Radial basis function j (0: 1 for r < a, falling to 0 at nodes[1]); nodes (a, b): one function, logarithmic between them."""
    r = np.asarray(r, float)
    if len(nodes) == 2:  # the hole of a port: a coax's TEM wave
        return np.clip(np.log(nodes[1] / np.maximum(r, nodes[0])) / np.log(nodes[1] / nodes[0]), 0, 1)
    rj, hi = nodes[j], nodes[j + 1]
    lo = nodes[j - 1] if j > 0 else 0.0
    up = (r - lo) / (rj - lo) if j > 0 else np.ones_like(r)
    w = np.where(r <= rj, up, (hi - r) / (hi - rj))
    return np.where((r >= lo) & (r <= hi), np.clip(w, 0, 1), 0.0)


def _int_j0(x):
    """Int_0^x J0(t) dt (real x >= 0)."""
    y = int_j0(x)
    if y is not None:
        return y if np.ndim(x) else float(y.reshape(-1)[0])
    return x * j0(x) + 0.5 * np.pi * x * (j1(x) * _struve(0, x) - j0(x) * _struve(1, x))


def _struve(v, x):
    """scipy.special.struve with its isolated NaNs repaired: scipy 1.15 returns
    nan right at some zeros of H0 (e.g. x = 25.7653728), which made a whole
    frill block nan (16 GHz, 0.95 mm antipad). A nan is replaced by the mean
    of the values at x -+ 1e-4 (H_v is smooth there: error ~1e-9)."""
    s = np.asarray(struve(v, x), float)
    bad = ~np.isfinite(s)
    if bad.any():
        xb = np.broadcast_to(x, s.shape)[bad]
        s = s.copy()
        s[bad] = 0.5 * (struve(v, xb - 1e-4) + struve(v, xb + 1e-4))
    return s


def _lin_piece(k, r0, r1, al, be, bessel=None):
    """2 pi Int_r0^r1 (al + be r) J0(k r) r dr, exact for real k > 0.
    bessel: optional dict r -> (J0, J1, Int J0) at k r, shared between calls
    on the same k (the Struve functions dominate the cost)."""
    def prim(r):
        if bessel is not None and r in bessel:
            b0, b1, bi = bessel[r]
        else:
            x = k * r
            b0, b1, bi = j0(x), j1(x), _int_j0(x)
            if bessel is not None:
                bessel[r] = (b0, b1, bi)
        return (al * r * b1 / k
                + be * (r * r * b1 / k + r * b0 / k**2 - bi / k**3))
    return 2 * np.pi * (prim(r1) - prim(r0))


def ring_spectrum(j, k, nodes, bessel=None):
    """2 pi Int w_j(r) J0(k r) r dr for complex k (array). Gauss quadrature
    where k b is small (the complex part of the path), the exact closed form
    of the linear pieces on the real axis beyond (J0(kr) oscillates far too
    fast there for any fixed rule). bessel: a dict shared by the calls for
    all rings of one `nodes` on the same k (see _lin_piece)."""
    k = np.asarray(k, complex)
    out = np.zeros(k.shape, complex)
    if len(nodes) == 2:  # ln(b / r) / ln(b / a) between a and b
        a, b = nodes
        low = np.abs(k) * b < 1e-3
        out[low] = 0.5 * np.pi * (b * b - a * a)
        real = ~low & (k.imag == 0)
        out[real] = 2 * np.pi * (j0(k[real].real * a) - j0(k[real].real * b)) / k[real].real ** 2
        cp = ~low & ~real
        out[cp] = 2 * np.pi * (jv(0, k[cp] * a) - jv(0, k[cp] * b)) / k[cp] ** 2
        return out / np.log(b / a)
    segs = [(nodes[j], nodes[j + 1], nodes[j + 1] / (nodes[j + 1] - nodes[j]),
             -1.0 / (nodes[j + 1] - nodes[j]))]  # falling edge: w = (hi - r)/(hi - rj)
    if j > 0:
        lo, rj = nodes[j - 1], nodes[j]
        segs.insert(0, (lo, rj, -lo / (rj - lo), 1.0 / (rj - lo)))  # rising edge
    big = (np.abs(k.imag) < 1e-12 * np.abs(k)) & (np.abs(k) * nodes[-1] > 40)
    ks = k[~big]
    if ks.size:
        part = np.zeros(ks.shape, complex)
        if j == 0:
            a = nodes[0]
            kz = np.where(np.abs(ks) * a < 1e-6, 1e-6 / a, ks)
            part += 2 * np.pi * a * jv(1, kz * a) / kz
        cplx = ks.imag != 0  # complex Bessel only on the lifted part of the path (5x slower)
        for r0, r1, al, be in segs:
            r = r0 + 0.5 * (r1 - r0) * (_RQ + 1)
            wr = 0.5 * (r1 - r0) * _WQ * 2 * np.pi * r * (al + be * r)
            part[cplx] += jv(0, np.multiply.outer(ks[cplx], r)) @ wr
            part[~cplx] += j0(np.multiply.outer(ks[~cplx].real, r)) @ wr
        out[~big] = part
    if big.any():
        kb = k[big].real
        part = np.zeros(kb.shape)
        if j == 0:
            a = nodes[0]
            part += 2 * np.pi * a * j1(kb * a) / kb
        for r0, r1, al, be in segs:
            part += _lin_piece(kb, r0, r1, al, be, bessel)
        out[big] = part
    return out


def ring_area(j, nodes):
    """Int w_j dA."""
    return float(ring_spectrum(j, np.array([1e-9 / nodes[-1]]), nodes)[0].real)


class _SideTL:
    """TM transmission line of one stack section, seen from the plate.

    eps, t : layers from the plate outward; far: "pec" or "air"."""

    def __init__(self, eps, t, far, k0):
        self.eps, self.t, self.far, self.k0 = np.asarray(eps, complex), np.asarray(t, float), far, k0

    def admittances(self, kr, pol="e"):
        """y_in (looking into the section, far end terminated) and y_tr
        (current into the far plate per volt on the near plate; None for
        an open far end), normalised TM (y = eps_r / u); pol "h": TE (y = u)."""
        kr = np.asarray(kr, complex)
        kk = self.k0 * np.sqrt(self.eps)
        u = np.stack([_csqrt_re_pos(kr**2 - k**2) for k in kk])
        y = self.eps[:, None] / u if pol == "e" else u
        x = u * self.t[:, None]
        e = np.exp(-2 * x)
        T = (1 - e) / (1 + e)
        S = 2 * np.exp(-x) / (1 + e)
        n = len(self.t)
        Y = [None] * (n + 1)  # input admittance looking outward before layer i
        if self.far == "pec":
            Y[n - 1] = y[n - 1] / T[n - 1]
        else:
            u0 = np.sqrt(kr**2 - self.k0**2)
            Y[n] = 1.0 / u0 if pol == "e" else u0
            Y[n - 1] = y[n - 1] * (Y[n] + y[n - 1] * T[n - 1]) / (y[n - 1] + Y[n] * T[n - 1])
        for i in range(n - 2, -1, -1):
            Y[i] = y[i] * (Y[i + 1] + y[i] * T[i]) / (y[i] + Y[i + 1] * T[i])
        ytr = None
        if self.far == "pec":
            V = np.ones_like(kr)
            for i in range(n - 1):
                V = V * S[i] / (1 + Y[i + 1] / y[i] * T[i])
            ytr = y[n - 1] * V * S[n - 1] / T[n - 1]
        return Y[0], ytr


def _section_side(stack, plane, side):
    """(section index, layers from the plate outward, far termination,
    plate position in the section) above (side=+1) / below (-1) a plane."""
    k = 0 if plane == "gnd" else stack.planes[plane]
    s = int(np.searchsorted(stack.bounds, k)) - (1 if side < 0 else 0)
    lo, hi = stack.bounds[s], stack.bounds[s + 1]
    lay = stack.layers[lo:hi]
    eps = [d.eps_r * (1 - 1j * d.tand) for d in lay]
    t = [d.t for d in lay]
    if side > 0:
        return s, eps, t, ("pec" if stack.section_top_pec(s) else "air"), "bottom"
    return s, eps[::-1], t[::-1], "pec", "top"


def section_greens(greens, s):
    """LayeredGreens of section s, None without metal levels in it; a stack without inner planes is one section."""
    return greens._sub.get(s) if hasattr(greens, "_sub") else greens


FAR = 12.0  # triangles further from an antipad than this many times their size: the field in their middle only


class FrillModel:
    """Frill (antipad) blocks of the impedance matrix."""

    solver = BackRef()

    def __init__(self, solver):
        self.solver = solver
        st, m = solver.stack, solver.mesh
        self.frills = list(getattr(m, "frills", []))
        self.offset = np.cumsum([0] + [fr["nr"] for fr in self.frills])  # first unknown of each
        self.nf = getattr(m, "n_frills", int(self.offset[-1]))  # rings, then the uneven part of the field (uneven.py)
        self.nodes = [ring_nodes(fr["a"], fr["b"], fr["nr"]) for fr in self.frills]
        self._at(st)
        self.uneven = None
        if self.nf > self.offset[-1]:
            from .uneven import UnevenField

            self.uneven = UnevenField(self, m.frill_uneven)

    def _at(self, st):
        """The stack at the frequency going on, and what every antipad has on its two sides."""
        self.stack = st
        self.sides = [[(sd, *_section_side(st, fr["plane"], sd)) for sd in fr.get("sides", (1, -1))] for fr in self.frills]

    def _path(self, sub, eps, k0, extra_to, bmax):
        """Sommerfeld path (the section's LayeredGreens one if any), extended
        along the real axis to `extra_to` (frill spectra decay slowly)."""
        if sub is not None:
            kc, wc = sub._kr_c, sub._w_c
            kr, wr = sub._kr_r.astype(complex), sub._w_r
            k1 = float(sub._kr_r[-1])
        else:
            kmaxr = abs(k0 * np.sqrt(np.max(np.real(eps))))
            T = 1.3 * kmaxr + k0
            a = min(0.5 * k0, 1.0 / self.solver.rho_max)
            n1 = int(np.clip(np.ceil(2 * T / a), 100, 3000))
            tt, w = _gauss_panels(0.0, T, n1, 12)
            kc = tt + 1j * a * np.sin(np.pi * tt / T)
            wc = w * (1 + 1j * a * np.pi / T * np.cos(np.pi * tt / T))
            kr, wr, k1 = np.zeros(0, complex), np.zeros(0, complex), T
        ks, ws = [kc, kr], [wc, wr]
        if extra_to > k1:
            n = int(np.ceil((extra_to - k1) * bmax / 0.5))
            t2, w2 = _gauss_panels(k1, extra_to, max(n, 8), 8)
            ks.append(t2.astype(complex))
            ws.append(w2.astype(complex))
        return np.concatenate(ks), np.concatenate(ws)

    def ring_spectra(self, kr, nodes):
        """ring_spectrum of all rings (nr, K), kept for the frequency: equal openings and equal sections share them (the Struve
        functions in them were most of the time of a via through many planes)."""
        key = (kr.size, hash(kr.tobytes()), tuple(nodes))
        if key not in self._spectra:
            bes = {}
            self._spectra[key] = np.stack([ring_spectrum(j, kr, nodes, bes) for j in range(len(nodes) - 1)])
        return self._spectra[key]

    def blocks(self, greens, omega):
        """C (N_J x nf) and F = jw C_ff (nf x nf) at one frequency."""
        sol, m = self.solver, self.solver.mesh
        st = sol.stack.at(omega / (2 * np.pi))
        if st is not self.stack:
            self._at(st)
        geom = sol.via_geometry()
        nb, nv, nf = m.n_basis, m.n_vias, self.nf
        k0 = omega / C0
        C = np.zeros((nb + nv, nf), complex)
        F = np.zeros((nf, nf), complex)
        bmax = max(fr["b"] for fr in self.frills)
        amin = min(fr["a"] for fr in self.frills)
        level_sec = {n: st.section(n) for n in m.layer_names}
        qp = quad_points(m.verts, TRI7_BARY)
        qw = TRI7_W[None, :] * m.area[:, None]
        cen = m.centroid
        cache, self._spectra, self._radial, pairs = {}, {}, {}, {}
        self._sec, self._plate = None, {}
        self.lin_ends = np.zeros((nv, nf), complex)  # end charges of the linear functions (+1 at both ends), for viawave.frill_coupling
        for k, fr in enumerate(self.frills):
            o, nr, nodes = self.offset[k], fr["nr"], self.nodes[k]
            xy = np.asarray(fr["xy"])
            for sd, s, eps, t, far, plate in self.sides[k]:
                sub = section_greens(greens, s)
                if (s, sd) not in cache:
                    kr, wk = self._path(sub, eps, k0, 400.0 / amin, bmax)
                    yin, ytr = _SideTL(eps, t, far, k0).admittances(kr)
                    cache[s, sd] = (kr, wk, yin, ytr)
                kr, wk, yin, ytr = cache[s, sd]

                def spectra(l, kr=kr):  # ring transforms of frill l on this side's path
                    return self.ring_spectra(kr, self.nodes[l])
                wt = spectra(k)  # (nr, K)
                Ys = EPS0 * kr**2 * yin
                for l2, fr2 in enumerate(self.frills):
                    o2, nr2 = self.offset[l2], fr2["nr"]
                    d = float(np.hypot(*(np.asarray(fr2["xy"]) - xy)))
                    same = any(s2 == s and sd2 == sd for sd2, s2, *_ in self.sides[l2])  # same plate, same side
                    other = not same and far == "pec" and any(s2 == s and sd2 == -sd for sd2, s2, *_ in self.sides[l2])
                    if not (same or other):
                        continue
                    key = s, sd, same, tuple(nodes), tuple(self.nodes[l2]), round(d, 11)
                    if key not in pairs:
                        y = Ys if same else -EPS0 * kr**2 * ytr
                        J = jv(0, kr * d) if d > 0 else 1.0
                        pairs[key] = 1j * omega * ((wt * (wk * y * J * kr)) @ spectra(l2).T) / (2 * np.pi)
                    F[o:o + nr, o2:o2 + nr2] += pairs[key]
                if sd > 0:
                    C[nb + np.atleast_1d(fr["seg_up"]), o] += -1.0  # via current down, against n = +z
                else:
                    C[nb + np.atleast_1d(fr["seg_low"]), o] += 1.0  # via current down, along n = -z
                levels = [n for n in m.layer_names if level_sec[n] == s]
                if levels and sub is not None:
                    self._charges(C, o, nr, fr, sub, levels, plate, kr, wk, wt, qp, qw, cen, geom, m, (s, sd, tuple(nodes)))
                if far == "pec" and not (getattr(sol, "vias_full", False) and _mixed(eps)):
                    self._vertical(C, o, nr, nodes, fr, s, sd, omega, geom, m, st)
                elif getattr(sol, "vias_full", False) and geom.via_spans is not None:
                    self._vertical_layers(C, o, nr, fr, s, sd, plate, omega, geom, sub, kr, wk, wt, tuple(nodes))
            if len(self.sides[k]) == 1:  # a port's hole: its current is the segment without length on the other side
                C[nb + (fr["seg_low"] if self.sides[k][0][0] > 0 else fr["seg_up"]), o] += self.sides[k][0][0]
        if self.uneven is not None:
            self._k0 = k0
            self.uneven.blocks(greens, omega, C, F)
            if geom.via_spans is not None:
                C[nb:] += self._uneven_vias(omega, geom)[:nv]
        return C, F

    def _pieces(self, omega, geom):
        """Via pieces of every section and their spectral kernels at this frequency (viawave.py), once per call of blocks()."""
        if self._sec is None:
            from .viawave import SectionKernels, section_pieces

            st = self.stack
            pieces = section_pieces(st, geom.via_spans)
            self._sec = pieces, {s: SectionKernels(omega / (2 * np.pi), st.section_stack(s), sp, None) for s, (sp, _) in pieces.items()}
        return self._sec

    def _uneven_vias(self, omega, geom):
        """Vertical currents and the uneven field, (2 nv, nf): pulses, then linear functions."""
        pieces, secs = self._pieces(omega, geom)
        self._uv = self.uneven.vertical(pieces, secs, np.array([v.xy for v in geom.vias], float).reshape(-1, 2), len(geom.via_spans))
        return self._uv

    def _vertical_layers(self, C, o, nr, fr, s, sd, plate, omega, geom, sub, kr, wk, wt, nodes):
        """Uniform via currents in a section that is open or has different layers (decision 67): the current through the plate
        from the section's transmission line, less the part of the charges at the ends of the pieces, which `_charges` has.
        In a closed homogeneous section this is what `_vertical` gives."""
        pieces, secs = self._pieces(omega, geom)
        if s not in pieces:
            return
        key = (s, sd)
        if key not in self._plate:
            self._plate[key] = self.piece_current(secs[s], sub, kr, sd, plate)[0]
        key = "vertical", s, sd, nodes
        if key not in self._radial:
            W = ((wt * (wk * kr / (2 * np.pi)))[:, None] * self._plate[s, sd][None]).reshape(-1, kr.size)  # (nr x functions, K)
            self._radial[key] = Radial(0, kr, W, fr["b"], self._kmax(omega, s))
        v, sn = np.array([q[:2] for q in pieces[s][1]], int).T
        d = np.hypot(*(np.array([geom.vias[q].xy for q in v], float) - np.asarray(fr["xy"])).T)
        d = np.where(d < fr["a"] * (1 + 1e-6), fr["a"], d)  # on the axis or on the barrel's wall: a ring of radius a
        R = self._radial[key](d).reshape(v.size, nr, -1)
        np.add.at(C[:, o:o + nr], self.solver.mesh.n_basis + v, sd * R[np.arange(v.size), :, 2 * sn])

    def _kmax(self, omega, s):
        st = self.stack
        return omega / C0 * np.sqrt(max(abs(L.eps_r) for L in st.layers[st.bounds[s]:st.bounds[s + 1]]))

    @classmethod
    def piece_current(cls, sec, sub, kr, sd, plate):
        """viawave plate_current of the pieces less the part of the charges at their ends on metal levels. Those charges lie on the pad's
        triangles, where they cancel the charge of the copper; taken at the filament itself, a loop of current through two filaments
        kept a charge, which gave a false resonance near 1 GHz (decision 67)."""
        pc, sp = sec.plate_current(kr, sd < 0)
        if sub is not None:
            line = cls._line(sub, kr)
            for a, name in enumerate(sec.levels):
                if name in sub.levels:
                    pc = pc + sd * sec.d[:, a][:, None] * _plate_charge(*line, sub.levels.index(name), plate)
        return pc, sp

    @staticmethod
    def _line(sub, kr):
        Vh, Ve, u = sub._tl(kr)
        e = np.exp(-2 * u * sub.t[:, None])
        return Ve, sub.epsc[:, None] / u, (1 - e) / (1 + e), 2 * np.exp(-u * sub.t[:, None]) / (1 + e)

    def _charges(self, C, o, nr, fr, sub, levels, plate, kr, wk, wt, qp, qw, cen, geom, m, side):
        """Charge columns: C[:, ring j] += -Int (div f) Phi_j dA."""
        nb = m.n_basis
        xy = np.asarray(fr["xy"])
        line, dist = None, np.hypot(*(cen - xy).T)
        for name in levels:
            on = np.nonzero(m.tri_layer == m.layer_names.index(name))[0]
            if not on.size:
                continue
            key, rmax = ("charges", *side, name), dist[on].max() + 1.5 * geom.size.max()
            if key not in self._radial or self._radial[key].x[-1] < rmax:
                line = line or self._line(sub, kr)
                sig = _plate_charge(*line, sub.levels.index(name), plate)
                # sig ~ exp(-k dz) (level to plate): most of the long real-axis tail (kept for the ring self terms) contributes nothing here
                keep = np.abs(sig) > 1e-16 * np.abs(sig).max()
                rr = radii(fr["b"], max(rmax, 0.8 * self.solver.rho_max), np.abs(sub.kk).max())
                self._radial[key] = CubicSpline(rr, hankel_sum(0, rr, kr[keep], (wt * (wk * sig * kr))[:, keep]) / (2 * np.pi), axis=0)
            spl, iphi = self._radial[key], np.empty((on.size, nr), complex)
            close = dist[on] < FAR * geom.size[on] + fr["b"]
            q = on[close]
            iphi[close] = np.einsum("tqj,tq->tj", spl(np.hypot(qp[q, :, 0] - xy[0], qp[q, :, 1] - xy[1])), qw[q])
            q = on[~close]
            iphi[~close] = spl(dist[q]) * m.area[q][:, None]
            bt, cv = geom.b[on], geom.cV[on]
            ok = bt >= 0
            for j in range(nr):
                val = -cv * iphi[:, j][:, None]
                np.add.at(C[:, o + j], bt[ok], val[ok])
            if geom.nv:
                pos = geom.pad_pos[on]
                sel = pos >= 0
                if sel.any():
                    C[nb:nb + geom.nv, o:o + nr] += -(geom.Dvia[pos[sel]].T @ iphi[sel])
                    self.lin_ends[:, o:o + nr] += -(np.abs(geom.Dvia[pos[sel]]).T @ iphi[sel])

    def _vertical(self, C, o, nr, nodes, fr, s, sd, omega, geom, m, st):
        """Vertical via currents in the closed section s: jw Int sigma^A w_j dA,
        sigma^A = eps E_z^A . n at the plate, E_z^A = -jw A_z (modal G_zz)."""
        if geom.via_spans is None:
            return
        nb = m.n_basis
        lo, hi = st.bounds[s], st.bounds[s + 1]
        zb, zt = float(st.z[lo]), float(st.z[hi])
        d = zt - zb
        lay = st.layers[lo:hi]
        eps_s = d / sum(L.t / (L.eps_r * (1 - 1j * L.tand)) for L in lay)
        kt = omega / C0 * np.sqrt(eps_s)
        zp = 0.0 if sd > 0 else d
        nz = 1.0 if sd > 0 else -1.0
        a = fr["a"]
        xy = np.asarray(fr["xy"])
        nmax = int(np.ceil(40 * d / (np.pi * a))) + 1
        n = np.arange(0, nmax + 1)
        kn = n * np.pi / d
        epsn = np.where(n == 0, 1.0, 2.0)
        edges = np.r_[0.0, nodes]
        rr = np.concatenate([r0 + 0.5 * (r1 - r0) * (_RQ + 1) for r0, r1 in zip(edges[:-1], edges[1:])])
        ww = np.concatenate([0.5 * (r1 - r0) * _WQ for r0, r1 in zip(edges[:-1], edges[1:])])
        wj = np.stack([ring_weight(j, rr, nodes) for j in range(nr)])  # (nr, R)
        area = np.array([ring_area(j, nodes) for j in range(nr)])
        gown = np.stack([_gn(nn, kt, d, rr) for nn in n])  # (n, R)
        Gown = (wj * (ww * 2 * np.pi * rr)) @ gown.T  # (nr, n)
        Gring, Gfar, own = None, None, None
        if isinstance(fr["seg_up"], list) or isinstance(fr["seg_low"], list):  # split barrel (Mesh.split_barrels): all its segments, whatever their span
            own = {q for q, w in enumerate(geom.vias)
                   if abs(np.hypot(w.xy[0] - xy[0], w.xy[1] - xy[1]) - a) < 1e-6 * a}
        for mseg, (z0, z1) in enumerate(geom.via_spans):
            a1, a2 = np.clip(z0, zb, zt) - zb, np.clip(z1, zb, zt) - zb
            if a2 - a1 <= 1e-12 * d:
                continue
            v = geom.vias[mseg]
            dist = float(np.hypot(*(np.asarray(v.xy) - xy)))
            cn = np.where(n == 0, a2 - a1, (np.sin(kn * a2) - np.sin(kn * a1)) / np.where(n == 0, 1, kn))
            if dist < 1e-9:
                G = Gown
            elif own is not None and mseg in own:  # filaments on this barrel's wall: a ring of radius a
                if Gring is None:
                    Gring = (wj * (ww * 2 * np.pi * rr)) @ np.stack([_gn_ring(nn, kt, d, rr, a) for nn in n]).T
                G = Gring
            else:
                if Gfar is None:
                    rv = np.hypot(*(np.array([w.xy for w in geom.vias], float) - xy).T)
                    Gfar = np.stack([_gn(nn, kt, d, np.maximum(rv, a)) for nn in n])  # (n, segments)
                G = np.outer(area, Gfar[:, mseg])
            Az = -MU0 * (G @ (epsn / d * np.cos(kn * zp) * cn))  # (nr,) Int w_j A_z dA per unit current
            C[nb + mseg, o:o + nr] += 1j * omega * EPS0 * eps_s * (-1j * omega) * Az * nz


def _mixed(eps):
    return max(abs(e - eps[0]) for e in eps) > 1e-9


def _plate_charge(Ve, y, Tt, Ss, li, plate):
    """Spectrum of the charge on the plate below ("bottom") or above a section per unit charge on its level li."""
    q, near = (0, 1) if plate == "bottom" else (len(Tt) - 1,) * 2
    return -y[q] * Ve[li, near] * Ss[q] / Tt[q]


def _gn(n, kt, d, r):
    """Radial part of the n-th parallel-plate mode of G_zz."""
    r = np.maximum(np.asarray(r, float), 1e-12)
    if n == 0:
        return hankel2(0, kt * r) / 4j
    q = np.sqrt((n * np.pi / d) ** 2 - kt**2 + 0j)
    return kv(0, q * r) / (2 * np.pi)


def _gn_ring(n, kt, d, r, a):
    """_gn for a current spread evenly over a ring of radius a (addition theorem, order 0)."""
    r = np.maximum(np.asarray(r, float), 1e-12)
    lo, hi = np.minimum(r, a), np.maximum(r, a)
    if n == 0:
        return jv(0, kt * lo) * hankel2(0, kt * hi) / 4j
    q = np.sqrt((n * np.pi / d) ** 2 - kt**2 + 0j)
    return ive(0, q * lo) * kve(0, q * hi) * np.exp(np.abs((q * lo).real) - q * hi) / (2 * np.pi)
