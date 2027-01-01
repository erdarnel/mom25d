"""Apertures (slots, keep-outs of any shape) in solid inner planes.

A plane declared in the Stackup (`planes`) is infinite and splits the stack
into sections that do not couple (layered.SectionedGreens). An aperture
(`Layout.add_aperture`) is a region of the plane without copper: it is closed
with PEC and replaced by an equivalent magnetic surface current on each side,

    M = -n x E_a  (n: plane normal into the section),  +M above, -M below,

so the tangential E of the aperture is continuous by construction. M is
expanded in RWG functions on a triangle mesh of the aperture (boundary edges
excluded: M . n = 0 on the rim <-> E along the plate edge = 0). Testing the
continuity of tangential H across the aperture with the same functions,

    <f, H_up(J_up) + H_up(M)> = <f, H_dn(J_dn) + H_dn(-M)>,

gives with Z = -<f, E(J)> (solver.assemble) the symmetric system

    [ Z    B ] [I]   [e]          B = [D_up^T ; -D_dn^T],
    [ B^T  Y ] [m] = [0],         D_side[m, n] = <f_m, H_side(f_n)>,
                                  Y = <f, H_up(f)> + <f, H_dn(f)>,

using reciprocity <f_n, E(f_m^M)> = -<f_m^M, H(f_n)> inside each section.

Spectral kernels (Michalski-Zheng TL form; u, v = unit vectors along and
across k_rho; I^e, I^h, y^e, y^h normalised as in layered.py, where the TL
currents equal the physical ones):

- H at the plane from a horizontal unit current at level i:
      H~ = (u v I^h - v u I^e) . J~,   I = TL current at the plane (+z)
  -> spatial  G = h_a(rho) [[0, 1], [-1, 0]] - h_s(rho) Q(phi),
      h_a = S0{(I^h + I^e) / 2},  h_s = S2{(I^h - I^e) / 2},
      Q = [[-sin 2phi, cos 2phi], [cos 2phi, sin 2phi]],
  S_n{f} = (1/2pi) Int f J_n(k rho) k dk. The static part c e^{-k dz} is
  removed in closed form (S0: dz / R^3, S2: (R-dz)^2 (2R+dz) / (rho^2 R^3)).
  Checked: a current over a PEC half-space gives twice its Biot-Savart field.
- H at the plane from M on it (input admittances y looking into the section):
      H~ = -(Y^h u u + Y^e v v) . M~
  -> <f_m, H(f_n)> = -jw eps0 <f_m, g_e f_n> - 1/(jw mu0) <div f_m, g_q div f_n>,
      g_e~ = y^e,  g_q~ = (y^h + k0^2 y^e) / k^2    (= 1/u for a half-space),
  the dual of formulation C: assembled by solver.assemble with gA = g_e,
  gV = g_q, times -eps0 / mu0.
- Vertical currents in a section. Via segments: endless filament less the
  layered field of the charge at the end on a metal level (_ViaKernel,
  decision 102); a via through the opening has a part in both sections. Side
  walls of thick metal: quasi-static Biot-Savart with images in the planes.

Copper inside an opening (decision 91): leave it out of the aperture region
(a hole) and do not mesh it. The closure of the whole level is PEC on both
sides, M lives in the slots only, and an island's potential is the
circulating M around it (the harmonic RWG mode of the hole). Ports and parts
across the opening are slot ports / slot lumped components (Layout.add_slot_port,
add_slot_lumped): currents driven along a path across the slot, i.e. right-hand
sides of the H-continuity rows (mesh.Mesh.slot_vector).

Thick plane (two planes lo / hi at the faces of a foil, same aperture in
both): NOT supported yet. The first attempt shared one M between the faces
(thin slot with PEC walls: Ampere across it, dH_t/dz = jw eps M, adds
-jw eps t <f_m, f_n> to Y); that drops the E_z drop across the foil inside the
opening, i.e. the opening's interior collapses to zero height: with an 18 um
L2 the line Z0 came out 4 ohm low (2-D FD: thickness changes it by <= 0.3
ohm). A correct model needs one M per face, the interior section (closed PPW
of the foil thickness) coupling them, and vertical wall currents along the
opening's rim (E_z = 0 on the plate edge). Meanwhile model the foil as one
plane at its top face.

Limitation: the line voltage used for port Z0 (Solver.line_voltage) is the
voltage to the plane below and ignores the aperture field: under a feed that
runs over an aperture it is only proportional to the true voltage. gamma is
still right; Z0 must come from reciprocity with an internal port (gap / via
port; done automatically) or be given (Solver(z0=...)).
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.special import hankel2, k1

from .bessel import j0, jv
from .backref import BackRef
from .constants import C0, EPS0, MU0
from .greens import _csqrt_re_pos, _gauss_panels, _graded_panels
from .integrals import TRI3_BARY, TRI3_W, TRI7_BARY, TRI7_W, quad_points
from .layered import _Pair, _ZeroPair

N_IMAGES = 60  # vertical-current images per side in a closed section


# ------------------------------------------------------------------ spectral
def _lines(sec, kr, k0):
    """TL data of a section Stackup (ground at interface 0, air or PEC above
    interface N) at spectral points kr: u (N,K) and per polarisation
    ("h": TE, "e": TM) the layer admittances y, the admittances looking down
    (ydn[k], k = 1..N) and up (yup[k], k = 0..N-1; yup[N] = air) at each
    interface."""
    eps = np.array([d.eps_r * (1 - 1j * d.tand) for d in sec.layers])
    t = np.array([d.t for d in sec.layers])
    N = len(t)
    u = np.stack([_csqrt_re_pos(kr**2 - k0**2 * e) for e in eps])
    x = u * t[:, None]
    ex = np.exp(-2 * x)
    T = (1 - ex) / (1 + ex)
    pec_top = sec.top == "pec"
    out = {}
    u0 = np.sqrt(kr**2 - k0**2)
    for pol, y, yair in (("h", u, u0), ("e", eps[:, None] / u, 1.0 / u0)):
        ydn = np.empty((N + 1, kr.size), complex)
        ydn[0] = np.inf
        ydn[1] = y[0] / T[0]
        for k in range(2, N + 1):
            yl, yk, tk = ydn[k - 1], y[k - 1], T[k - 1]
            ydn[k] = yk * (yl + yk * tk) / (yk + yl * tk)
        yup = np.empty((N + 1, kr.size), complex)
        yup[N] = np.inf if pec_top else yair
        for k in range(N - 1, -1, -1):
            yk, tk = y[k], T[k]  # layer k+1
            if k == N - 1 and pec_top:
                yup[k] = yk / tk
            else:
                yl = yup[k + 1]
                yup[k] = yk * (yl + yk * tk) / (yk + yl * tk)
        out[pol] = (y, ydn, yup)
    return u, x, T, out, eps, t


def _voltages(sec, kr, k0, src):
    """TL voltages at every interface for a unit shunt current at interface
    src (both polarisations): {pol: V (N+1, K)} plus the _lines data."""
    u, x, T, L, eps, t = _lines(sec, kr, k0)
    N = len(t)
    S = 2 * np.exp(-x) / (1 + np.exp(-2 * x))
    pec_top = sec.top == "pec"
    V = {}
    for pol, (y, ydn, yup) in L.items():
        v = np.zeros((N + 1, kr.size), complex)
        v[src] = 1.0 / (ydn[src] + yup[src])
        for k in range(src, 1, -1):
            v[k - 1] = v[k] * S[k - 1] / (1 + ydn[k - 1] / y[k - 1] * T[k - 1])
        for k in range(src, N):
            if k + 1 == N and pec_top:
                break
            v[k + 1] = v[k] * S[k] / (1 + yup[k + 1] / y[k] * T[k])
        V[pol] = v
    return V, (u, x, L, eps, t)


def _plane_currents(sec, kr, k0, src, side):
    """TL currents (+z) at the aperture plane for a unit shunt source at
    interface src: (I^h, I^e). side "up": the plane is the section's ground
    (z = 0); "dn": its PEC cover (z = top)."""
    V, (u, x, L, eps, t) = _voltages(sec, kr, k0, src)
    N = len(t)
    out = []
    for pol in ("h", "e"):
        y = L[pol][0]
        if side == "up":  # V(z) = V1 sinh(u z) / sinh(u t1): I(0) = -y1 V1 / sinh(u1 t1)
            k, sgn = 0, -1.0
            vk = V[pol][1]
        else:  # V(z) = V_{N-1} sinh(u (z_N - z)) / sinh(u tN): I(z_N) = yN V_{N-1} / sinh
            k, sgn = N - 1, 1.0
            vk = V[pol][N - 1]
        csch = 2 * np.exp(-x[k]) / (1 - np.exp(-2 * x[k]))
        out.append(sgn * y[k] * vk * csch)
    return out


def _input_admittance(sec, kr, k0, side):
    """(y^h, y^e) looking into the section from the aperture plane."""
    _, _, _, L, _, _ = _lines(sec, kr, k0)
    N = len(sec.layers)
    return tuple(L[p][2][0] if side == "up" else L[p][1][N] for p in ("h", "e"))


def _transfer_admittance(sec, kr, k0):
    """(y^h, y^e) from the bottom plane of a closed section to its top one: TL current at the shorted top for 1 V at the bottom."""
    u, x, _, L, eps, t = _lines(sec, kr, k0)
    out = []
    for pol in ("h", "e"):
        y = L[pol][0]
        v, i, scale = 0.0, 1.0, 1.0
        for k in range(len(t) - 1, -1, -1):  # downwards; cosh and sinh without their factor e^x / 2
            e = np.exp(-2 * x[k])
            v, i = v * (1 + e) + i * (1 - e) / y[k], i * (1 + e) + v * y[k] * (1 - e)
            scale = scale * 2 * np.exp(-x[k])
        out.append(scale / v)
    return out


def _facing_pair(sec, k0, rho_max):
    """Kernels between openings in the two planes of a closed section (decision 95): minus the transfer admittances, in the form
    of the self term. Static part c / (4 pi R), R over the section height, in closed form."""
    d, tmin = float(sec.z[-1]), min(l.t for l in sec.layers)
    kmax_r = k0 * np.sqrt(max(l.eps_r for l in sec.layers))

    def kernels(kr):
        yh, ye = _transfer_admittance(sec, kr, k0)
        return -np.stack([ye, (yh + k0**2 * ye) / kr**2])

    kb = 15.0 / tmin
    c = (kernels(np.array([kb + 0j])) * 2 * kb)[:, 0] * np.exp(kb * d) if kb * d < 600 else np.zeros(2, complex)
    rho = _rho_table(rho_max, tmin, 2 * np.pi / kmax_r)
    S = _hankel(rho, lambda kr: kernels(kr) - c[:, None] * np.exp(-kr * d) / (2 * kr), _path(k0, kmax_r, tmin, rho_max), 0)
    return _Pair(d, c[0], c[1], 0.0, CubicSpline(rho, S.T), CubicSpline(rho, np.zeros_like(rho, dtype=complex)))


def _path(k0, kmax_r, tmin, rho_max, order=12):
    """Sommerfeld integration path as LayeredGreens._build_path: a lifted
    sine contour over the branch points / poles, then the real axis."""
    T = 1.3 * kmax_r + k0
    a = min(0.5 * k0, 1.0 / rho_max)
    n1 = int(np.clip(np.ceil(2 * T / a), 100, 3000))
    t, w = _gauss_panels(0.0, T, n1, order)
    kr1 = t + 1j * a * np.sin(np.pi * t / T)
    dk1 = w * (1 + 1j * a * np.pi / T * np.cos(np.pi * t / T))
    kmax = max(40 * kmax_r, 20.0 / tmin, T * 1.5)
    t2, w2 = _graded_panels(T, kmax, min(np.pi / rho_max, 0.5 / tmin), kmax_r)
    return (kr1, dk1, False), (t2.astype(complex), w2.astype(complex), True)


def _hankel(rho, f, path, n):
    """(1/2pi) Int f(k) J_n(k rho) k dk over the path; f: callable kr -> (M, K)."""
    out = 0.0
    for kr, w, real in path:
        F = f(kr) * (w * kr / (2 * np.pi))[None]  # (M, K)
        res = np.empty((rho.size, F.shape[0]), complex)
        chunk = max(1, int(4e6 // kr.size))
        for s in range(0, rho.size, chunk):
            arg = np.outer(rho[s:s + chunk], kr.real if real else kr)
            if n == 0:
                J = j0(arg.real) if real else jv(0, arg)
            else:
                J = jv(n, arg.real) if real else jv(n, arg)
            res[s:s + chunk] = J @ F.T
        out = out + res
    return out.T  # (M, rho)


def _rho_table(rho_max, tmin, lam):
    r = [0.0]
    while r[-1] < rho_max:
        r.append(r[-1] + min(lam / 80, max(tmin / 25, r[-1] / 25)))
    return np.array(r)


class _CouplingKernel:
    """h_a(rho), h_s(rho) of one (metal level, aperture side) pair."""

    def __init__(self, dz, rho, ha, hs):
        self.dz = dz
        self._spl = CubicSpline(rho, np.stack([ha, hs], -1))
        self.rho_max = rho[-1]

    def __call__(self, rho):
        S = self._spl(rho)
        return S[..., 0], S[..., 1]


class _ViaKernel:
    """H_phi(rho) at the aperture plane of 1 A that flows from metal level `src` down (up) to the plane.

    On the transmission line of the TM waves a uniform vertical current is the current I_p = kr^2 / (kr^2 - k^2) all along
    its length, in space the field k H1(2)(k rho) / 4j of an endless filament, and a shunt source -I_p at its end on the
    level. That one is the displacement current of the end charge. It has to go through the dielectrics as that of the copper's
    charges does (`_CouplingKernel`), or loops of magnetic current round a via keep a charge, i.e. a capacitor in series
    with the via."""

    def __init__(self, sec, k0, src, side, dz, k, rho, path, c):
        sign = -1.0 if side == "up" else 1.0

        def rest(kr):
            Ie = sign * _plane_currents(sec, kr, k0, src, side)[1]
            return ((kr**2 / (kr**2 - k**2) * Ie - c * np.exp(-kr * dz)) / kr)[None]

        with np.errstate(divide="ignore", invalid="ignore"):
            static = np.where(rho > 0, (1 - dz / np.hypot(rho, dz)) / (2 * np.pi * rho), 0.0)
        self.k, self.dz = k, dz
        self.end = CubicSpline(rho, _hankel(rho, rest, path, 1)[0] + c * static)

    def filament(self, rho):
        return self.k / 4j * hankel2(1, self.k * rho)

    def __call__(self, rho):
        return self.filament(rho) - self.end(rho)


def _piece_fields(sec, freq, spans, side, vkern, rho, path):
    """rho H_phi(rho) at the aperture plane of the via pieces `spans` of a section, functions numbered as in viawave.SectionKernels, as a
    spline (rho, 2 * spans), and the SectionKernels; without the displacement current of the charges at their ends on metal levels: ApertureModel._end_add."""
    from .viawave import SectionKernels

    kern = SectionKernels(freq, sec, spans, None)
    beta = 1.0 / kern.g.t.min()
    sp = kern.plate_current(np.array([beta + 0j]), side == "dn")[1]
    # the charge next to the plane leaves a tail like 1 / kr: three terms in closed form
    K = beta * np.array([22.0, 30.0, 42.0])
    M = np.stack([(K**2 + beta**2) ** -p for p in (0.5, 1.0, 1.5)], 1)
    c = np.linalg.solve(M, kern.plate_current(K.astype(complex), side == "dn")[0].T)  # (3, functions)

    def rest(kr):
        q = kr**2 + beta**2
        return (kern.plate_current(kr, side == "dn")[0] - (c[0][:, None] / q**0.5 + c[1][:, None] / q + c[2][:, None] / q**1.5)) / kr

    x = np.minimum(beta * rho, 600.0)
    xk1 = np.where(x > 0, x * k1(np.where(x > 0, x, 1.0)), 1.0)
    tail = np.stack([(1 - np.exp(-x)) / beta, (1 - xk1) / beta**2, (1 - np.exp(-x) * (1 + x)) / beta**3])
    H = rho * _hankel(rho, rest, path, 1) + (c.T @ tail + sp[:, None]) / (2 * np.pi)
    s = 1.0 if side == "up" else -1.0
    for a, name in enumerate(kern.levels):
        if name in vkern:
            H -= s * kern.d[:, a][:, None] * rho * vkern[name].end(rho)
    return CubicSpline(rho, H.T), kern


class ApertureKernels:
    """Kernels of one aperture at one frequency.

    stack  : the full Stackup; lo, hi: plane names (equal for a thin plane)
    levels : {"up": [metal level names], "dn": [...]} in the adjacent sections
    pieces : viawave.ViaWave.pieces, for the fields of the linear via functions (sides[side]["pieces"]: _piece_fields)
    """

    def __init__(self, freq, stack, lo, hi, levels, rho_max, pieces=None):
        self.freq = freq
        self.omega = 2 * np.pi * freq
        self.k0 = k0 = self.omega / C0
        self.stack = stack
        self.sides = {}
        secs = {}
        for side, plane in (("up", hi), ("dn", lo)):
            b = stack.bounds.index(stack.planes[plane])
            s = b if side == "up" else b - 1
            secs[side] = (s, stack.section_stack(s))
        eps_all = [d.eps_r for _, sec in secs.values() for d in sec.layers]
        t_all = [d.t for _, sec in secs.values() for d in sec.layers]
        kmax_r = k0 * np.sqrt(max(eps_all))
        tmin = min(t_all)
        path = _path(k0, kmax_r, tmin, rho_max)
        lam = 2 * np.pi / kmax_r
        rho = _rho_table(rho_max, tmin, lam)
        self.rho = rho
        S_e = S_q = 0.0
        c_e = c_q = 0.0
        for side, (s, sec) in secs.items():
            N = len(sec.layers)
            adj = sec.layers[0] if side == "up" else sec.layers[N - 1]
            ea = adj.eps_r * (1 - 1j * adj.tand)
            ka = k0 * np.sqrt(ea)
            ce, cq = 2 * ea, 2.0

            def self_rem(kr, sec=sec, side=side, ce=ce, cq=cq, ka=ka):
                yh, ye = _input_admittance(sec, kr, k0, side)
                ux = np.sqrt(kr**2 - ka**2)
                ge = ye - ce / (2 * ux)
                gq = (yh + k0**2 * ye) / kr**2 - cq / (2 * ux)
                return np.stack([ge, gq])

            res = _hankel(rho, self_rem, path, 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                f = np.where(rho > 0, np.expm1(-1j * ka * rho) / (4 * np.pi * rho), -1j * ka / (4 * np.pi))
            S_e = S_e + ce * f + res[0]
            S_q = S_q + cq * f + res[1]
            c_e, c_q = c_e + ce, c_q + cq
            # coupling kernels for the metal levels of this section
            kern, vkern = {}, {}
            zp = 0.0 if side == "up" else float(sec.z[-1])
            for name in levels.get(side, []):
                src = sec.metals[name]
                dz = abs(float(sec.z[src]) - zp)
                Kb = 15.0 / tmin
                Ih, Ie = _plane_currents(sec, np.array([Kb + 0j]), k0, src, side)
                ca = complex(-0.5 * (Ih[0] + Ie[0]) * np.exp(Kb * dz))
                cs = complex(-0.5 * (Ih[0] - Ie[0]) * np.exp(Kb * dz))

                def rem(kr, sec=sec, src=src, side=side, dz=dz, ca=ca, cs=cs):
                    Ih, Ie = _plane_currents(sec, kr, k0, src, side)
                    e = np.exp(-kr * dz)
                    return np.stack([0.5 * (Ih + Ie) + ca * e, 0.5 * (Ih - Ie) + cs * e])

                ra = _hankel(rho, lambda kr: rem(kr)[:1], path, 0)[0]
                rs = _hankel(rho, lambda kr: rem(kr)[1:], path, 2)[0]
                R = np.sqrt(rho**2 + dz**2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s2 = np.where(rho > 0, (R - dz) ** 2 * (2 * R + dz) / (rho**2 * R**3), 0.0)
                ha = ra - ca * dz / (2 * np.pi * R**3)
                hs = rs - cs * s2 / (2 * np.pi)
                kern[name] = _CouplingKernel(dz, rho, ha, hs)
                between = sec.layers[:src] if side == "up" else sec.layers[src:]
                k_v = k0 * np.sqrt(dz / sum(d.t / (d.eps_r * (1 - 1j * d.tand)) for d in between))
                vkern[name] = _ViaKernel(sec, k0, src, side, dz, k_v, rho, path, (ca - cs) * (1.0 if side == "up" else -1.0))
            self.sides[side] = dict(section=s, stack=sec, kern=kern, vkern=vkern, zp=zp)
            if pieces and s in pieces:
                self.sides[side]["pieces"] = _piece_fields(sec, freq, pieces[s][0], side, vkern, rho, path)
        self.self_pair = _Pair(0.0, c_e, c_q, 0.0, CubicSpline(rho, np.stack([S_e, S_q], -1)),
                               CubicSpline(rho, np.zeros_like(rho, dtype=complex)))
        # thick plane: slot filled with the dielectric between the two planes
        self.t_slot, self.eps_slot = 0.0, 1.0
        if lo != hi:
            k_lo, k_hi = stack.planes[lo], stack.planes[hi]
            lay = stack.layers[k_lo:k_hi]
            self.t_slot = float(stack.z[k_hi] - stack.z[k_lo])
            self.eps_slot = sum(d.t * d.eps_r * (1 - 1j * d.tand) for d in lay) / self.t_slot


class _SelfGreens:
    """Minimal greens object for solver.assemble on the meshes of all openings, one layer per plane.
    pairs: {(i, j), i <= j: kernels}; planes without a section in common do not see each other."""

    def __init__(self, omega, pairs, z):
        self.omega = omega
        self._pairs, self._z = pairs, z
        self.h = 1.0

    def pair(self, i, j):
        i, j = min(i, j), max(i, j)
        return self._pairs.get((i, j)) or _ZeroPair(self._z[j] - self._z[i])


# ------------------------------------------------------------- quadrature
def _subdivide(V, level):
    """Split triangles (N,3,2) into 4^level congruent pieces: (N*4^level,3,2)."""
    for _ in range(level):
        a, b, c = V[:, 0], V[:, 1], V[:, 2]
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        V = np.stack([np.stack(t, 1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))],
                     1).reshape(-1, 3, 2)
    return V


def _rules(V, area, levels):
    """Quadrature rules on the triangles V, 7 points on each of 4^L congruent parts for L in `levels`, one after the other:
    points (.., 2), weights, first index of each rule."""
    P, W, start, n = [], [], np.zeros(max(levels) + 1, np.int64), 0
    for L in levels:
        start[L] = n
        P.append(quad_points(_subdivide(V, L), TRI7_BARY).reshape(-1, 2))
        W.append((TRI7_W * np.broadcast_to(area[:, None, None] / 4**L, (len(V), 4**L, 1))).ravel())
        n += len(W[-1])
    return np.concatenate(P), np.concatenate(W), start


def _tri_data(mesh):
    V, A = mesh.verts, mesh.area
    b = mesh.tri_basis
    lab = np.where(b >= 0, mesh.edge_len[np.maximum(b, 0)], 0.0)
    cA = mesh.tri_sign * lab / (2 * A[:, None])
    size = np.max(np.linalg.norm(V - np.roll(V, 1, axis=1), axis=-1), axis=1)
    return V, A, b, cA, size


def _G_contract(ka, ks, X, Y, d):
    """sum_k sum_l X[i,k,:] . G(d_kl) . Y[l,j,:] for G = ka Rot - ks Q(phi).
    ka, ks (K, L) kernel values, d (K, L, 2) separations r - r',
    X (3, K, 2) weighted test halves, Y (L, 3, 2)... returns (3, L, 3) per source point."""
    dx, dy = d[..., 0], d[..., 1]
    r2 = dx * dx + dy * dy
    with np.errstate(divide="ignore", invalid="ignore"):
        c2 = np.where(r2 > 0, (dx * dx - dy * dy) / r2, 0.0)
        s2 = np.where(r2 > 0, 2 * dx * dy / r2, 0.0)
    # G = [[ks s2, ka - ks c2], [-ka - ks c2, -ks s2]]
    Gxx, Gxy = ks * s2, ka - ks * c2
    Gyx, Gyy = -ka - ks * c2, -ks * s2
    # a^T G b with a = X (test), b = Y (source): (3,K) x (K,L) -> (3,L) per component pair
    ax, ay = X[..., 0], X[..., 1]
    Px = ax @ Gxx + ay @ Gyx  # coefficient of b_x, (3, L)
    Py = ax @ Gxy + ay @ Gyy  # coefficient of b_y
    return Px, Py


class ApertureModel:
    """Aperture unknowns of a solver: the B (N_main x n_ap) and Y (n_ap x
    n_ap) blocks at each frequency (see the module docstring)."""

    solver = BackRef()
    NEAR_DZ = 5.0  # pairs closer than NEAR_DZ * dz (+ 1.5 sizes) use the fine rules
    FINE_LEVEL = 2  # at most 4^FINE_LEVEL sub-triangles per triangle in the fine rules
    CHUNK = 16  # test triangles per near-field chunk
    ALLOW_SHARED_THICK = False  # experimental (lo, hi) shared-M thick model, known to be wrong
    VERTICAL = True  # couple via segments / side walls to the aperture
    TEM_DYNAMIC = True  # full-span vias in closed sections: H1(2) TEM field (False: static 1/(2 pi rho))
    CUT_DZ = 25.0  # metal sources further than CUT_DZ * dz from the aperture are left out
    LOSS = True  # copper loss of the planes round the openings (planeloss.py)
    DROP = 1e-7  # coupling entries below DROP x the largest (of metal and of vertical currents) are dropped
    SECTOR = 8  # points that stand for a filament of a barrel at an opening's rim (_spread)
    RING = 0.9  # their distance from the axis, in radii of the barrel
    VIA_LEVEL = 4  # the same next to vertical currents
    FINE_FRAC = 1.0  # parts at most FINE_FRAC x the width of the kernel (_near_values) across

    def __init__(self, solver):
        self.solver = solver
        m = solver.mesh
        st = solver.stack
        self.groups = []
        for g in m.ap_groups:
            lo, hi = g["planes"]
            for p in (lo, hi):
                if p not in st.planes:
                    raise ValueError(f"aperture plane {p!r} is not a plane of the stackup")
            if lo != hi and not self.ALLOW_SHARED_THICK:
                raise NotImplementedError(
                    f"thick aperture ({lo!r}, {hi!r}): one M shared by both faces collapses the slot "
                    "interior (E_z across the foil is lost: 18 um L2 gave Z0 4 ohm low vs 2-D FD). Needs "
                    "separate M per face + the interior section with wall currents; use one plane at the "
                    "foil's top face meanwhile (2-D FD: <= 0.3 ohm from the thickness)")
            if st.planes[hi] < st.planes[lo]:
                raise ValueError(f"aperture planes {lo!r}, {hi!r}: give (lower, upper)")
            between = [n for n, k in list(st.planes.items()) + list(st.metals.items())
                       if st.planes[lo] < k < st.planes[hi]]
            if between:
                raise ValueError(f"aperture planes {lo!r}, {hi!r}: levels {between} lie between them")
            b_hi = st.bounds.index(st.planes[hi])
            b_lo = st.bounds.index(st.planes[lo])
            sec = {"up": b_hi, "dn": b_lo - 1}
            levels = {s: [n for n in m.layer_names if st.section(n) == k] for s, k in sec.items()}
            am = g["mesh"]
            self.groups.append(dict(lo=lo, hi=hi, mesh=am, off=g["off"], levels=levels, sec=sec, tri=_tri_data(am)))
        self.groups.sort(key=lambda g: st.planes[g["lo"]])
        from .mesh import Mesh
        from .solver import AssemblyGeometry

        self.all = Mesh.joined([g["mesh"] for g in self.groups], layers=True)
        self.z = np.array([st.level_z(g["lo"]) for g in self.groups])
        self.geom = AssemblyGeometry(self.all, zl=self.z)
        self.facing = [(i, i + 1) for i in range(len(self.groups) - 1) if self.groups[i]["sec"]["up"] == self.groups[i + 1]["sec"]["dn"]]
        self.n = m.n_ap
        self.main = _tri_data(m)
        self._vert = self._vertical_sources()
        w = solver.via_wave() if self.VERTICAL else None
        self.lin = np.zeros(0, int) if w is None else np.nonzero(w.lin)[0]  # segments with a linear current function (viawave.py)
        self.pieces = w.pieces if self.lin.size else None
        self._loss = None
        self.via_loss = None  # of the last blocks(): (unknowns, matrix) to be added to the vertical currents' own block
        self._places = None
        from .apinterp import OpeningInterp

        self.interp = OpeningInterp(self)

    # -------------------------------------------------- vertical currents
    def _vertical_sources(self):
        """Vertical currents of the main mesh: list of (unknown index, xy (P,2)
        sub-filament points, weights (P,), z0, z1, direction +1 up / -1 down, names of the lower and the upper level)."""
        sol, m, st = self.solver, self.solver.mesh, self.solver.stack
        out = []
        z = {n: st.level_z(n) for n in m.layer_names + list(st.planes)}
        z["gnd"] = 0.0
        for k, g in enumerate(getattr(m, "via_segments", [])):
            v = m.vias[g["via"]]
            out.append((m.n_basis + k, np.array([v.xy]), np.ones(1), z[g["bottom"]], z[g["top"]], -1.0, (g["bottom"], g["top"])))
        if getattr(m, "n_walls", 0):
            w = np.nonzero(m.wall)[0]
            zl = np.array([st.level_z(n) for n in m.layer_names])
            la, lb = m.tri_layer[m.tp[w]], m.tri_layer[m.tm[w]]
            za, zb = zl[la], zl[lb]
            p0, p1 = m.nodes[m.edge_nodes[w, 0]], m.nodes[m.edge_nodes[w, 1]]
            fr = (np.arange(4) + 0.5) / 4
            for i, e in enumerate(w):
                pts = p0[i] + fr[:, None] * (p1[i] - p0[i])
                out.append((e, pts, np.full(4, m.edge_len[e] / 4), min(za[i], zb[i]), max(za[i], zb[i]),
                            1.0 if zb[i] > za[i] else -1.0, tuple(m.layer_names[q] for q in ((la[i], lb[i]) if zb[i] > za[i] else (lb[i], la[i])))))
        return out

    @staticmethod
    def _hphi(rho, za, zb, z0, zlo, zhi):
        """H_phi per unit upward current of a vertical filament [za, zb] at
        horizontal distance rho, observed at height z0, with images in a
        PEC plane at zlo and (closed section) zhi."""
        def seg(a, b):
            return ((b - z0) / np.sqrt(rho**2 + (b - z0) ** 2) - (a - z0) / np.sqrt(rho**2 + (a - z0) ** 2))

        if zhi is None:
            tot = seg(za, zb) + seg(2 * zlo - zb, 2 * zlo - za)
        else:
            P = 2 * (zhi - zlo)
            tot = 0.0
            for n in range(-N_IMAGES, N_IMAGES + 1):
                tot = tot + seg(za + n * P, zb + n * P) + seg(2 * zlo - zb + n * P, 2 * zlo - za + n * P)
        return tot / (4 * np.pi * rho)

    # -------------------------------------------------------------- blocks
    def _kernels(self, freq):
        """(ApertureKernels of every group, {(i, j): kernels between the openings of two groups}) at freq."""
        sol, st = self.solver, self.solver.stack.at(freq)
        Ks = [ApertureKernels(freq, st, g["lo"], g["hi"], g["levels"], sol.rho_max, self.pieces) for g in self.groups]
        pairs = {(i, i): K.self_pair for i, K in enumerate(Ks)}
        for i, j in self.facing:  # openings in the two planes of one section
            pairs[i, j] = _facing_pair(st.section_stack(self.groups[i]["sec"]["up"]), 2 * np.pi * freq / C0, sol.rho_max)
        return Ks, pairs

    def _charge_places(self):
        """(triangles, charges on them), (n, 2) each, of the openings' basis functions."""
        if self._places is None:
            C = self.geom.Cdiv.tocsc()
            assert (np.diff(C.indptr) == 2).all()
            self._places = C.indices.reshape(-1, 2).astype(np.int64), C.data.reshape(-1, 2).astype(float)
        return self._places

    def _fill(self, freq, Ks, pairs, charges=None):
        """(Y, B) without the loss of the copper, all integrals computed. Y in the order of self.all. charges: receives
        <1_T, g_q 1_T'> of the openings' triangles."""
        import scipy.sparse as sp

        from .solver import assemble

        omega = 2 * np.pi * freq
        Bt = [(g["off"], self._coupling(g, K, "up") - self._coupling(g, K, "dn")) for g, K in zip(self.groups, Ks)]  # (na x n_main)
        Y = -(EPS0 / MU0) * assemble(self.all, _SelfGreens(omega, pairs, self.z), geom=self.geom, charges=charges)
        thick = [K.eps_slot * K.t_slot for K in Ks]
        if any(thick):
            ii, jj, gv = self.geom.gram
            np.add.at(Y, (ii, jj), -1j * omega * EPS0 * np.array(thick)[self.all.edge_layer[ii]] * gv)
        return Y, sp.vstack([b for _, b in sorted(Bt, key=lambda q: q[0])]).T.tocsr()

    def blocks(self, freq):
        """B ((n_main + len(self.lin)) x n_ap, scipy sparse), Y (n_ap x n_ap) at freq; n_main = all unknowns before the aperture
        ones, then the linear functions of the vias, which are none of the solver's unknowns: `eliminate` or operator unknowns."""
        import scipy.sparse as sp

        from . import _fast

        st, n_main = self.solver.stack, self.n_rows
        q = self.interp
        if _fast.ENABLED and q.TOL > 0 and not q.off and (q.fills or q.plan is not None) and all(g["lo"] == g["hi"] for g in self.groups):
            Y, B = q(freq)
        else:
            Y, B = self._fill(freq, *(q.taken(freq) or self._kernels(freq)))
        at = np.concatenate([g["off"] - (self.solver.mesh.n_unknowns - self.n) + np.arange(g["mesh"].n_basis) for g in self.groups])
        if not np.array_equal(at, np.arange(self.n)):
            Yg, Y = Y, np.zeros((self.n, self.n), complex)
            Y[np.ix_(at, at)] = Yg
        if st.sigma and self.LOSS:
            if self._loss is None:
                from .planeloss import PlaneLoss

                self._loss = PlaneLoss(self)
            Dmv, Dvv = self._loss.add(Y, freq)
            v = self._loss.vert
            B = B + sp.csr_matrix((np.ones(v.size), (v, np.arange(v.size))), shape=(n_main, v.size)) @ sp.csr_matrix(Dmv.T)
            self.via_loss = (v, Dvv)
        return B, Y

    @property
    def n_rows(self):
        """Unknowns before the openings', and the vias' linear functions."""
        return self.solver.mesh.n_unknowns - self.n + self.lin.size

    def _coupling(self, g, K, side):
        """D_side = <f_m^M, H_side(unit source n)> as a sparse (na x n_rows)
        matrix. Sources further than CUT_DZ * dz from every aperture
        triangle (static coupling ~ (dz / R)^3) and entries below DROP x
        the largest (metal and vertical currents each) are left out."""
        import scipy.sparse as sp

        sol, m, st = self.solver, self.solver.mesh, self.solver.stack
        am = g["mesh"]
        Va, Aa, ba, cAa, sza = g["tri"]
        Vm, Am, bm, cAm, szm = self.main
        n_main = self.n_rows
        S = K.sides[side]
        okA = ba >= 0
        tree_a = cKDTree(Va.mean(1))
        work = []
        for name, kern in S["kern"].items():
            li = m.layer_names.index(name)
            src = np.nonzero(m.tri_layer == li)[0]
            if src.size:
                dmin, _ = tree_a.query(m.centroid[src])
                src = src[dmin < self.CUT_DZ * kern.dz + 2 * sza.max()]
            if src.size:
                work.append((kern, src))
        # vertical currents (via segments, side walls) inside this section
        s = S["section"]
        zlo = float(st.z[st.bounds[s]])
        zhi = float(st.z[st.bounds[s + 1]]) if st.section_top_pec(s) else None
        z0 = zlo if side == "up" else zhi
        vert = []
        for v in (self._vert if self.VERTICAL else []):
            idx, xy, wv, za, zb, sg, ends = v
            # a via through the opening: its part in this section
            za, zb = max(za, zlo), zb if zhi is None else min(zb, zhi)
            if zb - za < 1e-12:
                continue
            if zhi is None:  # open section: decays like a dipole
                dmin, _ = tree_a.query(xy)
                if dmin.min() > self.CUT_DZ * (zb - zlo) + 2 * sza.max():
                    continue
            vert.append((idx, xy, wv, za, zb, sg, ends))
        rows = {v: r for v, *r in self.pieces[s][1]} if "pieces" in S else {}  # segment: number of its piece, coefficients of l
        lins = []
        for k, v in enumerate(self.lin):
            if v in rows:
                xy = m.vias[m.via_segments[v]["via"]].xy
                if tree_a.query(xy)[0] < self.CUT_DZ * float(np.sum(S["pieces"][1].g.t)) + 2 * sza.max():
                    lins.append((m.n_unknowns - self.n + k, v, np.array(xy), *rows[v]))
        cols = np.unique(np.concatenate([bm[src][bm[src] >= 0] for _, src in work] +
                                        [np.array([v[0] for v in vert + lins], int)] + [np.zeros(0, int)]))
        colmap = -np.ones(n_main, int)
        colmap[cols] = np.arange(cols.size)
        D = np.zeros((am.n_basis, cols.size), complex)
        for kern, src in work:
            self._level_add(g, kern, src, D, colmap)
        if vert or lins:
            P = quad_points(Va, TRI7_BARY)  # (nta,7,2)
            W = TRI7_W[None, :] * Aa[:, None]
            cen = Va.mean(1)

            tree_n = cKDTree(Va.reshape(-1, 2))

            def around(xy, rad, field):
                """(nta, 3): Int over the opening's triangles of field(rho) phi_hat . (r - a_i) round a vertical current at xy. Triangles that
                are larger than their distance from it (or than its radius) are cut into parts."""
                def part(P, W, V):
                    d = P - xy
                    rho = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-9)
                    h = W * field(rho) * np.minimum(1.0, (rho / max(rad, 1e-9)) ** 2) / rho
                    return np.einsum("tk,tik->ti", -h * d[..., 1], P[:, None, :, 0] - V[..., 0, None]) \
                        + np.einsum("tk,tik->ti", h * d[..., 0], P[:, None, :, 1] - V[..., 1, None])

                dist = np.hypot(*(cen - xy).T) - 0.6 * sza
                level = np.clip(np.ceil(np.log2(sza / np.maximum(dist, max(rad, 1e-9)))), 0, self.VIA_LEVEL).astype(int)
                out = np.zeros((len(Va), 3), complex)
                for lev in np.unique(level):
                    t = np.nonzero(level == lev)[0]
                    if lev == 0:
                        out[t] = part(P[t], W[t], Va[t])
                    else:
                        p, w, _ = _rules(Va[t], Aa[t], [lev])
                        out[t] = part(p.reshape(t.size, -1, 2), w.reshape(t.size, -1), Va[t])
                return out

            sec_k = [k for zb_, zt_, k in K.stack.via_sections(K.freq) if abs(zb_ - zlo) < 1e-12]
            k_tem = sec_k[0] if sec_k else None
            tem = (lambda rho: k_tem / 4j * hankel2(1, k_tem * rho)) if k_tem is not None and self.TEM_DYNAMIC else (lambda rho: 1 / (2 * np.pi * rho))
            charges = {}  # level -> [(column, sign, segment, its end)]
            for idx, xy, wv, za, zb, sg, ends in vert:
                fields = []  # (sign, field) of endless filaments
                via = idx >= m.n_basis  # else the side wall of a thick copper edge
                # current from its upper end to the plane less that from its lower end to the plane
                for end, name, z, sign in (("top", ends[1], zb, 1.0), ("bottom", ends[0], za, -1.0)):
                    sign = sign if side == "up" else -sign
                    if abs(z - z0) < 1e-12:
                        continue
                    if zhi is not None and abs(z - (zhi if side == "up" else zlo)) < 1e-12:  # on to the other plane: parallel-plate TEM
                        fields.append((sign, tem))
                    elif not via:  # its charge lies on the edge, where it cancels that of the two sheets (decision 112)
                        fields.append((sign, S["vkern"][name]))
                    else:
                        fields.append((sign, S["vkern"][name].filament))
                        charges.setdefault(name, []).append((colmap[idx], -sg * sign, m.via_segments[idx - m.n_basis], end))
                rad = 0.5 * m.vias[m.via_segments[idx - m.n_basis]["via"]].drill if via else 0.0
                if via and min(abs(za - z0), abs(zb - z0)) < 1e-12:  # it ends on this plane
                    xy, rad = self._spread(m.via_segments[idx - m.n_basis]["via"], tree_a, tree_n, sza.max())
                    wv = np.full(len(xy), 1 / len(xy))
                vals = sum(sg * wp * around(p, rad, lambda rho: sum(sign * f(rho) for sign, f in fields)) for p, wp in zip(xy, wv))
                np.add.at(D[:, colmap[idx]], ba[okA], (cAa * vals)[okA])
            for col, v, xy, sn, c0, c1 in lins:
                field, sk = S["pieces"]
                on = abs(sk.spans[sn][0 if side == "up" else 1] - (0.0 if side == "up" else sk.z[-1])) < 1e-11
                pts, rad = self._spread(m.via_segments[v]["via"], tree_a, tree_n, sza.max()) if on else ([xy], 0.5 * m.vias[m.via_segments[v]["via"]].drill)
                vals = sum(around(p, rad, lambda rho: field(rho)[..., 2 * sn:2 * sn + 2] @ (c0, c1) / rho) for p in pts) / len(pts)
                np.add.at(D[:, colmap[col]], ba[okA], (cAa * vals)[okA])
                for a, name in enumerate(sk.levels):
                    q = c0 * sk.d[2 * sn, a] + c1 * sk.d[2 * sn + 1, a]
                    seg = m.via_segments[v]
                    if q and name in S["vkern"]:
                        end = "top" if seg["top"] == name else "bottom"
                        charges.setdefault(name, []).append((colmap[col], q if side == "up" else -q, seg, end))
            for name, own in charges.items():
                self._end_add(g, S["vkern"][name], own, D)
        up = np.isin(cols, [v[0] for v in vert + lins])
        for part in (up, ~up):  # apart: the entries of vias are thousands of times larger than those of the metal
            if part.any():
                E = D[:, part]
                E[np.abs(E) < self.DROP * np.abs(E).max(initial=0.0)] = 0.0
                D[:, part] = E
        Dc = sp.csr_matrix(D)
        return sp.csr_matrix((Dc.data, cols[Dc.indices], Dc.indptr), shape=(am.n_basis, n_main))

    def _spread(self, k, tree, tree_nodes, size):
        """(points, radius) of the current of via k (a filament of a barrel) where it ends on the plane of an opening. tree, tree_nodes:
        of the opening's triangles, no larger than `size`, and of their corners.

        The copper there is no part of the opening, and none of the current may pass through the opening's triangles: loops of
        magnetic current would take it for a charge, which gave a false resonance between 10 and 60 GHz. So a filament has no
        radius here, and next to the opening it is spread over its sector of the barrel, just inside the wall."""
        m = self.solver.mesh
        v = m.vias[k]
        if getattr(m, "barrels", None) is None:
            return [np.array(v.xy)], 0.0
        c, r = np.array(m.barrels[k][1]), m.barrels[k][2]
        d = np.array(v.xy) - c
        if np.hypot(*d) < 0.5 * r or tree.query(c)[0] > 4 * r + size:
            return [np.array(v.xy)], 0.0
        n = round(2 * r / v.drill)  # filaments of the barrel
        p = np.arctan2(d[1], d[0]) + 2 * np.pi / n * ((np.arange(self.SECTOR) + 0.5) / self.SECTOR - 0.5)
        r = min(r, tree_nodes.query(c)[0])  # the edge correction moves the rim inwards
        return list(c + self.RING * r * np.stack([np.cos(p), np.sin(p)], 1)), 0.0

    def _end_add(self, g, kern, own, D):
        """Add the fields of the end charges of vias on one metal level to D; own: (column, factor, segment, "top" or "bottom").

        The charge lies on the triangles where the current enters, as in `solver.assemble`, and is integrated with the rules of
        the copper's charges: the two have to cancel in loops of magnetic current."""
        import scipy.sparse as sp

        from . import _fast
        from .solver import via_charge

        Va, Aa, ba, cAa, sza = g["tri"]
        Vm, Am, _, _, szm = self.main
        tris = [s[e + "_tris"] for _, _, s, e in own]
        src, inv = np.unique(np.concatenate(tris), return_inverse=True)
        q = np.concatenate([f * np.broadcast_to(via_charge(s.get(e + "_share"), Am[t]), t.shape) for t, (_, f, s, e) in zip(tris, own)])
        Q = sp.csr_matrix((q, (inv, np.repeat([c for c, _, _, _ in own], [t.size for t in tris]))), shape=(src.size, D.shape[1]))
        nta, okA = len(Va), ba >= 0
        nq = np.array([7 * 4**L for L in range(self.FINE_LEVEL + 1)], np.int64)
        x, c = np.ascontiguousarray(kern.end.x, float), np.ascontiguousarray(kern.end.c, complex)
        for s0 in range(0, src.size, 256):
            sel = src[s0:s0 + 256]
            pt, ps = (i.ravel() for i in np.indices((nta, sel.size)))
            la, ls = self._levels(Va, sza, Vm[sel], szm[sel], kern.dz, pt, ps)
            tp, tw, start = _rules(Va, Aa, np.unique(la))
            sp_, sw, sstart = _rules(Vm[sel], Am[sel], np.unique(ls))
            if _fast.ENABLED:
                val = _fast.aperture_end(nta, sel.size, la, ls, start, nq, tp, tw, sstart, sp_, sw, np.ascontiguousarray(Va), x, c)
            else:
                val = np.zeros((nta, 3, sel.size), complex)
                for t, s, a, b in zip(pt, ps, la, ls):
                    ia, ib = start[a] + nq[a] * t + np.arange(nq[a]), sstart[b] + nq[b] * s + np.arange(nq[b])
                    d = tp[ia][:, None] - sp_[ib][None]
                    rho = np.maximum(np.hypot(d[..., 0], d[..., 1]), 1e-12)
                    h = kern.end(rho) / rho * sw[ib]
                    H = np.stack([-(h * d[..., 1]).sum(1), (h * d[..., 0]).sum(1)], -1)
                    val[t, :, s] = np.einsum("k,kd,ikd->i", tw[ia], H, tp[ia][None] - Va[t][:, None])
            E = sp.csr_matrix((np.ones(okA.sum()), (ba[okA], np.nonzero(okA.ravel())[0])), shape=(len(D), 3 * nta)) @ (cAa[:, :, None] * val).reshape(3 * nta, -1)
            D += (Q[s0:s0 + 256].T @ E.T).T

    def _levels(self, Va, sza, Vs, szs, dz, pt, ps):
        """Fine rules (_rules) for the pairs (pt[p], ps[p]). The kernel varies over a length of at least hypot(dz, distance between the
        triangles): each triangle is cut into parts of at most FINE_FRAC x that, 7 points each (decision 75)."""
        d = np.linalg.norm(Va.mean(1)[pt] - Vs.mean(1)[ps], axis=1) - 0.6 * (sza[pt] + szs[ps])
        width = np.hypot(dz, np.maximum(d, 0))

        def rule(size):
            x = np.maximum(size / (self.FINE_FRAC * width), 1.0)
            return np.clip(np.ceil(np.log2(x)), 0, self.FINE_LEVEL).astype(np.int64)
        return rule(sza[pt]), rule(szs[ps])

    def _near_values(self, Va, Aa, sza, Vs, As, szs, kern, pt, ps):
        """(npairs, 3, 3) sum_k sum_l w_k w_l (r_k - a_i) . G . (r'_l - b_j)
        over the near pairs (pt[p], ps[p])."""
        from . import _fast

        ut, inv_t = np.unique(pt, return_inverse=True)
        us, inv_s = np.unique(ps, return_inverse=True)
        la, ls = self._levels(Va, sza, Vs, szs, kern.dz, pt, ps)
        nq = np.array([7 * 4**L for L in range(self.FINE_LEVEL + 1)], np.int64)
        tp, tw, start = _rules(Va[ut], Aa[ut], np.unique(la))
        sp_, sw, sstart = _rules(Vs[us], As[us], np.unique(ls))
        out = np.zeros((pt.size, 3, 3), complex)
        if _fast.ENABLED:
            x, c = np.ascontiguousarray(kern._spl.x, float), np.ascontiguousarray(kern._spl.c, complex)
            _fast.aperture_near(inv_t.astype(np.int64), inv_s.astype(np.int64), la, ls, start, nq, tp, tw, sstart, sp_, sw,
                                np.ascontiguousarray(Va[ut]), np.ascontiguousarray(Vs[us]), x, c, out)
            return out
        for p in range(pt.size):  # plain numpy fallback
            a, b = inv_t[p], inv_s[p]
            ia = start[la[p]] + nq[la[p]] * a + np.arange(nq[la[p]])
            ib = sstart[ls[p]] + nq[ls[p]] * b + np.arange(nq[ls[p]])
            pa, wa, pb, wb = tp[ia], tw[ia], sp_[ib], sw[ib]
            d = pa[:, None, :] - pb[None, :, :]
            ka, ks = kern(np.hypot(d[..., 0], d[..., 1]))
            X = wa[None, :, None] * (pa[None] - Va[ut[a]][:, None, :])  # (3,K,2)
            Px, Py = _G_contract(ka, ks, X, None, d)  # (3, L)
            Yb = wb[:, None, None] * (pb[:, None, :] - Vs[us[b]][None])  # (L,3,2)
            out[p] = Px @ Yb[:, :, 0] + Py @ Yb[:, :, 1]
        return out

    def _level_add(self, g, kern, src, D, colmap):
        """Add <f_i^M, G f_j^J> of all aperture triangles x the source
        triangles src (one metal level) to D (na x local columns, colmap:
        main basis -> local column)."""
        import scipy.sparse as sp

        from . import _fast

        Va, Aa, ba, cAa, sza = g["tri"]
        Vm, Am, bm, cAm, szm = self.main
        dz = kern.dz
        nta, ns = len(Va), src.size
        Vs, As, cAs, szs, bs = Vm[src], Am[src], cAm[src], szm[src], bm[src]
        bs = np.where(bs >= 0, colmap[np.maximum(bs, 0)], -1)
        nbm = D.shape[1]
        ok = bs >= 0
        # half-basis (s, j) -> main basis map, (3 ns) -> nbm
        PTs = sp.csr_matrix((np.ones(ok.sum()), (np.nonzero(ok.ravel())[0], bs[ok])), shape=(3 * ns, nbm))
        okA = ba >= 0
        cen_a, cen_s = Va.mean(1), Vs.mean(1)
        tree = cKDTree(cen_s)
        near = [None] * nta
        pt, pss = [], []
        for t, cs in enumerate(tree.query_ball_point(cen_a, self.NEAR_DZ * dz + 1.5 * (sza + szs.max()))):
            cs = np.array(cs, int)
            if cs.size:
                d = np.linalg.norm(cen_s[cs] - cen_a[t], axis=1)
                cs = cs[d < self.NEAR_DZ * dz + 1.5 * (sza[t] + szs[cs])]
            if cs.size:
                near[t] = cs
                pt.append(np.full(cs.size, t))
                pss.append(cs)
        if pt:
            pt, pss = np.concatenate(pt), np.concatenate(pss)
            vals = self._near_values(Va, Aa, sza, Vs, As, szs, kern, pt, pss)  # (np, 3, 3)
            vals *= cAa[pt][:, :, None] * cAs[pss][:, None, :]
            r = np.broadcast_to(ba[pt][:, :, None], vals.shape)
            cc = np.broadcast_to(bs[pss][:, None, :], vals.shape)
            ok2 = (r >= 0) & (cc >= 0)
            np.add.at(D, (r[ok2], cc[ok2]), vals[ok2])
        # far pairs: 3-point rules on both sides (near pairs masked)
        P3a = quad_points(Va, TRI3_BARY)
        W3a = TRI3_W[None, :] * Aa[:, None]
        P3s = quad_points(Vs, TRI3_BARY).reshape(-1, 2)
        W3s = (TRI3_W[None, :] * As[:, None]).ravel()
        Ys = (W3s[:, None, None] * (P3s[:, None, :] - np.repeat(Vs, 3, axis=0)))  # (3ns,3,2)
        if _fast.ENABLED:
            nptr = np.r_[0, np.cumsum([0 if n is None else n.size for n in near])].astype(np.int64)
            nind = np.concatenate([n for n in near if n is not None] + [np.zeros(0, int)]).astype(np.int64)
            x, c = np.ascontiguousarray(kern._spl.x, float), np.ascontiguousarray(kern._spl.c, complex)
            for t0 in range(0, nta, 256):
                HB = _fast.aperture_far(t0, min(nta, t0 + 256), nptr, nind, P3a, W3a, np.ascontiguousarray(Va), cAa, P3s.reshape(ns, 3, 2),
                                        W3s.reshape(ns, 3), Vs, cAs, bs, nbm, x, c)
                rows = ba[t0:t0 + 256]
                np.add.at(D, rows[rows >= 0], HB[rows >= 0])
            return
        chunk = max(1, int(1e6 // (3 * ns)))
        for t0 in range(0, nta, chunk):
            tt = np.arange(t0, min(nta, t0 + chunk))
            nt = tt.size
            pa = P3a[tt].reshape(-1, 2)
            d = pa[:, None, :] - P3s[None, :, :]
            ka, ks = kern(np.hypot(d[..., 0], d[..., 1]))
            mask = np.zeros((nt, ns), bool)
            for k, t in enumerate(tt):
                if near[t] is not None:
                    mask[k, near[t]] = True
            if mask.any():
                mask = np.repeat(np.repeat(mask, 3, axis=0), 3, axis=1)
                ka = np.where(mask, 0.0, ka)
                ks = np.where(mask, 0.0, ks)
            Xa = (W3a[tt][:, None, :, None] * (P3a[tt][:, None, :, :] - Va[tt][:, :, None, :])
                  * cAa[tt][:, :, None, None])  # (nt,3i,3k,2)
            dx, dy = d[..., 0], d[..., 1]
            r2 = dx * dx + dy * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                c2 = np.where(r2 > 0, (dx * dx - dy * dy) / r2, 0.0)
                s2 = np.where(r2 > 0, 2 * dx * dy / r2, 0.0)
            G = [(ks * s2), (ka - ks * c2), (-ka - ks * c2), (-ks * s2)]
            Gxx, Gxy, Gyx, Gyy = (x.reshape(nt, 3, -1) for x in G)
            ax, ay = Xa[..., 0], Xa[..., 1]  # (nt,3i,3k)
            Px = np.einsum("tik,tkl->til", ax, Gxx) + np.einsum("tik,tkl->til", ay, Gyx)
            Py = np.einsum("tik,tkl->til", ax, Gxy) + np.einsum("tik,tkl->til", ay, Gyy)
            # sum over source points with the per-vertex factors: (nt*3, 3ns) x (3ns -> half-bases)
            val = Px[..., None] * Ys[None, None, :, :, 0] + Py[..., None] * Ys[None, None, :, :, 1]
            val = val.reshape(nt, 3, ns, 3, 3).sum(3) * cAs[None, None, :, :]  # (nt,3,ns,3)
            HB = (PTs.T @ val.reshape(nt * 3, ns * 3).T).T  # (nt*3, nbm)
            rows = ba[tt].ravel()
            okr = rows >= 0
            np.add.at(D, rows[okr], HB[okr])
