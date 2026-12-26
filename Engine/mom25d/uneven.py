"""Uneven part of the field in an antipad (decision 58).

antipad.FrillModel lets the field of an antipad (barrel radius a, hole radius b) be axisymmetric: E = -grad U(r). A trace that
runs over the hole to the via comes in from one side, and for the part of the field that varies round the via the hole then
acts as solid copper: the trace over the hole has too little inductance (caged via through two planes, 10 GHz: S11 -41 dB,
Palace -16 dB, S21 phase 7 deg ahead). This module adds that part with a few smooth shapes per antipad, c = cos or sin(m phi),
m = 1 .. M, t = (r - a) / (b - a):

    "e":  E = -grad[R(r) c],    R = t sqrt(1 - t) cos(j pi t)      (0 at both rims, edge singularity at the plate)
    "h":  E = z x grad[Q(r) c], Q = 1, cos(pi t), then two with Q' ~ t sqrt(1 - t), t^2 sqrt(1 - t), then more cosines
                                                                   (Q' = tangential E 0 at both rims)

E along the rim of the hole goes to zero like the square root of the distance to it. Cosines (Q' linear there) converge slowly:
2 / 5 / 18 of them leave 39 / 30 / 26 pH too little inductance in a via through two planes, the four functions above 25 pH (decision 59).

Together they span every tangential field that is short-circuited by the rims, except the axisymmetric one, which FrillModel has.

All blocks are spectral. Any field in the plane is E = -grad P + z x grad X, P (TM) and X (TE) each c-like in phi times a
radial Hankel transform (known in closed form up to one integral over r, done once per hole size):

    "e":  P^ = Int R J_m r dr,  X^ = 0
    "h":  P^ = [Q(b) J_m(kb) - Q(a) J_m(ka)] / k^2 on dc/dphi  (radial E stops at the rims),
          X^ = Int Q J_m r dr + [r Q J_m'(kr)]_a^b / k

and P and X only see the TM and TE transmission lines of the section on each side:

    <g, Y l> = Int [jw eps0 y^e P_g P_l + y^h X_g X_l / (jw mu0)] k^2 A(k) k dk   (input admittances; minus the transfer
               admittances between the two plates of a closed section), A = the angular integral with the shift of the centres,
    <f, E_g> = Int P(level) div f dA + Int f . (z x grad X(level)) dA             for the traces,
    vertical currents: the total (conduction + displacement) current through the plate, weighted with P.

Same signs and symmetry as FrillModel, whose C and F they extend. Pairs of antipads further apart than their radii + CUT
section heights are left out. The plane has zero thickness.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j0, j1, jv, jvp

from .aperture import _input_admittance, _plane_currents
from .constants import C0, EPS0, MU0
from .integrals import TRI7_BARY, TRI7_W, quad_points

CUT = 15.0


def radial_q(j, t):
    """Q_j(t) of the "h" shapes, 0 <= t <= 1 (see above)."""
    t = np.asarray(t, float)
    if j == 0:
        return np.ones_like(t)
    if j in (2, 3):
        u = np.clip(1 - t, 0, 1)
        if j == 2:
            return 4 * (4 / 15 - u ** 1.5 * (2 / 3 - 2 / 5 * u))
        return 7 * (16 / 105 - u ** 1.5 * (2 / 3 - 4 / 5 * u + 2 / 7 * u ** 2))
    return np.cos((j if j == 1 else j - 2) * np.pi * t)


def shapes(spec):
    """[(kind, m, j, sine)] of one antipad for spec = (M, number of R, number of Q)."""
    M, nr, nq = spec
    return [(kind, m, j, sn) for m in range(1, M + 1) for sn in (False, True)
            for kind, n in (("e", nr), ("h", nq)) for j in range(n)]


def _trig(m, sine, deriv=False):
    """c(phi) (or dc/dphi) = sum over s = +1, -1 of coefficient exp(j s m phi)."""
    a = np.array([0.5 / 1j, -0.5 / 1j]) if sine else np.array([0.5 + 0j, 0.5 + 0j])
    return a * np.array([1j * m, -1j * m]) if deriv else a


def _angle(m1, c1, m2, c2, kr, d, theta):
    """A(k) = j^m1 (-j)^m2 Int c1 c2 exp(-j k d cos(alpha - theta)) d alpha."""
    out = 0.0
    for s, a in zip((1, -1), c1):
        for t, b in zip((1, -1), c2):
            n = s * m1 + t * m2
            if d == 0:
                out = out + (2 * np.pi * a * b if n == 0 else 0.0)
            else:
                out = out + 2 * np.pi * a * b * (-1j) ** n * np.exp(1j * n * theta) * _bessel(n, kr * d)
    return 1j ** m1 * (-1j) ** m2 * out


def _bessel(n, x):
    """J_n for any integer n; j0 / j1 and the recurrence for real x (jv is about ten times slower)."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        if np.any(x.imag):
            return jv(n, x)
        x = x.real
    if n < 0:
        return (-1) ** n * _bessel(-n, x)
    if n < 2:
        return j1(x) if n else j0(x)
    lo = x < 2 * n
    y = np.where(lo, 1.0, x)
    p, q = j0(y), j1(y)
    for i in range(1, n):
        p, q = q, 2 * i / y * q - p
    q[lo] = jv(n, x[lo])
    return q


class Hole:
    """Radial transforms of the shapes for one (a, b): P^(k), X^(k) and P(r) in the plane."""

    KB = 500.0  # transforms are dropped above k b = KB (self terms fall like k^-2: 1 / KB)

    def __init__(self, a, b, spec):
        self.a, self.b, self.spec = a, b, spec
        self.qa, self.qb = (np.array([float(radial_q(j, t)) for j in range(spec[2])]) for t in (0.0, 1.0))  # at the rims
        k = np.arange(0.0, self.KB + 20.0, 0.1) / b
        k[0] = 1e-6 / b
        self.kmax = self.KB / b
        self.k1 = 20.0 / b  # direct quadrature below
        self.tab = {m: CubicSpline(k, self._direct(m, k, 700), axis=-1) for m in range(1, spec[0] + 1)}

    def _direct(self, m, k, n):
        """(nR + nQ + nQ, K): P^ of the "e", P^ and X^ of the "h" shapes."""
        a, b, (_, nr, nq) = self.a, self.b, self.spec
        x, w = np.polynomial.legendre.leggauss(n)
        s, w = 0.5 * (x + 1), 0.5 * w
        t = 1 - s * s  # takes the square root at the plate edge
        r = a + (b - a) * t
        w = w * 2 * s * (b - a) * r
        J = np.concatenate([_bessel(m, np.multiply.outer(q, r)) @ np.stack(
            [w * t * s * np.cos(j * np.pi * t) for j in range(nr)] + [w * radial_q(j, t) for j in range(nq)], 1)
            for q in np.array_split(k, len(k) // 500 + 1)]).T
        ka, kb = k * a, k * b
        qa, qb = self.qa, self.qb
        Ja, Jb = _bessel(m, ka), _bessel(m, kb)
        Da, Db = jvp(m, ka), jvp(m, kb)
        P = [(qb[j] * Jb - qa[j] * Ja) / k ** 2 for j in range(nq)]
        X = [J[nr + j] + (b * qb[j] * Db - a * qa[j] * Da) / k for j in range(nq)]
        return np.stack([*J[:nr], *P, *X])

    def transforms(self, m, kr):
        out = np.zeros((self.spec[1] + 2 * self.spec[2], kr.size), complex)
        low = (np.abs(kr) < self.k1) | (kr.imag != 0)
        out[:, low] = self._direct(m, kr[low], 64)
        up = ~low & (kr.real < self.kmax)
        out[:, up] = self.tab[m](kr[up].real)
        return out

    def in_plane(self, m, r):
        """P(r) in the plane itself, (nR + nQ, n)."""
        a, b, (_, nr, nq) = self.a, self.b, self.spec
        r = np.asarray(r, float)
        t = np.clip((r - a) / (b - a), 0, 1)
        ra = (np.minimum(r, a) / np.maximum(r, a)) ** m / (2 * m)
        rb = (np.minimum(r, b) / np.maximum(r, b)) ** m / (2 * m)
        return np.stack([t * np.sqrt(1 - t) * np.cos(j * np.pi * t) for j in range(nr)]
                        + [self.qb[j] * rb - self.qa[j] * ra for j in range(nq)])


class UnevenField:
    """The shapes of all antipads of a FrillModel; unknowns after its rings, antipad by antipad."""

    def __init__(self, fm, spec):
        self.fm, self.spec = fm, tuple(spec)
        self.shapes = shapes(spec)
        self.ns, self.n0 = len(self.shapes), int(fm.offset[-1])
        self.n = self.ns * len(fm.frills)
        holes = {}
        for fr in fm.frills:
            if (fr["a"], fr["b"]) not in holes:
                holes[fr["a"], fr["b"]] = Hole(fr["a"], fr["b"], self.spec)
        self.hole = [holes[fr["a"], fr["b"]] for fr in fm.frills]
        self.xy = np.array([fr["xy"] for fr in fm.frills], float).reshape(-1, 2)
        nr, nq = self.spec[1:]
        # rows of Hole.transforms and angular functions of every shape
        self.P = [(m, j if kind == "e" else nr + j, _trig(m, sn, kind == "h")) for kind, m, j, sn in self.shapes]
        self.X = [None if kind == "e" else (m, nr + nq + j, _trig(m, sn)) for kind, m, j, sn in self.shapes]
        self.ms = range(1, self.spec[0] + 1)

    def cols(self, k):
        return slice(self.n0 + k * self.ns, self.n0 + (k + 1) * self.ns)

    def _side(self, greens, s, sd, eps, t, far, k0):
        """Path and admittances of section s seen from the plate below (sd = 1) or above it; the same for every antipad."""
        key = (s, sd)
        if key not in self._sides:
            fm = self.fm
            sub = greens._sub.get(s) if hasattr(greens, "_sub") else None
            amin, bmax = min(fr["a"] for fr in fm.frills), max(fr["b"] for fr in fm.frills)
            kr, wk = fm._path(sub, eps, k0, min(400.0 / amin, max(h.kmax for h in self.hole)), bmax)
            sec = fm.solver.stack.section_stack(s)
            yh, ye = _input_admittance(sec, kr, k0, "up" if sd > 0 else "dn")
            tr = None
            if far == "pec":
                from .antipad import _SideTL

                tl = _SideTL(eps, t, far, k0)
                tr = tl.admittances(kr, "h")[1], tl.admittances(kr, "e")[1]
            self._sides[key] = dict(sec=sec, sub=sub, kr=kr, wk=wk * kr, y=(yh, ye), tr=tr, T={})
        return self._sides[key]

    def _tf(self, S, k):
        h = self.hole[k]
        if id(h) not in S["T"]:
            S["T"][id(h)] = {m: h.transforms(m, S["kr"]) for m in self.ms}
        return S["T"][id(h)]

    def blocks(self, greens, omega, C, F):
        """Adds the columns of C (nb + nv, nf) and the rows and columns of F (nf, nf)."""
        fm, k0 = self.fm, omega / C0
        self._sides, rings, self_done = {}, {}, {}
        for k in range(len(fm.frills)):
            for sd, s, eps, t, far, plate in fm.sides[k]:
                S = self._side(greens, s, sd, eps, t, far, k0)
                kr, T1 = S["kr"], self._tf(S, k)
                for l, fr2 in enumerate(fm.frills):
                    if fr2["plane"] == fm.frills[k]["plane"]:
                        ys, sg = S["y"], 1.0
                    elif far == "pec" and any(s2 == s and sd2 == -sd for sd2, s2, *_ in fm.sides[l]):
                        ys, sg = S["tr"], -1.0
                    else:
                        continue
                    dx, dy = self.xy[l] - self.xy[k]
                    d = float(np.hypot(dx, dy))
                    if d > self.hole[k].b + self.hole[l].b + CUT * sum(t):
                        continue
                    ck = self.cols(k)
                    key = (s, sd, sg, id(self.hole[k]), id(self.hole[l]), round(dx, 10), round(dy, 10))
                    if key not in self_done:
                        th = float(np.arctan2(dy, dx))
                        KP = sg * 1j * omega * EPS0 * ys[1] * kr ** 2 * S["wk"]
                        KX = sg / (1j * omega * MU0) * ys[0] * kr ** 2 * S["wk"]
                        T2 = self._tf(S, l)
                        B = np.zeros((self.ns, self.ns), complex)
                        for K, A1 in ((KP, self.P), (KX, self.X)):
                            for i, p in enumerate(A1):
                                for j, q in enumerate(A1):
                                    if p is None or q is None:
                                        continue
                                    if d == 0:
                                        ang = _angle(p[0], p[2], q[0], q[2], kr, 0, 0) if p[0] == q[0] else 0.0
                                        if abs(ang) < 1e-14:
                                            continue
                                    else:
                                        ang = _angle(p[0], p[2], q[0], q[2], kr, d, th)
                                    B[i, j] += (K * ang * T1[p[0]][p[1]] * T2[q[0]][q[1]]).sum()
                        R = None
                        if d > 0:  # rings of the other antipad
                            rk = (id(self.hole[l]), s, sd)
                            if rk not in rings:
                                rings[rk] = fm.ring_spectra(kr, fm.nodes[l]) / (2 * np.pi)
                            R = np.array([[(KP * _angle(p[0], p[2], 0, _trig(0, False), kr, d, th) * T1[p[0]][p[1]] * w).sum()
                                           for w in rings[rk]] for p in self.P])
                        self_done[key] = B, R
                    B, R = self_done[key]
                    F[ck, self.cols(l)] += B
                    if R is not None:
                        o = slice(fm.offset[l], fm.offset[l + 1])
                        F[ck, o] += R
                        F[o, ck] += R.T
        self._traces(C)

    def _traces(self, C):
        """<f, E_g> of the traces on every level of the two sections at each antipad."""
        fm = self.fm
        sol = fm.solver
        st, m, geom = sol.stack, sol.mesh, sol.via_geometry()
        k0 = None
        tabs = {}
        qp = quad_points(m.verts, TRI7_BARY)
        nr, nq = self.spec[1:]
        for k, fr in enumerate(fm.frills):
            h, xy = self.hole[k], self.xy[k]
            for sd, s, eps, t, far, plate in fm.sides[k]:
                S = self._sides[s, sd]
                k0 = fm._k0
                rcut = h.b + CUT * float(sum(t))
                # whole basis functions only: P and X of an "h" shape fall slowly, their fields cancel only over both triangles
                near = np.hypot(*(m.centroid - xy).T) < rcut
                near &= np.isin(m.tri_layer, [q for q, n in enumerate(m.layer_names) if st.section(n) == s])
                full = near[m.tp] & (near[m.tm] | (m.tm < 0))
                for name in m.layer_names:
                    if st.section(name) != s:
                        continue
                    lev = m.layer_names.index(name)
                    on = np.nonzero(near & (m.tri_layer == lev))[0]
                    if not on.size:
                        continue
                    key = (id(h), s, sd, name)
                    if key not in tabs:
                        src = S["sec"].metals[name]
                        # voltage at the level per volt in the plane = -+ plate current per unit current at the level
                        Ih, Ie = _plane_currents(S["sec"], S["kr"], k0, src, "up" if sd > 0 else "dn")
                        rmax = rcut + 1.5 * geom.size.max()
                        rr = np.linspace(0, 2 * h.b, 90)  # steps b / 45, further out 4 % of r
                        rr = np.r_[rr[:-1], np.geomspace(2 * h.b, rmax, max(int(np.log(rmax / (2 * h.b)) / 0.04), 4))]
                        rr[0] = 1e-6 * h.b
                        T = self._tf(S, k)
                        tabs[key] = {}
                        keep = np.abs(Ie) + np.abs(Ih) > 1e-11 * (np.abs(Ie) + np.abs(Ih)).max()
                        kk = S["kr"][keep]
                        for mm in self.ms:
                            W = T[mm][:, keep] * S["wk"][keep]
                            W = np.concatenate([W[:nr + nq] * (-sd * Ie[keep]), W[nr + nq:] * (-sd * Ih[keep])])
                            cp = kk.imag != 0
                            V = _bessel(mm, np.multiply.outer(rr, kk[cp])) @ W[:, cp].T
                            V = V + _bessel(mm, np.multiply.outer(rr, kk[~cp].real)) @ W[:, ~cp].T
                            tabs[key][mm] = CubicSpline(rr, V, axis=0)
                    p = qp[on] - xy
                    r = np.hypot(p[..., 0], p[..., 1])
                    ph = np.arctan2(p[..., 1], p[..., 0])
                    w = TRI7_W[None, :] * m.area[on][:, None]
                    r = np.maximum(r, 1e-6 * h.b)
                    er = np.stack([np.cos(ph), np.sin(ph)], -1)
                    ep = np.stack([-er[..., 1], er[..., 0]], -1)
                    rho = qp[on][:, None] - m.verts[on][:, :, None]  # (n, 3, 7, 2)
                    bt = geom.b[on]
                    ok = (bt >= 0) & full[bt]
                    val = {mm: tabs[key][mm](r) for mm in self.ms}
                    der = {mm: tabs[key][mm](r, 1) for mm in self.ms}
                    for i, (kind, mm, j, sn) in enumerate(self.shapes):
                        c, dc = (np.sin(mm * ph), mm * np.cos(mm * ph)) if sn else (np.cos(mm * ph), -mm * np.sin(mm * ph))
                        _, row, _ = self.P[i]
                        P = val[mm][..., row] * (dc if kind == "h" else c)
                        v = geom.cV[on] * (P * w).sum(1)[:, None]
                        if kind == "h":
                            row = nr + nq + j
                            E = (der[mm][..., row] * c)[..., None] * ep - (val[mm][..., row] * dc / r)[..., None] * er
                            v = v + geom.cA[on] * np.einsum("nq,nqd,niqd->ni", w, E, rho)
                        np.add.at(C[:, self.n0 + k * self.ns + i], bt[ok], v[ok])

    def vertical(self, pieces, secs, xy, nv):
        """Coupling to the vertical currents, (2 nv, nf): pulses, then linear functions (columns of this class only).
        pieces, secs, xy: as in viawave.ViaWave."""
        fm = self.fm
        out = np.zeros((2 * nv, self.n0 + self.n), complex)
        nrq = self.spec[1] + self.spec[2]
        cache = {}
        for k in range(len(fm.frills)):
            h = self.hole[k]
            for sd, s, *_ in fm.sides[k]:
                if s not in pieces or not pieces[s][1]:
                    continue
                S = self._sides[s, sd]
                if (s, sd) not in cache:
                    cache[s, sd] = secs[s].plate_current(S["kr"], sd < 0)
                pc, sp = cache[s, sd]
                rows = pieces[s][1]
                seg = np.array([q[0] for q in rows])
                fn = np.array([2 * q[1] for q in rows])
                c0, c1 = np.array([[q[2], q[3]] for q in rows]).T
                p = xy[seg] - self.xy[k]
                d = np.round(np.hypot(p[:, 0], p[:, 1]), 11)
                ph = np.arctan2(p[:, 1], p[:, 0])
                T = self._tf(S, k)
                for mm in self.ms:
                    key = (s, sd, id(h), mm)
                    tab = cache.setdefault(key, {})
                    new = np.array([x for x in np.unique(d) if x not in tab])
                    if new.size:
                        W = T[mm][:nrq] * S["wk"]
                        amp = np.abs(W).max(0) * np.abs(pc).max(0)
                        kp = amp > 1e-11 * amp.max()
                        A = W[:, None, kp] * pc[None][:, :, kp]  # (rows, functions, K)
                        P0 = h.in_plane(mm, new)
                        for q in np.array_split(np.arange(new.size), new.size // 100 + 1):
                            V = np.einsum("dk,rfk->drf", _bessel(mm, np.multiply.outer(new[q], S["kr"][kp])), A)
                            V = V + P0[:, q].T[:, :, None] * sp
                            tab.update(zip(new[q], V))
                    V = np.array([tab[x] for x in d])  # (pieces, rows, functions)
                    Vp = V[np.arange(d.size), :, fn]
                    Vl = V[np.arange(d.size), :, fn + 1]
                    for i, (kind, m_, j, sn) in enumerate(self.shapes):
                        if m_ != mm:
                            continue
                        c, dc = (np.sin(mm * ph), mm * np.cos(mm * ph)) if sn else (np.cos(mm * ph), -mm * np.sin(mm * ph))
                        a = sd * (dc if kind == "h" else c)
                        col, row = self.n0 + k * self.ns + i, self.P[i][1]
                        np.add.at(out[:, col], seg, a * Vp[:, row])
                        np.add.at(out[:, col], nv + seg, a * (c0 * Vp[:, row] + c1 * Vl[:, row]))
        return out
