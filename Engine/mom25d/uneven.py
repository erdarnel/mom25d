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

Same signs and symmetry as FrillModel, whose C and F they extend. The plane has zero thickness.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import jvp

from .bessel import ENABLED, NMAX, SMALL, j0, j1, jv
from .aperture import _input_admittance, _plane_currents
from .constants import C0, EPS0, MU0
from .integrals import TRI7_BARY, TRI7_W, quad_points
from .radial import Radial, hankel_sum, radii

FAR = 12.0  # triangles further from an antipad than this many times their size: the field in their middle only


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


def _bessel(n, x):
    """J_n for any integer n; j0 / j1 and the recurrence for real x (jv is about ten times slower)."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        if np.any(x.imag):
            return jv(n, x)
        x = x.real
    if ENABLED and x.size >= SMALL and abs(n) <= NMAX:
        return jv(n, x)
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


def _bessels(nmax, x):
    """[J_0 .. J_nmax](x), by one recurrence for real x."""
    x = np.asarray(x)
    if np.iscomplexobj(x):
        if np.any(x.imag):
            real = x.imag == 0
            out = np.empty((nmax + 1, x.size), complex)
            out[:, real] = _bessels(nmax, x.real[real])
            out[:, ~real] = [jv(n, x[~real]) for n in range(nmax + 1)]
            return out
        x = x.real
    out = np.empty((max(nmax, 1) + 1, x.size))
    out[0], out[1] = j0(x), j1(x)
    y = np.where(x < 2 * nmax, 1.0, x)
    for n in range(2, nmax + 1):
        out[n] = 2 * (n - 1) / y * out[n - 1] - out[n - 2]
    lo = x < 2 * nmax
    for n in range(2, nmax + 1):
        out[n, lo] = jv(n, x[lo])
    return out[: nmax + 1]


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
        self.frills = [fr for fr in fm.frills if "sides" not in fr]  # the holes of ports (last in fm.frills) have their TEM field only
        self.n = self.ns * len(self.frills)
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
            from .antipad import section_greens

            fm = self.fm
            sub = section_greens(greens, s)
            amin, bmax = min(fr["a"] for fr in fm.frills), max(fr["b"] for fr in fm.frills)
            kr, wk = fm._path(sub, eps, k0, min(400.0 / amin, max(h.kmax for h in self.hole)), bmax)
            sec = fm.stack.section_stack(s)
            yh, ye = _input_admittance(sec, kr, k0, "up" if sd > 0 else "dn")
            tr = None
            if far == "pec":
                from .antipad import _SideTL

                tl = _SideTL(eps, t, far, k0)
                tr = tl.admittances(kr, "h")[1], tl.admittances(kr, "e")[1]
            self._sides[key] = dict(sec=sec, sub=sub, kr=kr, wk=wk * kr, y=(yh, ye), tr=tr, T={}, J={})
        return self._sides[key]

    def _tf(self, S, k):
        h = self.hole[k]
        if id(h) not in S["T"]:
            S["T"][id(h)] = {m: h.transforms(m, S["kr"]) for m in self.ms}
        return S["T"][id(h)]

    @staticmethod
    def _couple(K, A1, T1, A2, T2, J, theta):
        """Sum over the path of K(k) f_i(k) g_j(k) A_ij(k) for the functions A1 (radial transforms T1) of one antipad and A2 (T2)
        of another in the direction theta, with the angular integral
        A = j^m1 (-j)^m2 Int c1 c2 exp(-j k d cos(alpha - theta)) d alpha, a sum of Bessel functions of the orders +-m1 +-m2.
        J: J_0, J_1 .. of k d, or [1.0] for the antipad itself. Functions (m, row of the transforms, _trig) or None."""
        out = np.zeros((len(A1), len(A2)), complex)
        for m1 in {p[0] for p in A1 if p}:
            i = [n for n, p in enumerate(A1) if p and p[0] == m1]
            f, c1 = T1[m1][[A1[n][1] for n in i]] * K, np.array([A1[n][2] for n in i])
            for m2 in {q[0] for q in A2 if q}:
                j = [n for n, q in enumerate(A2) if q and q[0] == m2]
                g, c2 = T2[m2][[A2[n][1] for n in j]].T, np.array([A2[n][2] for n in j])
                sums = {}
                for s, a in zip((1, -1), c1.T):
                    for t, b in zip((1, -1), c2.T):
                        n = s * m1 + t * m2
                        if abs(n) >= len(J):  # the antipad itself: only n = 0 is left of the integral
                            continue
                        if abs(n) not in sums:
                            sums[abs(n)] = (f * J[abs(n)]) @ g
                        w = 2 * np.pi * 1j ** m1 * (-1j) ** m2 * (-1j) ** n * np.exp(1j * n * theta) * ((-1) ** n if n < 0 else 1)
                        out[np.ix_(i, j)] += w * np.outer(a, b) * sums[abs(n)]
        return out

    def blocks(self, greens, omega, C, F):
        """Adds the columns of C (nb + nv, nf) and the rows and columns of F (nf, nf)."""
        fm, k0 = self.fm, omega / C0
        self._sides, rings, self_done = {}, {}, {}
        for k in range(len(self.frills)):
            for sd, s, eps, t, far, plate in fm.sides[k]:
                S = self._side(greens, s, sd, eps, t, far, k0)
                kr, T1 = S["kr"], self._tf(S, k)
                for l, fr2 in enumerate(fm.frills):
                    if any(s2 == s and sd2 == sd for sd2, s2, *_ in fm.sides[l]):
                        ys, sg = S["y"], 1.0
                    elif far == "pec" and any(s2 == s and sd2 == -sd for sd2, s2, *_ in fm.sides[l]):
                        ys, sg = S["tr"], -1.0
                    else:
                        continue
                    dx, dy = self.xy[l] - self.xy[k]
                    d = float(np.hypot(dx, dy))
                    ck = self.cols(k)
                    key = (s, sd, sg, id(self.hole[k]), id(self.hole[l]), fr2["nr"], round(dx, 10), round(dy, 10))
                    if key not in self_done:
                        th = float(np.arctan2(dy, dx))
                        KP = sg * 1j * omega * EPS0 * ys[1] * kr ** 2 * S["wk"]
                        KX = sg / (1j * omega * MU0) * ys[0] * kr ** 2 * S["wk"]
                        T2 = self._tf(S, l)
                        J = S["J"].get(round(d, 10)) if d > 0 else [1.0]
                        if J is None:
                            J = S["J"][round(d, 10)] = _bessels(2 * self.spec[0], kr * d)
                        B = self._couple(KP, self.P, T1, self.P, T2, J, th) + self._couple(KX, self.X, T1, self.X, T2, J, th)
                        R = None
                        if d > 0:  # rings of the other antipad
                            rk = (id(self.hole[l]), fr2["nr"], s, sd)
                            if rk not in rings:
                                rings[rk] = np.asarray(fm.ring_spectra(kr, fm.nodes[l])) / (2 * np.pi)
                            ring = [(0, q, _trig(0, False)) for q in range(len(rings[rk]))]
                            R = self._couple(KP, self.P, T1, ring, {0: rings[rk]}, J, th)
                        self_done[key] = B, R
                    B, R = self_done[key]
                    if l < len(self.frills):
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
        st, m, geom = fm.stack, sol.mesh, sol.via_geometry()
        k0, tabs = fm._k0, {}
        # basis functions from integrals over triangles: charge, and f = cA (r - vertex)
        slot, corner = np.nonzero(geom.b >= 0)
        B = [csr_matrix((v[slot, corner], (geom.b[slot, corner], slot)), (len(C), m.area.size))
             for v in (geom.cV, geom.cA, geom.cA * m.verts[..., 0], geom.cA * m.verts[..., 1])]
        qp = quad_points(m.verts, TRI7_BARY)
        nr, nq = self.spec[1:]
        self.ends = np.zeros((2 * geom.nv, self.n0 + self.n), complex)
        if geom.nv:  # end charges per area: pulses +1 / -1, linear functions +1 at both ends
            pad = np.nonzero(geom.pad_pos >= 0)[0]
            D = coo_matrix(np.hstack([geom.Dvia, np.abs(geom.Dvia)])[geom.pad_pos[pad]].T)
            ends = csr_matrix((D.data, (D.row, pad[D.col])), (2 * geom.nv, m.area.size))
        for k in range(len(self.frills)):
            h, xy = self.hole[k], self.xy[k]
            tri = np.zeros((4, m.area.size, self.ns), complex)
            for sd, s, eps, *_ in fm.sides[k]:
                S = self._sides[s, sd]
                dist = np.hypot(*(m.centroid - xy).T)
                kmax = k0 * np.sqrt(np.abs(eps).max())
                for name in m.layer_names:
                    if st.section(name) != s:
                        continue
                    lev = m.layer_names.index(name)
                    every = m.tri_layer == lev
                    if not every.any():
                        continue
                    key = (id(h), s, sd, name)
                    rmax = dist[every].max() + 1.5 * geom.size.max()
                    if key not in tabs or tabs[key]["rmax"] < rmax:
                        src = S["sec"].metals[name]
                        # voltage at the level per volt in the plane = -+ plate current per unit current at the level
                        Ih, Ie = _plane_currents(S["sec"], S["kr"], k0, src, "up" if sd > 0 else "dn")
                        rmax = max(rmax, 0.8 * sol.rho_max)
                        rr = radii(h.b, rmax, kmax)
                        rr[0] = 1e-6 * h.b
                        T = self._tf(S, k)
                        tabs[key] = {"rmax": rmax}
                        keep = np.abs(Ie) + np.abs(Ih) > 1e-11 * (np.abs(Ie) + np.abs(Ih)).max()
                        kk = S["kr"][keep]
                        for mm in self.ms:
                            W = T[mm][:, keep] * S["wk"][keep]
                            W = np.concatenate([W[:nr + nq] * (-sd * Ie[keep]), W[nr + nq:] * (-sd * Ih[keep])])
                            tabs[key][mm] = CubicSpline(rr, hankel_sum(mm, rr, kk, W), axis=0)
                    close = dist < FAR * geom.size + h.b
                    for on, q, wq in ((np.nonzero(every & close)[0], None, TRI7_W), (np.nonzero(every & ~close)[0], m.centroid, np.ones(1))):
                        if on.size:
                            self._triangles(tri, k, tabs[key], on, qp[on] if q is None else q[on][:, None], wq, m.area)
            o = slice(self.n0 + k * self.ns, self.n0 + (k + 1) * self.ns)
            C[:len(B[0].indptr) - 1, o] += B[0] @ tri[0] + B[1] @ tri[1] - B[2] @ tri[2] - B[3] @ tri[3]
            if geom.nv:
                self.ends[:, o] += ends @ tri[0]

    def _triangles(self, out, k, tab, on, pts, wq, area):
        """Integrals over the triangles `on` of the field of antipad k (splines tab) at the points pts (n, q, 2), weights wq, added to out
        (4, triangles, shapes): potential, E . r, E_x, E_y."""
        h, xy, (nr, nq) = self.hole[k], self.xy[k], self.spec[1:]
        p = pts - xy
        r = np.maximum(np.hypot(p[..., 0], p[..., 1]), 1e-6 * h.b)
        ph = np.arctan2(p[..., 1], p[..., 0])
        w = wq[None, :] * area[on][:, None]
        ex, ey = np.cos(ph), np.sin(ph)
        for mm in self.ms:
            V, D = tab[mm](r), tab[mm](r, 1)
            for sn in (False, True):
                c, dc = (np.sin(mm * ph), mm * np.cos(mm * ph)) if sn else (np.cos(mm * ph), -mm * np.sin(mm * ph))
                use = [(i, kind, j) for i, (kind, m_, j, s_) in enumerate(self.shapes) if m_ == mm and s_ == sn]
                for kind in ("e", "h"):
                    cols = [i for i, q, _ in use if q == kind]
                    if not cols:
                        continue
                    f = w * (dc if kind == "h" else c)
                    out[0][np.ix_(on, cols)] += np.einsum("nq,nqa->na", f, V[..., [self.P[i][1] for i in cols]])
                    if kind == "h":
                        rows = [nr + nq + j for _, q, j in use if q == "h"]
                        a, b = D[..., rows] * (w * c)[..., None], V[..., rows] * (w * dc / r)[..., None]  # along phi, along -r
                        Ex, Ey = -ey[..., None] * a - ex[..., None] * b, ex[..., None] * a - ey[..., None] * b
                        out[1][np.ix_(on, cols)] += (Ex * pts[..., :1] + Ey * pts[..., 1:]).sum(1)
                        out[2][np.ix_(on, cols)] += Ex.sum(1)
                        out[3][np.ix_(on, cols)] += Ey.sum(1)

    def vertical(self, pieces, secs, xy, nv):
        """Coupling to the vertical currents, (2 nv, nf): pulses, then linear functions (columns of this class only), with the charges
        at their ends on the pad's triangles from _traces.
        pieces, secs, xy: as in viawave.ViaWave."""
        fm = self.fm
        out = self.ends.copy()
        nrq = self.spec[1] + self.spec[2]
        cache = {}
        for k in range(len(self.frills)):
            h = self.hole[k]
            for sd, s, eps, _, _, plate in fm.sides[k]:
                if s not in pieces or not pieces[s][1]:
                    continue
                S = self._sides[s, sd]
                if (s, sd) not in cache:
                    cache[s, sd] = fm.piece_current(secs[s], S["sub"], S["kr"], sd, plate)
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
                    if key not in cache:
                        W = (T[mm][:nrq] * S["wk"])[:, None] * pc[None]  # (rows, functions, K)
                        cache[key] = Radial(mm, S["kr"], W.reshape(-1, W.shape[-1]), h.b, fm._k0 * np.sqrt(np.abs(eps).max()))
                    V = cache[key](d).reshape(d.size, nrq, -1) + h.in_plane(mm, d).T[:, :, None] * sp  # (pieces, rows, functions)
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
