"""MPIE / RWG method-of-moments solver and port de-embedding."""

import time
import warnings
import zlib
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla


def _dense_solve(Z, B):
    """Z X = B for the dense solve. scipy's LAPACK is LP64 (32-bit indices) in the standard wheels: from
    2 N^2 >= 2^31 (N >= ~32.8 k, counting the complex matrix as doubles) its LU overwrote memory and the process
    died with an access violation (N 44 431 and 51 734 on a Windows station, 2026-11-25). Above that size use
    numpy's LAPACK when it is ILP64 (numpy >= 2 wheels: scipy-openblas64), which holds one more N x N copy."""
    n = Z.shape[0]
    if 2 * n * n >= 2 ** 31 - 1:
        if not _numpy_ilp64():
            raise MemoryError(f"N = {n}: too large for an LP64 LAPACK and numpy's LAPACK is not ILP64; "
                              "use method='hmatrix' or a smaller model")
        print(f"dense solve: N {n}, numpy ILP64 LAPACK (one extra N x N copy, {16 * n * n / 1e9:.1f} GB)", flush=True)
        return np.linalg.solve(Z, B)
    # the LU of Z^T: Z is stored by rows, so its transpose needs no reordered copy
    return sla.lu_solve(sla.lu_factor(Z.T, overwrite_a=True, check_finite=False), B, trans=1, check_finite=False)


def _numpy_ilp64():
    try:
        lap = np.show_config(mode="dicts")["Build Dependencies"]["lapack"]
        return "USE64BITINT" in str(lap.get("openblas configuration", "")) or "openblas64" in str(lap).lower()
    except Exception:  # noqa: BLE001
        return False
import scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.special import hankel2, kv

from . import _fast, analytic
from .constants import C0, EPS0, MU0
from .greens import GroundedSlabGreens
from .integrals import TRI3_BARY, TRI3_W, TRI7_BARY, TRI7_W, potential_integrals, quad_points
from .sheetloss import gram_loss, wall_values


@dataclass
class Substrate:
    """Grounded dielectric slab with conductors on top.

    eps_r, h, tand : substrate permittivity, thickness [m], loss tangent
    sigma, t       : conductor conductivity [S/m] and thickness [m];
                     sigma=None means perfect conductors
    ground_loss    : include the ground plane's conductor loss (same sigma, t);
                     False gives the older strip-only loss
    """

    eps_r: float
    h: float
    tand: float = 0.0
    sigma: float = None
    t: float = 35e-6
    ground_loss: bool = True

    @property
    def lossless(self):
        return not self.tand and not self.sigma

    def surface_impedance(self, freq):
        if not self.sigma:
            return 0.0
        w = 2 * np.pi * freq
        kc = np.sqrt(1j * w * MU0 * self.sigma)
        # one-sided skin-effect impedance of a slab, -> 1/(sigma t) at DC
        return kc / self.sigma / np.tanh(kc * self.t)


    def to_stackup(self):
        from .layered import Stackup

        return Stackup.microstrip(self.eps_r, self.h, self.tand, self.sigma, self.t, self.ground_loss)


# ---------------------------------------------------------------------- vias
def _filament_mutual(l, d):
    """Partial mutual inductance of two parallel, aligned filaments of length
    l at distance d (with d = radius: partial self inductance of a tube)."""
    return MU0 * l / (2 * np.pi) * (np.arcsinh(l / d) - np.sqrt(1 + (d / l) ** 2) + d / l)


def _filament_mutual_z(a1, a2, b1, b2, d):
    """Partial mutual inductance of parallel z-directed filaments spanning
    [a1, a2] and [b1, b2] at lateral distance d (Grover)."""
    f = lambda s: s * np.arcsinh(s / d) - np.sqrt(s * s + d * d)  # noqa: E731
    return MU0 / (4 * np.pi) * (f(a2 - b1) - f(a2 - b2) - f(a1 - b1) + f(a1 - b2))


def via_inductance(vias, h, k=0.0, spans=None):
    """Partial inductance matrix [H] of vertical via currents, including
    their images in the ground plane (quasi-static).

    vias  : objects with .xy and .drill
    h     : via length for grounding vias from z = h to 0 (if spans is None)
    spans : [(z_bottom, z_top), ...] per via, for vias between any levels
    k     : substrate wavenumber for a retarded kernel (grounding vias only;
            the solver keeps k = 0, see CLAUDE.md)
    """
    xy = np.array([v.xy for v in vias], float).reshape(-1, 2)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    np.fill_diagonal(d, [0.5 * v.drill for v in vias])
    if spans is not None:
        z = np.asarray(spans, float).reshape(-1, 2)
        a1, a2 = z[:, None, 0], z[:, None, 1]
        b1, b2 = z[None, :, 0], z[None, :, 1]
        # segment + image of the other segment (vertical images keep direction)
        return _filament_mutual_z(a1, a2, b1, b2, d) + _filament_mutual_z(a1, a2, -b2, -b1, d)
    L = 0.5 * _filament_mutual(2 * h, d)
    if k:
        # smooth remainder Int Int (e^{-jkR} - 1)/R dz dz' over [-h, h]^2
        t, w = np.polynomial.legendre.leggauss(12)
        z, w = h * t, h * w
        dz = z[:, None] - z[None, :]
        R = np.sqrt(d[..., None, None] ** 2 + dz ** 2)
        kr = k * R
        rem = np.where(np.abs(kr) > 1e-8, np.expm1(-1j * kr) / np.where(R > 0, R, 1), -1j * k)
        L = L + 0.5 * MU0 / (4 * np.pi) * np.einsum("...ij,i,j->...", rem, w, w)
    return L


def via_impedance(vias, spans, omega, sections, box=None):
    """Impedance matrix [ohm] of the vertical via currents (vector-potential
    part), for via segments in a stack split into sections by PEC planes.

    spans    : [(z_bottom, z_top), ...] per segment (absolute z)
    sections : [(z_bottom, z_top, k_tem or None), ...] (Stackup.via_sections)

    Each segment is cut into its pieces per section; pieces in the same
    section couple, the planes shield sections from each other (antipads
    are not modelled). Open section (air above): quasi-static partial
    inductances of piece + image in the plane below (= via_inductance), no
    image without a plane below (z_bottom = -inf).
    Closed section (PEC below and above, height d): parallel-plate modes,

        Z_ab = w mu0 l_a l_b / (4 d) H0(2)(k rho)                  (TEM)
             + jw mu0 / (pi d) sum_n K0(q_n rho) c_n(a) c_n(b)    (TM_n)

    c_n = Int_piece cos(n pi z / d) dz, q_n = sqrt((n pi / d)^2 - k^2).
    The TEM term is the radial wave a via launches between the planes; its
    real part is power lost to the (infinite) plane cavity. Self terms use
    rho = drill / 2.

    box : BoxedGreens of a shielding box: the TEM kernel becomes the box's (mode sum, with its resonances),
    evanescent and quasi-static parts add the nearest images in the side walls.
    """
    xy = np.array([v.xy for v in vias], float).reshape(-1, 2)
    rho = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    rad = np.array([0.5 * v.drill for v in vias])
    # coincident vias (e.g. a DXF via on top of a GCPW feed's fence via): treat the pair like one barrel (distance =
    # drill radius) -- rho = 0 made the closed-section TM_n sum divide by zero (2026-10-15)
    same = rho < 1e-12
    rho = np.where(same, np.minimum(rad[:, None], rad[None, :]), rho)
    np.fill_diagonal(rho, rad)
    spans = np.asarray(spans, float).reshape(-1, 2)
    nv = len(spans)
    Z = np.zeros((nv, nv), complex)
    images = [] if box is None else box.image_offsets(xy, 1)
    for zb, zt, k in sections:
        plane = np.isfinite(zb)
        zb = zb if plane else 0.0
        a1 = np.clip(spans[:, 0], zb, zt) - zb  # piece in local coordinates
        a2 = np.clip(spans[:, 1], zb, zt) - zb
        on = np.nonzero(a2 - a1 > 1e-12 * (zt - zb))[0]
        if not on.size:
            continue
        a1, a2, r = a1[on], a2[on], rho[np.ix_(on, on)]
        d = zt - zb
        if k is None:
            p1, p2 = a1[:, None], a2[:, None]
            q1, q2 = a1[None, :], a2[None, :]
            L = _filament_mutual_z(p1, p2, q1, q2, r)
            if plane:
                L = L + _filament_mutual_z(p1, p2, -q2, -q1, r)
            for sg, ri in images:
                ri = ri[np.ix_(on, on)]
                L = L + sg * (_filament_mutual_z(p1, p2, q1, q2, ri) + _filament_mutual_z(p1, p2, -q2, -q1, ri))
            Zs = 1j * omega * L
        else:
            la = a2 - a1
            if box is None:
                Zs = omega * MU0 / (4 * d) * np.outer(la, la) * hankel2(0, k * r)
            else:
                Zs = 1j * omega * MU0 / d * np.outer(la, la) * box.tem(k, xy[on], r)
            nmax = int(np.ceil(40 * d / (np.pi * r.min()))) + 1
            n = np.arange(1, nmax + 1)
            kn = n * np.pi / d
            c = (np.sin(kn * a2[:, None]) - np.sin(kn * a1[:, None])) / kn  # (P, n)
            if np.abs(c).max() > 1e-12 * d:  # pieces filling the gap have no TM_n part
                qn = np.sqrt(kn**2 - k**2 + 0j)
                K = kv(0, np.multiply.outer(r, qn))
                for sg, ri in images:
                    K = K + sg * kv(0, np.multiply.outer(ri[np.ix_(on, on)], qn))
                Zs = Zs + 1j * omega * MU0 / (np.pi * d) * np.einsum("ijn,in,jn->ij", K, c, c)
        Z[np.ix_(on, on)] += Zs
    return Z


# ------------------------------------------------------- thick-metal side walls
WALL_CUTOFF = 40.0  # wall-wall mutual inductances kept within this many wall heights


def wall_impedance(mesh, stack):
    """Vertical-current part of the side-wall bases of thick metal
    (Mesh.wall, Layout.add_thickness), or None without walls.

    Wall basis m carries the vertical current l_m x_m, uniform over its
    l_m x h strip (h = distance between the layer and its twin level). As
    for vias, horizontal and vertical currents do not couple (quasi-static
    PEEC); wall-wall pairs get jw l_m l_n M_mn with M the partial mutual
    inductance of parallel z filaments (self: at the strip's geometric mean
    distance 0.2235 l) plus their first images in the PEC planes bounding
    the stack section, kept within WALL_CUTOFF * h. Conductor loss: Zs h l
    per wall.

    Returns dict(rows, cols, L [H, incl. l l], hl = h l per wall, idx)."""
    from scipy.spatial import cKDTree

    w = np.nonzero(getattr(mesh, "wall", np.zeros(0, bool)))[0]
    if not w.size:
        return None
    lay = mesh.edge_layer[w]
    twin = mesh.tri_layer[mesh.tm[w]]
    zl = np.array([stack.level_z(n) for n in mesh.layer_names])
    zb, zt = np.minimum(zl[lay], zl[twin]), np.maximum(zl[lay], zl[twin])
    sec = np.array([stack.section(mesh.layer_names[k]) for k in lay])
    zlo = stack.z[np.array(stack.bounds)[sec]]
    zhi = np.array([stack.z[stack.bounds[s + 1]] if stack.section_top_pec(s) else np.nan for s in sec])
    xy, l = mesh.edge_mid[w], mesh.edge_len[w]
    h = zt - zb
    pairs = cKDTree(xy).query_pairs(WALL_CUTOFF * h.max(), output_type="ndarray")
    i = np.r_[np.arange(w.size), pairs[:, 0]]
    j = np.r_[np.arange(w.size), pairs[:, 1]]
    keep = sec[i] == sec[j]
    i, j = i[keep], j[keep]
    d = np.linalg.norm(xy[i] - xy[j], axis=1)
    d[: w.size] = 0.2235 * l  # self: geometric mean distance of a strip
    # Walls of different metal levels can share an x-y position (e.g. an L1 and an L2 strip edge
    # on the same grid line of a Manhattan mesh): d = 0 makes the filament formula 0 * inf = NaN.
    # Treat close pairs as strips: no closer than the geometric mean distance of the shorter one.
    d = np.maximum(d, 0.2235 * np.minimum(l[i], l[j]))
    a1, a2, b1, b2 = zb[i], zt[i], zb[j], zt[j]
    M = _filament_mutual_z(a1, a2, b1, b2, d)
    if stack.bottom == "gnd":
        M += _filament_mutual_z(a1, a2, 2 * zlo[j] - b2, 2 * zlo[j] - b1, d)  # vertical images keep direction
    up = ~np.isnan(zhi[j])
    M[up] += _filament_mutual_z(a1[up], a2[up], 2 * zhi[j][up] - b2[up], 2 * zhi[j][up] - b1[up], d[up])
    L = l[i] * l[j] * M
    off = i != j
    return dict(idx=w, rows=np.r_[w[i], w[j][off]], cols=np.r_[w[j], w[i][off]], L=np.r_[L, L[off]],
                hl=h * l)


# ---------------------------------------------------------------------- assembly
def _cmatmul(a, b):
    """complex @ real via two real products (numpy's mixed-type batched
    matmul falls back to a very slow non-BLAS loop)."""
    a = np.ascontiguousarray(a)
    b = np.ascontiguousarray(b)
    return np.matmul(a.real, b) + 1j * np.matmul(a.imag, b)


def _source_potentials(kern, r, pts, w, near_static=None):
    """Inner integrals over source triangles at observation points r (M,2).

    kern : kernel pair (smooth(rho) -> S_A, S_V; leading cA, cV / (4 pi R),
           R = sqrt(rho^2 + dz^2))
    Returns K0A (Nq,M), K1A (Nq,M,2), K0V (Nq,M):
        K0A = Int gA dS',  K1A = Int r' gA dS',  K0V = Int gV dS'.
    Near sources (near_static given): the 1/R part is the precomputed
    closed-form (K0, K1) pair, the smooth remainder is done by quadrature.
    Far sources: plain quadrature of the full kernel.
    """
    d = r[None, :, None, :] - pts[:, None, :, :]  # (Nq,M,L,2)
    R = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)
    SA, SV = kern.smooth(R)
    if near_static is not None:
        S0, S1 = near_static
        K0A, K1A, K0V = kern.cA * S0, kern.cA * S1, kern.cV * S0
    else:
        inv = 1 / (4 * np.pi * (R if not kern.dz else np.sqrt(R * R + kern.dz**2)))
        SA = SA + kern.cA * inv
        SV = SV + kern.cV * inv
        K0A = K1A = K0V = 0.0
    SAw = SA * w[:, None, :]
    K0A = K0A + SAw.sum(-1)
    K1A = K1A + _cmatmul(SAw, pts)
    K0V = K0V + np.einsum("qml,ql->qm", SV, w)
    return K0A, K1A, K0V


def _morton_order(xy):
    q = ((xy - xy.min(0)) / max(np.ptp(xy, 0).max(), 1e-30) * 65535).astype(np.uint64)

    def spread(v):
        v = (v | (v << np.uint64(8))) & np.uint64(0x00FF00FF)
        v = (v | (v << np.uint64(4))) & np.uint64(0x0F0F0F0F)
        v = (v | (v << np.uint64(2))) & np.uint64(0x33333333)
        v = (v | (v << np.uint64(1))) & np.uint64(0x55555555)
        return v

    return np.argsort(spread(q[:, 0]) | (spread(q[:, 1]) << np.uint64(1)), kind="stable")


def via_charge(share, area):
    """Charge density on the triangles where one ampere of via current enters: uniform, or by their shares of it."""
    return 1 / area.sum() if share is None else share / area


class AssemblyGeometry:
    """Frequency-independent part of `assemble` for one mesh: quadrature
    points, RWG coefficients, test-block ordering (blocks stay on one metal
    layer), near/mid/far source classification per source layer and the
    closed-form 1/R integrals of near pairs. Build it once and pass it to
    every `assemble` call of a sweep.

    zl : height of each mesh layer (mesh.layer_names order); only the
         differences matter. Default: all layers at the same height.
    via_z : {layer / plane name: z} incl. "gnd": 0, for via segment lengths.
    section : stack section of each mesh layer; layers of different
         sections (separated by a solid plane) do not interact.
    """

    def __init__(self, mesh, block=32, near_factor=3.0, far_factor=10.0, zl=None, via_z=None,
                 section=None, blocks=True, walls=None):
        V, A = mesh.verts, mesh.area
        self.walls = walls  # wall_impedance(mesh, stack) for thick metal
        self.tri_layer = mesh.tri_layer
        self.nt, self.nb = nt, nb = len(A), mesh.n_basis
        self.V = V
        self.qpts = qpts = quad_points(V, TRI7_BARY)  # (Nt,7,2)
        self.qw = qw = TRI7_W[None, :] * A[:, None]
        mpts = quad_points(V, TRI3_BARY)  # (Nt,3,2) mid-range inner rule
        mw = TRI3_W[None, :] * A[:, None]
        fpts = mesh.centroid[:, None, :]  # (Nt,1,2) far-field inner rule
        fw = A[:, None]
        size = np.max(np.linalg.norm(V - np.roll(V, 1, axis=1), axis=-1), axis=1)
        cen = mesh.centroid
        tl = mesh.tri_layer
        nl = len(mesh.layer_names)
        zl = np.zeros(nl) if zl is None else np.asarray(zl, float)
        self.levels = np.arange(nl)

        self.b = b = mesh.tri_basis
        lab = np.where(b >= 0, mesh.edge_len[np.maximum(b, 0)], 0.0)
        self.cA = cA = mesh.tri_sign * lab / (2 * A[:, None])  # RWG amplitude  l/(2A)
        self.cV = mesh.tri_sign * lab / A[:, None]  # divergence      l/A

        # half-basis -> basis map (3Nt x Nb)
        valid = (b >= 0).ravel()
        P = sp.csr_matrix((np.ones(valid.sum()), (np.nonzero(valid)[0], b.ravel()[valid])),
                          shape=(3 * nt, nb))
        self.PT = P.T.tocsr()

        self.zl, self.size, self.section = zl, size, section
        self.mpts, self.mw, self.fpts, self.fw = mpts, mw, fpts, fw
        self.blocks = []
        for lt in range(nl if blocks else 0):  # blocks=False: skip the O(N^2) dense setup (hmatrix.py)
            on_t = np.nonzero(tl == lt)[0]
            if not on_t.size:
                continue
            order = on_t[_morton_order(cen[on_t])]
            for p0 in range(0, order.size, block):
                pb = order[p0:p0 + block]
                r = qpts[pb].reshape(-1, 2)  # (npb*K, 2)
                groups = []
                for ls in range(nl):
                    src = np.nonzero(tl == ls)[0]
                    if not src.size or (section is not None and section[ls] != section[lt]):
                        continue
                    dz = abs(zl[lt] - zl[ls])
                    dist = np.linalg.norm(cen[pb][:, None, :] - cen[None, src, :], axis=-1)
                    dist = np.sqrt(dist**2 + dz**2)
                    rel = np.min(dist / np.maximum(size[pb][:, None], size[None, src]), axis=0)
                    near, mid, far = src[rel < near_factor], src[(rel >= near_factor) & (rel < far_factor)], \
                        src[rel >= far_factor]
                    if near.size:
                        I0, I1 = potential_integrals(V[near], r, dz)
                        static = (I0 / (4 * np.pi), (r[None] * I0[..., None] + I1) / (4 * np.pi))
                        groups.append((ls, near, qpts[near], qw[near], static))
                    for sel, pts, w in ((mid, mpts, mw), (far, fpts, fw)):
                        if sel.size:
                            groups.append((ls, sel, pts[sel], w[sel], None))
                # per test triangle p (batched): Xw[p,i,k,:] = w_k (r_k - a_i)
                wo = qw[pb]
                Xw = (qpts[pb][:, None, :, :] - V[pb][:, :, None, :]) * wo[:, None, :, None]
                self.blocks.append((lt, pb, r, groups, wo, Xw))

        # conductor-loss Gram matrix Int_T (r-a_i).(r-a_j) dS, times cA cA
        X = qpts[:, None, :, :] - V[:, :, None, :]  # (Nt,3,K,2)
        G = np.einsum("tk,tikd,tjkd->tij", qw, X, X)
        ii = np.broadcast_to(b[:, :, None], G.shape)
        jj = np.broadcast_to(b[:, None, :], G.shape)
        ok = (ii >= 0) & (jj >= 0)
        self.gram = (ii[ok], jj[ok], (cA[:, :, None] * cA[:, None, :] * G)[ok])

        ok = b >= 0  # charge of the RWG bases on the triangles
        self.Cdiv = sp.csr_matrix((self.cV[ok], (np.nonzero(ok)[0], b[ok])), shape=(nt, nb))
        # via segments: each drains its upper triangles (+1/A divergence) and
        # feeds its lower ones (-1/A); Dvia[pad row, k]
        segs = getattr(mesh, "via_segments", [])
        self.nv = nv = len(segs)
        if nv:
            self.vias = [mesh.vias[g["via"]] for g in segs]
            tris = [g[e] for g in segs for e in ("top_tris", "bottom_tris") if g[e] is not None]
            self.pad_tris = pad = np.unique(np.concatenate(tris)) if tris else np.zeros(0, int)
            self.pad_pos = -np.ones(nt, int)
            self.pad_pos[pad] = np.arange(pad.size)
            self.Dvia = np.zeros((pad.size, nv))
            # end charges per level: (level index, sign) -- for the Im gV(0) fix
            self.via_ends = []
            for k, g in enumerate(segs):
                ends = []
                t = g["top_tris"]
                if t is not None:  # None: the segment starts on a plane
                    self.Dvia[self.pad_pos[t], k] += via_charge(g.get("top_share"), A[t])
                    ends.append((tl[t[0]], 1.0))
                t = g["bottom_tris"]
                if t is not None:
                    self.Dvia[self.pad_pos[t], k] -= via_charge(g.get("bottom_share"), A[t])
                    ends.append((tl[t[0]], -1.0))
                self.via_ends.append(ends)
            if via_z is None:
                via_z = {n: 0.0 for n in mesh.layer_names}
                via_z["gnd"] = None
            self.via_spans = None
            if all(via_z.get(n) is not None for g in segs for n in (g["top"], g["bottom"])):
                self.via_spans = [(via_z[g["bottom"]], via_z[g["top"]]) for g in segs]


def assemble(mesh, greens, zs=0.0, block=32, near_factor=3.0, far_factor=10.0, geom=None, zs_via=None, wave=None,
             charges=None):
    """Galerkin MPIE impedance matrix Z (N x N) for RWG basis functions on
    all metal layers (N = Nb RWG edges, followed by one unknown per vertical
    via segment).

    Z_mn = jw mu0 <f_m, gA * f_n> + 1/(jw eps0) <div f_m, gV * div f_n>
           + Zs <f_m, f_n>

    with the kernels of the (test layer, source layer) pair, greens.pair().
    A via segment is a vertical current between two layers (or a layer and
    the ground plane); on each layer it is a half-RWG that drains / feeds
    the triangles inside the hole with a uniform charge. Its charges couple
    to everything through gV like RWG charges; its vertical current only
    couples to other vertical currents (`via_impedance`: quasi-static
    partial inductances of segment + image under an open top, parallel-plate
    modes between two planes) -- horizontal and vertical currents
    have no mutual inductance in the quasi-static Lorenz gauge (PEEC), and
    the radial current on the pads is neglected in the vector-potential
    term. Valid for k1 h << 1. The via wall adds Zs * length / (pi drill).

    zs: a number, or one value per RWG basis (thick metal); zs_via: the
    via-wall value (default zs, which must then be a number). Side walls of
    thick metal (geom.walls) add their vertical-current terms.
    charges: (Nt, Nt) array that receives <1_T, gV * 1_T'> (compiled fill).

    Source triangles closer than near_factor * (triangle size) to a block of
    test triangles get singularity extraction and a 7-point inner rule, those
    closer than far_factor * size a 3-point rule on the full kernel, and the
    rest a single centroid point (3D distances between layers). `geom` (an
    AssemblyGeometry for this mesh) skips the frequency-independent setup.
    `wave` (a viawave.ViaWave): full-wave vertical via currents.
    """
    geom = geom or AssemblyGeometry(mesh, block, near_factor, far_factor)
    omega = greens.omega
    nt, nb, V, b = geom.nt, geom.nb, geom.V, geom.b
    cA, cV = geom.cA, geom.cV
    K = TRI7_W.size
    jwmu = 1j * omega * MU0
    inv_jwe = 1 / (1j * omega * EPS0)
    nv = geom.nv
    Z = np.zeros((nb + nv, nb + nv), complex)
    Zb = Z[:nb, :nb]  # RWG block (view)
    if nv:
        IVpad = np.zeros((geom.pad_tris.size, nt), complex)
        IVsrc = np.zeros_like(IVpad)  # the same integrals with the pad as the source

    from .box import BoxedGreens, add_box_terms

    boxed = isinstance(greens, BoxedGreens)
    if boxed and not _fast.ENABLED:
        raise RuntimeError("a shielding box needs numba (pip install mom25d[fast])")
    if _fast.ENABLED:
        alltri = np.arange(nt)
    for lt, pb, r, groups, wo, Xw in geom.blocks:
        npb = pb.size
        if _fast.ENABLED:
            vals, IV = _fast.chunk_vals(greens, lt, pb, r, groups, wo, V, cA, cV, alltri, omega, jwmu, inv_jwe)
            if boxed:
                add_box_terms(vals, IV, geom, greens, lt, pb, near_factor, far_factor)
            if charges is not None:
                charges[pb] = IV
            _fast.scatter(Zb, vals, b[pb], b)
            if nv:
                pos = geom.pad_pos[pb]
                sel = pos >= 0
                IVpad[pos[sel]] = IV[sel]
                IVsrc[:, pb] = IV[:, geom.pad_tris].T
            continue
        K0A = np.zeros((nt, npb * K), complex)
        K1A = np.zeros((nt, npb * K, 2), complex)
        K0V = np.zeros((nt, npb * K), complex)
        for ls, sel, pts, w, static in groups:
            K0A[sel], K1A[sel], K0V[sel] = _source_potentials(greens.pair(lt, ls), r, pts, w, static)

        K0A = K0A.reshape(nt, npb, K).transpose(1, 0, 2)  # (npb,Nt,K)
        K1A = K1A.reshape(nt, npb, K, 2).transpose(1, 0, 2, 3)
        # IA[p,q,i,j] = sum_k w_k (r_k - a_i) . (K1A - b_j K0A)
        T1 = _cmatmul(K1A.reshape(npb, nt, 2 * K), Xw.reshape(npb, 3, 2 * K).transpose(0, 2, 1))
        T2 = _cmatmul(K0A, Xw.transpose(0, 2, 1, 3).reshape(npb, K, 6)).reshape(npb, nt, 3, 2)
        IA = T1[..., None] - np.einsum("pqid,qjd->pqij", T2, V, optimize=True)
        IV = np.einsum("qpk,pk->pq", K0V.reshape(nt, npb, K), wo)
        if nv:
            pos = geom.pad_pos[pb]
            sel = pos >= 0
            IVpad[pos[sel]] = IV[sel]
            IVsrc[:, pb] = IV[:, geom.pad_tris].T

        vals = (jwmu * cA[pb][:, None, :, None] * cA[None, :, None, :] * IA
                + inv_jwe * cV[pb][:, None, :, None] * cV[None, :, None, :] * IV[:, :, None, None])
        # (npb,Nt,3,3) -> rows (npb*3) x cols (Nt*3)
        H = vals.transpose(0, 2, 1, 3).reshape(npb * 3, nt * 3)
        HB = (geom.PT @ H.T).T  # (npb*3, Nb)
        rows = b[pb].ravel()
        ok = rows >= 0
        np.add.at(Zb, rows[ok], HB[ok])

    if np.any(zs):
        np.add.at(Z, geom.gram[:2], gram_loss(zs, geom.gram))
    W = geom.walls
    if W is not None:
        np.add.at(Z, (W["rows"], W["cols"]), jwmu / MU0 * W["L"])
        if np.any(zs):
            Z[W["idx"], W["idx"]] += wall_values(zs, W["idx"]) * W["hl"]
    if nv:
        zv = zs if zs_via is None else zs_via
        # Averaged like the RWG block below: with the pad as test only, a loop through a via kept a small false charge,
        # amplified by 1 / omega (|dS| 1.4e-3 at 1 GHz, 1.5e-2 at 0.1 GHz; decision 44)
        IVpad = 0.5 * (IVpad + IVsrc)
        if wave is None:
            Z[nb:, :nb], Z[nb:, nb:] = _via_blocks(geom, greens, IVpad, zv)
        else:
            Z[nb:, :nb], Zvv, U, S = wave.rows(greens, IVpad, zv)
            Z[nb:, nb:] = Zvv
        Z[:nb, nb:] = Z[nb:, :nb].T
        if wave is not None and S.size:  # eliminate the linear functions
            SU = np.linalg.solve(S, U.T)
            for c in range(0, nb + nv, 1024):
                Z[:, c:c + 1024] -= U @ SU[:, c:c + 1024]
    # the exact Galerkin matrix is symmetric (reciprocity); averaging removes
    # the small asymmetry left by outer quadrature of near-singular terms
    return 0.5 * (Z + Z.T)


def _radiation_constant(greens, i, j):
    """Im gV(0) of the same stack without dielectric loss: the space- and surface-wave constant between levels i, j.

    With loss it must not be read off gV near rho = 0: there c / (4 pi R) with a complex c dominates (1e6 ohm in the via
    block, so every via that ends on copper was an open circuit for any tan d > 0; found 2026-12-23), and the imaginary
    part of the smooth kernel holds the dielectric's own loss, which belongs in Z."""
    import copy

    if hasattr(greens, "sec"):  # SectionedGreens
        if greens.sec[i] != greens.sec[j]:
            return 0.0
        sub = greens._sub[greens.sec[i]]
        return _radiation_constant(sub, sub.index(greens.levels[i]), sub.index(greens.levels[j]))
    g = copy.copy(greens)
    if hasattr(g, "residual"):  # GroundedSlabGreens
        e = g.epsc = g.epsc.real
        g.k1 = g.k0 * np.sqrt(e)
        g.ka, g.cv = np.sqrt(0.5 * (g.k0**2 + g.k1**2)), 2.0 / (e + 1.0)
        g.kv = np.sqrt((e * g.k0**2 + g.k1**2) / (e + 1.0))
        return float((g.residual(0.0)[1][0] - 1j * g.cv * g.kv / (4 * np.pi)).imag)
    if getattr(greens, "_rad0", None) is None:
        g.epsc = g.epsc.real.astype(complex)
        g.kk = g.k0 * np.sqrt(g.epsc)
        g._leading()
        res = g._residual(np.zeros(1))[1, :, :, 0]
        dz = g.dz
        lead = np.where(dz > 0, np.exp(-1j * g.kx[1] * dz) / np.where(dz > 0, dz, 1), -1j * g.kx[1]) / (4 * np.pi)
        greens._rad0 = (res + g.c[1] * lead).imag
    return float(greens._rad0[i, j])


def _via_blocks(geom, greens, IVpad, zs=0.0):
    """Via rows of Z: (nv x Nb) coupling to the RWG unknowns and the (nv x nv)
    via block, from IVpad = <1_T, gV * 1_T'> for the pad triangles T against
    all triangles T'."""
    omega = greens.omega
    jwmu = 1j * omega * MU0
    inv_jwe = 1 / (1j * omega * EPS0)
    nv = geom.nv
    D = geom.Dvia
    Y = (geom.Cdiv.T @ IVpad.T).T  # (Npad, Nb): <1_pad, gV * div f_n>
    Zvb = inv_jwe * (D.T @ Y)
    Zvv = inv_jwe * (D.T @ IVpad[:, geom.pad_tris] @ D)
    # A segment's end charges with its vertical current form a short
    # vertical dipole that hardly radiates. The constant Im gV(0) (space
    # + surface wave) acting on its non-neutral layer charges would be a
    # spurious ~0.1 ohm radiation resistance per via (neutral RWG charges
    # cancel it exactly, so only via-via pairs carry it): remove it.
    # In a box there is no such constant: walls and mode sum make it exact (lossless box: Z purely reactive).
    from .box import BoxedGreens

    box = greens if isinstance(greens, BoxedGreens) else None
    im0 = {}
    for k, ek in enumerate(geom.via_ends if box is None else []):
        for m, em in enumerate(geom.via_ends):
            acc = 0.0
            for la, sa in ek:
                for lb, sb in em:
                    if (la, lb) not in im0:
                        im0[la, lb] = _radiation_constant(greens, la, lb)
                    acc += sa * sb * im0[la, lb]
            Zvv[k, m] -= inv_jwe * 1j * acc
    if geom.via_spans is None:
        if box is not None:
            raise ValueError("vias in a shielding box need a Stackup with level heights")
        Zvv += jwmu / MU0 * via_inductance(geom.vias, greens.h)
        lengths = np.full(nv, greens.h)
    else:
        vs = getattr(greens, "via_sections", None)
        sections = vs() if vs is not None else [(0.0, greens.h, None)]
        Zvv += via_impedance(geom.vias, geom.via_spans, omega, sections, box)
        lengths = np.array([z1 - z0 for z0, z1 in geom.via_spans])
    if zs:
        Zvv += np.diag([zs * l / (np.pi * v.drill) for l, v in zip(lengths, geom.vias)])
    return Zvb, Zvv


class _FlippedSection:
    """Line-voltage kernels to the plane above a closed section (Stackup.flipped_section); zero for other levels."""

    def __init__(self, freq, stack, rho_max):
        from .layered import LayeredGreens

        self.g = LayeredGreens(freq, stack, rho_max)

    def named(self, a, b):
        return self.g.pair(a, b) if b in self.g.levels else None


# ------------------------------------------------------------------------- ports
class PortModel:
    """Delta-gap excitation plus current / voltage sampling for one port."""

    GAUSS = 3  # points per cell across the line for its voltage

    def __init__(self, mesh, port, h):
        self.port = port
        margin = port.margin if port.margin is not None else max(1.5 * port.width, 4 * h)
        s = mesh.cut_positions(port)
        s = s[(s >= margin - 1e-12) & (s <= port.s_gap - margin + 1e-12)]
        if s.size < 4:
            window, cut = port.s_gap - 2 * margin, mesh.cut_positions(port)
            pitch = float(np.diff(cut).max()) if len(cut) > 1 else port.width
            fix = [f"max_cell {window / 4 * 1e3:.2g} mm"] if window > port.width / 2 else []
            fix.append(f"length {(port.length + 4 * pitch - window) * 1e3:.3g} mm (now {port.length * 1e3:.3g})")
            raise ValueError(f"port {port.name}: feed line too short or mesh too coarse ({s.size} sample cuts in the fitting window "
                             f"[{margin * 1e3:.3g}, {(port.s_gap - margin) * 1e3:.3g}] mm, 4 needed): use {' or '.join(fix)}")
        self.s = s
        self.cuts = [mesh.cut_edges(port, si) for si in s]
        idx, sgn = mesh.cut_edges(port, port.s_gap)
        if idx.size == 0:
            raise ValueError(f"port {port.name}: no mesh edges on the gap cut")
        self.excitation = np.zeros(mesh.n_unknowns)
        self.excitation[idx] = sgn * mesh.edge_len[idx]
        self.len = mesh.edge_len
        # line voltage (scalar potential w.r.t. ground): its mean over the cells
        # across the strip (Gauss points in each), which is what the solution
        # keeps constant over the copper -- in the middle of a cell the potential
        # is higher, by up to 6 % of Z0 on a line two cells wide (decision 69).
        # Half a cell on either side of every cut; averaging both sides cancels
        # the ripple from the alternating cell diagonals
        allcuts = mesh.cut_positions(port)
        k = np.searchsorted(allcuts, s)
        lo = s - allcuts[np.maximum(k - 1, 0)]
        hi = allcuts[np.minimum(k + 1, allcuts.size - 1)] - s
        d = 0.5 * np.minimum(np.where(lo > 0, lo, np.inf), np.where(hi > 0, hi, np.inf))
        on = self.cuts[0][0]
        on = on[mesh.edge_layer[on] == mesh.layer_names.index(port.layer)]
        t = np.sort(port.local(mesh.nodes[mesh.edge_nodes[on]])[1], axis=1)  # (cells across, 2)
        x, w = np.polynomial.legendre.leggauss(self.GAUSS)
        across = (t.mean(1)[:, None] + 0.5 * np.diff(t, axis=1) * x).ravel()
        w = (np.diff(t, axis=1) * w).ravel()
        # the point after one cut is the point before the next one: each once
        along, first, self.at = np.unique(np.round(np.stack([s - d, s + d], 1) / (1e-7 * port.width)), return_index=True, return_inverse=True)
        along = np.stack([s - d, s + d], 1).ravel()[first]
        self.at = self.at.reshape(-1, 2)  # (Ns,2) into along
        self.vpts = port.point(along[:, None], across).reshape(-1, 2)  # along x across
        self.vw = w / w.sum()

    def currents(self, x):
        """Total current toward the circuit at each sample cut; x (Nb, Nexc)."""
        return np.array([(sg * self.len[i]) @ x[i] for i, sg in self.cuts])

    def voltages(self, phi):
        """phi (points, Nexc) potentials at vpts -> (Ns, Nexc) cut averages."""
        return np.einsum("k,ske->se", self.vw, phi.reshape(-1, self.vw.size, phi.shape[-1]))[self.at].mean(1)


# relative weight of the voltage residual in the gamma fit (the voltage data
# is what keeps gamma well conditioned when the fitting window is short)
VOLTAGE_WEIGHT = 1.0


def _resample(s, t, y):
    """Samples y (Nt, k) at t, polynomial of the lowest degree that follows a standing wave there, at s."""
    n = min(len(t) - 1, 5)
    c, w = 0.5 * (t[0] + t[-1]), 0.5 * (t[-1] - t[0])
    return np.vander((s - c) / w, n + 1) @ np.linalg.lstsq(np.vander((t - c) / w, n + 1), y, rcond=None)[0]


def _wave_groups(s_list, I_list, V_list):
    """Data sets with the same sample points together: [(s, I (Ns, n), V (Ns, n), their numbers), ...] and the norms of I, V."""
    num = {}
    for k, s in enumerate(s_list):
        num.setdefault(np.asarray(s).tobytes(), []).append(k)
    groups = [(s_list[k[0]], np.stack([I_list[j] for j in k], 1), np.stack([V_list[j] for j in k], 1), k) for k in num.values()]
    return groups, *(sum(np.sum(np.abs(g[q]) ** 2) for g in groups) for q in (1, 2))


def _wave_residual(g, data, v_weight=VOLTAGE_WEIGHT, z0=None, joint=0.0):
    """[(A, B), ...], Z0 and squared relative residual of the samples (_wave_groups) for a given gamma (and Z0: None fits it).
    A, B from the currents, or with joint > 0 from the voltages / Z0 too, with that weight."""
    groups, Inrm, Vnrm = data
    coefs, res, W = [None] * sum(len(q[3]) for q in groups), 0.0, []
    for s, I, V, num in groups:
        M = np.stack([np.exp(g * s), np.exp(-g * s)], 1)
        if joint:
            c = np.linalg.lstsq(np.r_[M, joint * M * [1, -1]], np.r_[I, joint * V / z0], rcond=None)[0]
        else:
            c = np.linalg.lstsq(M, I, rcond=None)[0]
        res += np.sum(np.abs(M @ c - I) ** 2) / Inrm
        W.append((M @ (c * [[1], [-1]]), V))
        for j, k in enumerate(num):
            coefs[k] = c[:, j]
    if z0 is None:
        z0 = sum(np.vdot(U, V) for U, V in W) / sum(np.vdot(U, U) for U, _ in W)
    res += v_weight * sum(np.sum(np.abs(V - z0 * U) ** 2) for U, V in W) / Vnrm
    return coefs, z0, res


def fit_waves(s_list, I_list, V_list, gamma0, lossless=False, v_weight=VOLTAGE_WEIGHT,
              bounds=(0.7, 1.3)):
    """Fit transmission-line waves to sampled currents and voltages.

        I(s) = A e^{gamma s} + B e^{-gamma s}            (toward the circuit)
        V(s) = Z0 (A e^{gamma s} - B e^{-gamma s})

    All data sets share gamma and Z0; A, B are per data set. Fitting V and I
    together pins gamma and Z0 down even when the window is electrically
    short (dI/ds ~ gamma V / Z0, dV/ds ~ gamma Z0 I).

    lossless=True constrains gamma = j*beta (the microstrip mode is bound, so
    any fitted attenuation would be spurious and bias the de-embedding);
    beta is searched in bounds x Im(gamma0).

    Returns gamma, Z0, [(A, B), ...], relative residual.
    """
    scale = abs(gamma0.imag)
    data = _wave_groups(s_list, I_list, V_list)

    def solve(g):
        return _wave_residual(g, data, v_weight)

    if lossless:
        lo, hi = bounds
        opt = minimize_scalar(lambda b: solve(1j * scale * b)[2], bounds=(lo, hi),
                              method="bounded", options=dict(xatol=1e-12))
        if min(opt.x - lo, hi - opt.x) < 1e-3:
            warnings.warn(f"beta fit hit its search bound ({opt.x:.4f} x the Kirschning-Jansen "
                          "estimate): gamma, Z0 and S at this frequency are unreliable",
                          RuntimeWarning, stacklevel=2)
        g = 1j * scale * opt.x
    else:
        obj = lambda p: solve(scale * (p[0] + 1j * p[1]))[2]  # noqa: E731
        p0 = np.array([gamma0.real, gamma0.imag]) / scale
        opt = minimize(obj, p0, method="Nelder-Mead",
                       options=dict(xatol=1e-10, fatol=1e-16, maxiter=4000))
        g = scale * (opt.x[0] + 1j * opt.x[1])
    coefs, z0, res = solve(g)
    return g, z0, coefs, np.sqrt(res)


@dataclass
class SweepResult:
    freqs: np.ndarray
    S: np.ndarray  # (F,P,P), referenced to each port's line impedance z0
    z0: np.ndarray  # (F,P) reference (line) impedances used for S
    gamma: np.ndarray  # (F,P) fitted propagation constants (internal ports: 0, but for slot ports with deembed=)
    z0_line: np.ndarray  # (F,P) line impedances extracted by the MoM (internal ports: z_ref, likewise)
    fit_residual: np.ndarray  # (F,P)
    port_names: list
    currents: list = None  # per frequency: (Nb, P) RWG coefficients
    waves: np.ndarray = None  # (F,P,P) incident current-wave amplitudes A
    samples: tuple = None  # raw port data: ([(I, V) (F,Ns,P) per feed port], internal-port currents (F,Ni,P))
    solved: np.ndarray = None  # adaptive sweep: (F,) True where the frequency was solved, not interpolated
    error: float = None  # adaptive sweep: |S| error of the last prediction (checked by solving that frequency)
    pairs: list = ()  # coupled feed pairs (p, q): in S, z0, gamma, z0_line and waves, p is the pair's differential mode
    #                   (V = Vp - Vq, I = (Ip - Iq) / 2) and q its common mode (V = (Vp + Vq) / 2, I = Ip + Iq)

    def matched_currents(self, fi, port):
        """RWG coefficients at frequency index fi for a unit incident current
        wave on `port` with all other ports terminated in their line
        impedance (a superposition of the delta-gap solutions). For a coupled
        pair (`pairs`) `port` is one of its modes."""
        if self.currents is None:
            raise ValueError("run sweep(..., keep_currents=True)")
        if self.currents[fi] is None:
            raise ValueError("frequency interpolated by the adaptive sweep (see `solved`): no currents")
        e = np.zeros(self.waves.shape[1])
        e[port] = 1.0
        return self.currents[fi] @ np.linalg.solve(self.waves[fi], e)

    @property
    def eeff(self):
        k0 = 2 * np.pi * self.freqs / C0
        return (self.gamma.imag / k0[:, None]) ** 2

    def _single_ended(self):
        """T: mode voltages = T @ port voltages, port currents = T' @ mode currents (identity without pairs)."""
        T = np.eye(self.S.shape[1])
        for p, q in self.pairs:
            T[np.ix_([p, q], [p, q])] = [[1, -1], [0.5, 0.5]]
        return T

    def renormalize(self, zref=50.0):
        """S-parameters of the single ports referenced to a common real impedance zref (coupled pairs too)."""
        out = np.empty_like(self.S)
        I = np.eye(self.S.shape[1])
        Ti = np.linalg.inv(self._single_ended())
        for f, S in enumerate(self.S):
            sq = np.diag(np.sqrt(self.z0[f]))
            Zm = Ti @ sq @ (I + S) @ np.linalg.inv(I - S) @ sq @ Ti.T
            out[f] = (Zm - zref * I) @ np.linalg.inv(Zm + zref * I)
        return out

    def mixed_mode(self, zref=50.0):
        """Mixed-mode S: differential modes referenced to 2 zref, common modes to zref / 2, other ports to zref. Rows and
        columns as the ports, see `pairs`; `mode_names` names them."""
        M = np.eye(self.S.shape[1])
        for p, q in self.pairs:
            M[np.ix_([p, q], [p, q])] = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
        return M @ self.renormalize(zref) @ M.T

    @property
    def mode_names(self):
        out = list(self.port_names)
        for p, q in self.pairs:
            ab = f"{self.port_names[p]},{self.port_names[q]}"
            out[p], out[q] = f"diff({ab})", f"comm({ab})"
        return out

    def connect(self, model, pairs, z0=None, name=None):
        """Connect S-parameter blocks between ports of this result.

        model : lumped.Touchstone or a .sNp path (e.g. an amplifier whose
                pads are two ports of the layout)
        pairs : [(layout port name or index, block port number 1..n), ...]
        z0    : common reference impedance (default the block's)
        Returns a network.Network on the remaining ports (layout ports first,
        then unconnected block ports named '<name>.<k>')."""
        from .lumped import Touchstone
        from .network import Network, connect

        if isinstance(model, str):
            model = Touchstone(model)
        z0 = z0 or getattr(model, "z0", 50.0)
        name = name or getattr(model, "path", "block").rsplit("/", 1)[-1].rsplit(".", 1)[0]
        SA = self.renormalize(z0)
        SB = np.array([model.s(f) for f in self.freqs])
        na = SA.shape[-1]
        pa = [(self.port_names.index(a) if isinstance(a, str) else int(a), int(b) - 1) for a, b in pairs]
        S, idx = connect(SA, SB, pa)
        names = [self.port_names[i] if i < na else f"{name}.{i - na + 1}" for i in idx]
        net = Network(self.freqs, S, names, z0)
        net._source = (self, model, pa, idx, z0)  # for Network.currents
        return net

    def wave_currents(self, fi, a50, z0=50.0):
        """RWG coefficients at frequency index fi for incident power waves
        a50 (one per port, reference z0) at the layout ports."""
        if self.currents is None:
            raise ValueError("run sweep(..., keep_currents=True)")
        if self.currents[fi] is None:
            raise ValueError("frequency interpolated by the adaptive sweep (see `solved`): no currents")
        a50 = np.asarray(a50, complex)
        b50 = self.renormalize(z0)[fi] @ a50
        T = self._single_ended()
        V = T @ (np.sqrt(z0) * (a50 + b50))  # port (or mode) voltage and current into the layout
        I = np.linalg.solve(T.T, (a50 - b50) / np.sqrt(z0))
        A = 0.5 * (I + V / self.z0[fi])  # incident current waves of the line reference
        return self.currents[fi] @ np.linalg.solve(self.waves[fi], A)

    def db(self, i, j, S=None):
        S = self.S if S is None else S
        return 20 * np.log10(np.abs(S[:, i, j]))

    def write_touchstone(self, path, zref=50.0):
        """Write S renormalized to zref (None: raw, referenced to line z0)."""
        if zref is None and self.pairs:
            raise ValueError("coupled pairs: give a reference impedance (S itself holds their modes)")
        S = self.S if zref is None else self.renormalize(zref)
        z = zref if zref is not None else float(np.mean(self.z0))
        n = S.shape[1]
        with open(path, "w") as fh:
            fh.write(f"! mom25d 2.5D MoM. ports: {', '.join(self.port_names)}\n")
            if zref is None:
                fh.write("! referenced to the port line impedances (see z0)\n")
            fh.write(f"# HZ S RI R {z:g}\n")
            for f, Sf in zip(self.freqs, S):
                # Touchstone 2-port order is S11 S21 S12 S22 (column-major)
                vals = Sf.T.ravel() if n == 2 else Sf.ravel()
                fh.write(f"{f:.9e} " + " ".join(f"{v.real:.9e} {v.imag:.9e}" for v in vals) + "\n")


class Solver:
    def __init__(self, mesh, substrate, z0=None, verbose=True, method="auto", v_weight=None,
                 z0_recip_min=None, tand_floor=None, vias="auto", pairs=()):
        """mesh      : Mesh built from a Layout with ports
        substrate : Substrate (one dielectric, copper on "top") or Stackup
                    (any number of layers; every mesh layer must be one of its
                    metal levels)
        z0        : None -> S is referenced to the MoM-extracted line impedance
                    of each port (recommended); or a sequence of fixed
                    per-port reference impedances.
        method    : "dense" (Z + LU), "hmatrix" (compressed Z + GMRES,
                    hmatrix.py), "pfft" (far couplings by FFT, pfft.py)
                    or "auto": dense up to FFT_N unknowns, pfft above.
                    With many near couplings (FFT_NEAR) dense up to
                    HMATRIX_N while Z fits in memory; hmatrix without numba
                    or when too many couplings are near (AUTO_NEAR).
        v_weight  : weight of the line voltage in the wave fit (fit_waves;
                    default VOLTAGE_WEIGHT = 1). 0 fits the feed currents
                    only: use it when some port's line voltage is not valid
                    (with Port(z0_from="reciprocity")) and the feeds are long
                    enough (>~ lambda_g / 2) for I alone to fix gamma.
        z0_recip_min : reciprocity sets Z0 ratios only between ports coupled
                    by at least this much (min(|SI_ij|, |SI_ji|)); default None:
                    every coupling, weighted by its square. Couplings that are
                    not reciprocal in the solution (e.g. to a port whose fit
                    window sees the near field of a discontinuity) then
                    override good line-voltage estimates: a 79-ohm port came
                    out at 90-116 ohm from couplings |SI| <= 0.2 that were
                    non-reciprocal by up to 0.28. Set it between the weak and
                    the strong couplings (0.3 there).
        vias      : "auto" (default): full-wave vertical via currents, coupled to the traces and varying linearly along each
                    segment (viawave.py), and every barrel as 4 filaments (Mesh.split_barrels, done here on `mesh` unless it is
                    split already), except vias that pass a plane without connecting to it and via ports.
                    "full": full-wave, barrels as the mesh has them.
                    "quasi-static": the default before decision 53: one uniform current per via, not coupled to the traces.
                    Coupling between lines through stitched ground came out 15-30 dB too high with it.
        tand_floor : opt-in (default None): loss tangent given to every
                    dielectric when ALL of them are lossless and the layout
                    has lumped gaps or internal ports. Internal-port results
                    depend on whether tan d is exactly 0 (decision 35): a
                    gap-port line was wrong at 0 and right at 1e-5, but the
                    via-port test turned non-passive at 1e-5 -- validate on a
                    uniform line before relying on either.
        pairs     : [("1", "2"), ...]: ports that are the two lines of a symmetric coupled pair (parallel feeds, same width,
                    layer and reference plane, or by index). Their waves are fitted as a differential and a common mode, each
                    with its own gamma and Z0; a single-ended fit of coupled feeds mixes the two. See SweepResult.pairs."""
        from .layered import Stackup

        if vias not in ("auto", "quasi-static", "full"):
            raise ValueError("vias must be 'auto', 'quasi-static' or 'full'")
        if self.CUT_BARRELS and getattr(mesh, "n_ap", 0):
            st = substrate if isinstance(substrate, Stackup) else substrate.to_stackup()
            mesh.cut_barrels(sorted(list(st.metals) + list(st.planes), key=st.level_z))
        if vias == "auto":
            mesh, vias = self._auto_vias(mesh, substrate if isinstance(substrate, Stackup) else substrate.to_stackup())
        elif vias == "quasi-static" and getattr(mesh, "auto_split", False):
            mesh = mesh.unsplit_barrels()  # split by another Solver, not by the user
        self.vias_full = vias == "full" and bool(getattr(mesh, "n_vias", 0))
        self._wave = None
        self.mesh = mesh
        self.sub = substrate
        self.stack = substrate if isinstance(substrate, Stackup) else substrate.to_stackup()
        self._lossless_input = self.stack.lossless
        lay = mesh.layout
        if (tand_floor and (getattr(lay, "lumped", None) or getattr(lay, "internal_ports", None))
                and not any(d.tand for d in self.stack.layers)):
            # internal-port S depends on tan d being exactly 0 (decision 35); opt-in floor, see the docstring
            import dataclasses
            import warnings

            self.stack = dataclasses.replace(self.stack, layers=[dataclasses.replace(d, tand=tand_floor)
                                                                 for d in self.stack.layers])
            warnings.warn(f"all dielectrics lossless with lumped gaps / internal ports: tan d set to {tand_floor:g} "
                          "(tand_floor)", stacklevel=2)
        st = self.stack
        missing = [n for n in mesh.layer_names if n not in st.metals]
        if missing:
            raise ValueError(f"mesh layers {missing} are not metal levels of the stackup "
                             f"{list(st.metals)} (declare inner planes with Layout.add_plane)")
        planes = list(getattr(mesh, "planes", []))
        missing = [n for n in planes if n not in st.planes]
        if missing:
            raise ValueError(f"layout planes {missing} are not planes of the stackup {list(st.planes)}")
        # one dielectric with copper on top: the original single-slab kernels
        self.box = getattr(mesh, "box", None)
        if self.box is not None:
            if getattr(mesh, "n_ap", 0) or any(v.has_antipad for v in getattr(mesh, "whole_vias", mesh.vias)) or getattr(mesh, "n_walls", 0):
                raise NotImplementedError("shielding box with plane openings, antipads or thick metal")
            if st.bottom == "air":
                raise NotImplementedError("shielding box without a ground plane")
            if method in ("hmatrix", "pfft"):
                raise NotImplementedError("shielding box: dense solver only")
            method = "dense"
            a, b = self.box[2] - self.box[0], self.box[3] - self.box[1]
            v = mesh.verts
            self._box_reach = 1.05 + np.linalg.norm(v - np.roll(v, 1, axis=1), axis=-1).max() / min(a, b)
            if self._box_reach > 1.3:
                raise ValueError("shielding box: mesh cells must be smaller than 1/4 of the box (max_cell)")
        self.single = len(st.layers) == 1 and st.top == "air" and st.bottom == "gnd" and mesh.layer_names == ["top"] \
            and not any(v.port_hole for v in getattr(mesh, "whole_vias", mesh.vias))  # antipad.py needs the layered kernels
        self.zl = np.array([st.level_z(n) for n in mesh.layer_names])
        self._sheet_loss = None
        self.thick = {}  # thick metal: mesh layer index -> copper thickness [m]
        for li, lj in enumerate(getattr(mesh, "twin_layer", [])):
            if lj < 0:
                continue
            a, b = mesh.layer_names[li], mesh.layer_names[lj]
            if st.section(a) != st.section(b):
                raise ValueError(f"thick metal {a!r}: twin level {b!r} is in another stack section")
            za, zb = sorted((st.level_z(a), st.level_z(b)))
            between = [n for n in list(st.metals) + list(st.planes) if za < st.level_z(n) < zb]
            if between:
                raise ValueError(f"thick metal {a!r} / {b!r}: levels {between} lie between them")
            self.thick[li] = self.thick[lj] = zb - za
        self._walls = wall_impedance(mesh, st) if self.thick else None
        order = sorted(mesh.layer_names + planes, key=st.level_z)
        if getattr(mesh, "level_order", None) != order:
            mesh.assign_levels(order)
        mesh.warn_overlapping_vias(order)
        self.ports = mesh.layout.ports
        # internal ports (Layout.add_gap_port / add_via_port): S-parameter ports
        # with a fixed reference impedance, excited and terminated across a delta gap
        self.iports = list(getattr(mesh.layout, "internal_ports", []))
        if not self.ports and not self.iports:
            raise ValueError("layout has no ports")
        if st.bottom == "air" and (self.ports or any(g["bottom"] == "gnd" for g in mesh.via_segments)):
            raise ValueError("no ground plane in this stack (bottom='air'): feed-line ports and vias to 'gnd' need one; "
                             "mesh the ground as a metal level and use internal ports")
        # plane the line returns in: below, or above for a line under a close plane (e.g. on the bottom of a board)
        self.above = [getattr(mesh, "box", None) is None and st.return_above(p.layer) for p in self.ports]
        self.pm = [PortModel(mesh, p, st.return_line(p.layer)[0] if up else st.level_h(p.layer))
                   for p, up in zip(self.ports, self.above)]
        # lumped components: internal delta-gap ports, loaded after the solve;
        # via ports add their own columns after the lumped gaps (gap ports are lumped gaps)
        self.lumped = list(getattr(mesh.layout, "lumped", []))
        self.components = list(getattr(mesh.layout, "components", []))
        self.Lm = mesh.lumped_vectors() if self.lumped else None
        self.iport_index = []  # column of each internal port in Lm
        if self.iports:
            names = [q.name for q in self.lumped]
            V = mesh.internal_port_vectors()
            extra = [k for k, ip in enumerate(self.iports) if ip["kind"] != "gap"]
            if extra:
                self.Lm = V[:, extra] if self.Lm is None else np.hstack([self.Lm, V[:, extra]])
            col = {k: len(names) + i for i, k in enumerate(extra)}
            self.iport_index = [names.index(ip["name"]) if ip["kind"] == "gap" else col[k]
                                for k, ip in enumerate(self.iports)]
        # components across plane openings (Layout.add_slot_lumped): columns after everything else
        self.slot_lumped = list(getattr(mesh.layout, "slot_lumped", []))
        self.slot_index = []
        if self.slot_lumped:
            V = np.stack([mesh.slot_vector(q) for q in self.slot_lumped], 1)
            n0 = 0 if self.Lm is None else self.Lm.shape[1]
            self.Lm = V if self.Lm is None else np.hstack([self.Lm, V])
            self.slot_index = list(range(n0, n0 + len(self.slot_lumped)))
        self.values = {}  # per-sweep overrides of lumped values
        if method not in ("auto", "dense", "hmatrix", "pfft"):
            raise ValueError("method must be 'auto', 'dense', 'hmatrix' or 'pfft'")
        if method == "auto":
            method = "dense" if mesh.n_basis == 0 else self._auto_method(mesh)
        if method in ("hmatrix", "pfft") and mesh.n_basis == 0:
            raise ValueError(f"method={method!r} needs meshed copper; this model has only vias and plane openings "
                             "(their block is dense anyway): use method='dense'")
        self.method = method
        self._hop = None
        self._adaptive = False  # in an adaptive sweep
        self._steady, self._misfit, self._line_refs = False, {}, None  # frequency -> misfit of the line wave per port; line data for _steady_lines
        self._box_plan = None  # BoxInterp of the adaptive sweep going on
        self._slot_cal, self._fmax = None, 0.0  # de-embedding of slot ports (slotcal.py), highest frequency of the sweep
        self._gap_c = None  # capacitance of the box ports' gaps, on first use
        self.z0_fixed = None if z0 is None else np.asarray(z0, float)
        # vias between planes and openings may lie beside all copper
        v = np.vstack([np.reshape(mesh.nodes, (-1, 2))] + [g["mesh"].nodes for g in getattr(mesh, "ap_groups", [])]
                      + [np.reshape(q.xy, (1, 2)) for q in mesh.vias])
        self.rho_max = 1.02 * np.hypot(*(v.max(0) - v.min(0)))
        if self.box is not None:  # images: up to the box diagonal plus a cell
            self.rho_max = 1.1 * np.hypot(self.box[2] - self.box[0], self.box[3] - self.box[1])
        self.verbose = verbose
        if v_weight is None and getattr(mesh, "n_ap", 0) and self._opening_at_a_feed():
            # the line voltage ignores the field in the opening and is not proportional to the true voltage
            # along a feed over an opening (fit residual 1e-2 -> 1e-3 without it); fit the currents only (feeds >~ lambda_g / 2)
            v_weight = 0.0
        self.v_weight = VOLTAGE_WEIGHT if v_weight is None else float(v_weight)
        self.z0_recip_min = z0_recip_min
        self._geom = None  # AssemblyGeometry, built on the first solve
        # ports with the same line width and layer share gamma and Z0
        self.groups = {}
        for p, port in enumerate(self.ports):
            hp = st.return_line(port.layer)[0] if self.above[p] else st.level_h(port.layer)
            # same line: width, layer and coplanar grounds
            key = (round(port.width / hp, 9), port.layer,
                   port.ground.key(hp) if port.ground is not None else None, port.z0_from)
            self.groups.setdefault(key, []).append(p)
        self._pair_ports(pairs)

    def _opening_at_a_feed(self):
        """Is an opening of a plane next to the section of a feed line within a line height of the cuts used for the wave fit?"""
        from shapely.geometry import MultiPoint

        st = self.stack
        for p, port in enumerate(self.ports):
            s = st.section(port.layer)
            hp = st.return_line(port.layer)[0] if self.above[p] else st.level_h(port.layer)
            margin = port.margin if port.margin is not None else max(1.5 * port.width, 4 * hp)  # as in PortModel
            s0, s1 = sorted((margin, port.s_gap - margin))
            feed = MultiPoint([tuple(port.point(a, t)) for a in (s0, s1) for t in (-port.width / 2, port.width / 2)]).convex_hull
            for lo, hi, region, *_ in getattr(self.mesh.layout, "apertures", []):
                faces = {st.planes[q] for q in (lo, hi) if q in st.planes}
                if faces & {st.bounds[s], st.bounds[s + 1]} and region.distance(feed) < hp:
                    return True
        return False

    AUTO_FILAMENTS = 4  # filaments per barrel with vias="auto"
    OPENING_FILAMENTS = 8  # the same for a barrel that passes a plane through an antipad
    CUT_BARRELS = True  # barrels in a plane's opening are islands of copper in it (Mesh.cut_barrels, decision 103)

    @classmethod
    def _auto_vias(cls, mesh, st):
        """(mesh, vias) for vias="auto". Via ports, and vias that pass a plane
        without a given antipad, stay one filament; through given antipads, and where the wall is resolved (Via.resolved), a barrel gets 8 (decisions 67, 107, 116)."""
        if not getattr(mesh, "n_vias", 0):
            return mesh, "quasi-static"
        if getattr(mesh, "barrel_split", 1) == 1:
            z = {**{n: st.level_z(n) for n in list(st.metals) + list(st.planes)}, "gnd": -1.0}
            iports = [q for q in getattr(mesh.layout, "internal_ports", []) if q["kind"] == "via"]
            ports, holes = ({q["via"] for q in iports if bool(q.get("hole")) == h} for h in (False, True))
            ns = []
            for k, v in enumerate(mesh.vias):
                lo, hi = sorted((z.get(v.top, 0.0), z.get(v.bottom, 0.0)))
                passed = [p for p in mesh.planes if p in st.planes and p not in v.connect and lo < z[p] < hi]
                if k in ports or any(v.antipad_at(p) is None for p in passed):
                    ns.append(1)
                else:
                    ns.append(cls.OPENING_FILAMENTS if passed or k in holes or v.resolved else cls.AUTO_FILAMENTS)
            if any(q > 1 for q in ns):
                mesh.split_barrels(ns)
                mesh.auto_split = True
        return mesh, "full"

    @classmethod
    def _auto_method(cls, mesh):
        from . import _fast
        from .freqinterp import _available_memory

        n = mesh.n_unknowns
        if cls.FFT_N < n <= cls.HMATRIX_N and _fast.ENABLED and not getattr(mesh, "n_ap", 0):
            from .pfft import near_share

            if near_share(mesh) <= cls.FFT_NEAR * n / cls.FFT_N:
                return "pfft"
        if n <= cls.HMATRIX_N and 3 * 16 * n * n <= 0.6 * _available_memory():
            return "dense"
        if not _fast.ENABLED:
            return "hmatrix"
        from .pfft import near_share

        return "pfft" if near_share(mesh) <= cls.AUTO_NEAR else "hmatrix"

    FEED_GAP = 8.0  # parallel feeds closer than this many line heights: warning

    def _pair_ports(self, pairs):
        """self.pairs from port names or indices; the ports of a pair form a differential (first port) and a common group."""
        names = [p.name for p in self.ports]
        self.pairs = [tuple(names.index(q) if isinstance(q, str) else int(q) for q in pq) for pq in pairs]
        if len(set(sum(self.pairs, ()))) != 2 * len(self.pairs):
            raise ValueError("pairs: a port may belong to one pair only")
        key = {p: k for k, members in self.groups.items() for p in members}
        for p, q in self.pairs:
            a, b = self.ports[p], self.ports[q]
            off = np.subtract(b.ref, a.ref)
            tol = 1e-3 * a.width
            if key[p] != key[q] or not np.allclose(a.u, b.u, atol=1e-6) or abs(off @ a.u) > tol or abs(a.s_gap - b.s_gap) > tol:
                raise ValueError(f"ports {a.name}, {b.name}: a pair needs parallel feeds of the same width, layer, length and "
                                 "reference plane")
            for r in (p, q):
                self.groups[key[r]].remove(r)
            pitch = round(float(np.linalg.norm(off)) / a.width, 6)
            self.groups.setdefault((key[p], pitch, "diff"), []).append(p)
            self.groups.setdefault((key[p], pitch, "comm"), []).append(q)
        self.groups = {k: v for k, v in self.groups.items() if v}
        paired = {frozenset(pq) for pq in self.pairs}
        close = []
        for p, a in enumerate(self.ports):
            for q, b in enumerate(self.ports[:p]):
                if a.layer != b.layer or a.ground is not None or b.ground is not None or frozenset((p, q)) in paired or a.u @ b.u < 0.99:
                    continue
                s, t = a.local(np.asarray(b.ref))  # does b run beside a?
                gap, both = abs(t) - 0.5 * (a.width + b.width), min(a.length, s + b.length) - max(0.0, s)
                h = self.stack.return_line(a.layer)[0] if self.above[p] else self.stack.level_h(a.layer)
                if gap < self.FEED_GAP * h and both > a.width:
                    close.append(f"{b.name} / {a.name} ({gap * 1e3:.3g} mm apart, {gap / h:.1f} x the height of the line)")
        if close:
            warnings.warn(f"feeds side by side: {', '.join(close[:4])}{' ...' if len(close) > 4 else ''}. Their coupling is taken for part of the "
                          "layout: crosstalk 3-10 dB too high, S not exactly passive. Give symmetric feeds as Solver(pairs=[(port, port)]) "
                          "and read single-ended S from renormalize(50); otherwise spread the feeds apart.")

    def _modes(self, IV):
        """Port samples [(I, V), ...] with those of each pair replaced by its differential and common mode."""
        out = list(IV)
        for p, q in self.pairs:
            (I1, V1), (I2, V2) = IV[p], IV[q]
            s, t = self.pm[p].s, self.pm[q].s
            if s.shape != t.shape or not np.allclose(s, t, rtol=0, atol=1e-9):  # mesh lines of the two feeds differ
                I2, V2 = (_resample(s, t, y) for y in (I2, V2))
            out[p], out[q] = (0.5 * (I1 - I2), V1 - V2), (I1 + I2, 0.5 * (V1 + V2))
        return out

    @property
    def lossless(self):
        return self._lossless_input        # as given (a tand_floor does not change the feed-fit constraint)

    def surface_impedance(self, freq):
        return self.stack.surface_impedance(freq)

    def _zs(self, freq):
        """(zs for the RWG bases, zs for via walls). Copper of one sheet: loss of both faces and of the edges (sheetloss.py, a
        SheetImpedance). Thick metal: each sheet
        of a thick layer is one face of the copper, a slab of half its
        thickness (DC: the two sheets in parallel give 1/(sigma t))."""
        z, zv = self.stack.surface_impedance(freq), self.stack.surface_impedance(freq, rough=False)
        if not z:
            return z, zv
        if self.SHEET_LOSS and not np.isin(self.mesh.tri_layer, list(self.thick)).all():  # some copper is one sheet
            if self._sheet_loss is None:
                from .sheetloss import SheetLoss

                self._sheet_loss = SheetLoss(self)
            return self._sheet_loss.impedance(freq, self.via_geometry(), self._basis_zs(freq, z)), zv
        return self._basis_zs(freq, z), zv

    def _basis_zs(self, freq, z):
        """One-face impedance: a number, with thick metal one value per RWG basis."""
        if not self.thick:
            return z
        m = self.mesh
        per = np.full(len(m.layer_names), z, complex)
        for li, t in self.thick.items():
            per[li] = self.stack.surface_impedance(freq, 0.5 * t)
        return per[m.edge_layer]

    def greens(self, freq):
        g = self._open_greens(freq)
        if self.box is None:
            return g
        from .box import BoxedGreens

        return BoxedGreens(g, self.box, self._box_reach)

    def _open_greens(self, freq, ground_loss=True):
        st = self.stack.at(freq)
        zg = st.surface_impedance(freq) if st.ground_loss and ground_loss and st.bottom == "gnd" else 0.0
        if self.single:
            d = st.layers[0]
            return GroundedSlabGreens(freq, d.eps_r, d.t, d.tand, self.rho_max, zs_ground=zg)
        from .layered import make_greens

        return make_greens(freq, st, self.rho_max, zs_ground=zg, levels=self.mesh.layer_names)

    def geometry(self):
        if self._geom is None:
            st = self.stack
            names = self.mesh.layer_names + list(getattr(self.mesh, "planes", []))
            via_z = {n: st.level_z(n) for n in names}
            via_z["gnd"] = 0.0
            section = [st.section(n) for n in self.mesh.layer_names]
            self._geom = AssemblyGeometry(self.mesh, zl=self.zl, via_z=via_z, section=section,
                                          walls=self._walls)
        return self._geom

    def via_geometry(self):
        """Geometry with the via data; not the pair integrals of the whole mesh when a compressed operator is in use."""
        return self.geometry() if self._hop is None else self._hop.geom

    def impedance(self, freq, greens=None):
        """The MoM impedance matrix at freq (with antipad frill rows/columns
        after the via segments when vias pass planes through antipads)."""
        g = greens or self.greens(freq)
        zs, zv = self._zs(freq)
        Z = assemble(self.mesh, g, zs, geom=self.geometry(), zs_via=zv, wave=self.via_wave())
        nf = getattr(self.mesh, "n_frills", 0)
        if nf:
            from .antipad import FrillModel

            if getattr(self, "_frills", None) is None:
                self._frills = FrillModel(self)
            C, F = self._frills.blocks(g, g.omega)
            if self._wave is not None:
                C, F = self._wave.frill_columns(self._frills, g, C, F)
            nj = Z.shape[0]
            Zx = np.zeros((nj + nf, nj + nf), complex)
            Zx[:nj, :nj] = Z
            del Z
            # Z = -<f, E(J)>, so the frill field enters the current rows as -C V;
            # the frill rows (H continuity) are negated to keep Z symmetric
            Zx[:nj, nj:] = -C
            Zx[nj:, :nj] = -C.T
            Zx[nj:, nj:] = -0.5 * (F + F.T)
            Z = Zx
        if getattr(self.mesh, "n_ap", 0):
            B, Y = self.apertures().blocks(freq)
            if self.apertures().via_loss is not None:
                v, D = self.apertures().via_loss
                Z[np.ix_(v, v)] += D
            nj, na = Z.shape[0], Y.shape[0]
            Zx = np.zeros((nj + na, nj + na), complex)
            Zx[:nj, :nj] = Z
            del Z
            B = B.toarray()
            if len(B) > nj:
                B, Y = self._wave.opening_columns(B[:nj], B[nj:], Y)
            Zx[:nj, nj:] = B
            Zx[nj:, :nj] = B.T
            Zx[nj:, nj:] = 0.5 * (Y + Y.T)
            return Zx
        return Z

    def via_wave(self):
        """viawave.ViaWave of the full-wave vias, or None."""
        if self.vias_full and self._wave is None:
            from .viawave import ViaWave

            self._wave = ViaWave(self)
        return self._wave

    def apertures(self):
        """ApertureModel of the layout's plane apertures (aperture.py)."""
        if getattr(self, "_apm", None) is None:
            from .aperture import ApertureModel

            self._apm = ApertureModel(self)
        return self._apm

    def _operator(self):
        """The compressed operator of the H-matrix / FFT solver."""
        if self._hop is None:
            if self.method == "pfft":
                from .pfft import PFFTOperator as HOperator
            else:
                from .hmatrix import HOperator
            self._hop = HOperator(self, verbose=self.verbose)
        return self._hop

    def solve_currents(self, freq, excitations=None, greens=None, Z=None, interp=None):
        """RWG (+ via segment) coefficients for the given excitations
        (default: one column per port, 1 V delta gap). Z: a precomputed
        impedance matrix (overwritten); interp: a FreqInterp supplying it."""
        t0 = time.time()
        g = greens or self.greens(freq)
        t1 = time.time()
        how = "fill"
        if excitations is None:
            excitations = self.port_excitations()
        if self.method in ("hmatrix", "pfft") and Z is None:
            self._operator().assemble(g, *self._zs(freq))
            t2 = time.time()
            rhs = excitations if self.Lm is None else np.hstack([excitations, self.Lm])
            # each GMRES solve is one column: solve repeated columns once (an internal
            # port's excitation is its own lumped-gap column)
            _, first, inv = np.unique(rhs.T, axis=0, return_index=True, return_inverse=True)
            X = self._hop.solve(rhs[:, first])[:, np.ravel(inv)]
            ne = excitations.shape[1]
            x = X if self.Lm is None else self._load_lumped(X[:, :ne], X[:, ne:], freq)
            if self.verbose:
                print(f"  f = {freq / 1e9:8.4f} GHz  N = {self.mesh.n_unknowns}  green {t1 - t0:.1f}s  "
                      f"{self._hop.summary()}  total {time.time() - t0:.1f}s")
            return x
        if Z is None and interp is not None:
            Z, how = interp.impedance(freq), "interp"
        elif Z is None:
            Z = self.impedance(freq, g)
        t2 = time.time()
        if self.Lm is not None:  # also solve for the lumped gaps, then load them
            ne = excitations.shape[1]
            X = _dense_solve(Z, np.hstack([excitations, self.Lm]))
            x = self._load_lumped(X[:, :ne], X[:, ne:], freq)
        else:
            x = _dense_solve(Z, excitations)
        if self.verbose:
            nv = f" ({self.mesh.n_vias} via segments)" if self.mesh.n_vias else ""
            print(f"  f = {freq / 1e9:8.4f} GHz  N = {self.mesh.n_unknowns}{nv}  "
                  f"green {t1 - t0:.1f}s  {how} {t2 - t1:.1f}s  solve {time.time() - t2:.1f}s")
        return x

    def port_excitations(self):
        """One column per port: 1 V delta gap at each feed, then a 1 V source
        (in series with z_ref) at each internal port."""
        cols = [pm.excitation for pm in self.pm]
        cols += [self.Lm[:, c] for c in self.iport_index]
        return np.stack(cols, 1)

    OPEN = 1e12  # ohm: an unloaded lumped gap
    RECIP_WARN = 0.03  # ... or above this |Sij - Sji| at 50 ohm
    FIT_WARN = 0.025  # sweep() warns above this misfit of a feed's line wave, relative to the waves on it
    LINE_WINDOW = (0.12, 0.25)  # rad: fit windows electrically shorter than this get their line data from a higher frequency
    SHEET_LOSS = True  # copper of one sheet: loss of both faces and of the edges (sheetloss.py); False: all current on one face
    FFT_N = 3000  # "auto": FFT solver above this many unknowns if few couplings are near ...
    FFT_NEAR = 0.06  # ... at most this share of the triangle pairs at FFT_N, growing with the unknowns (12 % at 6000)
    HMATRIX_N = 7000  # ... FFT or H-matrix solver above this many in any case
    AUTO_NEAR = 0.15  # "auto": H-matrix instead of FFT when more than this share of the triangle pairs is near for the FFT
    SLOT_SIGN = -1.0  # load of a slot port's z_ref in the H-continuity rows (decision 91)

    def lumped_impedance(self, freq):
        """D: (n_lumped x n_lumped) impedance of the components across the
        lumped gaps at freq (open gaps: OPEN)."""
        from .lumped import as_value, parse

        nl = 0 if self.Lm is None else self.Lm.shape[1]
        D = np.zeros((nl, nl), complex)
        names = [q.name for q in self.lumped]
        used = set()
        for ip, c in zip(self.iports, self.iport_index):  # internal ports: terminated in z_ref
            # slot ports (decision 91): z_ref in parallel, a load -c c^T m / z_ref in the H-continuity rows
            D[c, c] = self.SLOT_SIGN / ip["z_ref"] if ip["kind"] == "slot" else ip["z_ref"]
            used.add(c)
        for model, gaps in self.components:
            ix = [names.index(n) for n in gaps]
            D[np.ix_(ix, ix)] = model.z(freq)
            used.update(ix)
        for k, q in enumerate(self.lumped):
            v = self.values.get(q.name, q.value)
            if k in used and (v is None or k in self.iport_index):
                continue
            if isinstance(v, str):
                v = parse(v)
            D[k, k] = self.OPEN if v is None else as_value(v).z(freq)
        for q, c in zip(getattr(self, "slot_lumped", []), getattr(self, "slot_index", [])):
            v = self.values.get(q["name"], q["value"])
            if isinstance(v, str):
                v = parse(v)
            D[c, c] = 0.0 if v is None else self.SLOT_SIGN / as_value(v).z(freq)  # open: no load
        return D

    def _load_lumped(self, Xe, Xi, freq):
        """Solution with the components across the lumped gaps: (Z + L D L^T)^-1
        e = Xe - Xi D (I + L^T Xi D)^-1 L^T Xe (Woodbury), Xi = Z^-1 L."""
        D = self.lumped_impedance(freq)
        M = self.Lm.T @ Xi
        y = self.Lm.T @ Xe
        return Xe - Xi @ (D @ np.linalg.solve(np.eye(len(D)) + M @ D, y))

    def lumped_currents(self, x):
        """Current a -> b through each lumped gap, (n_lumped, Nexc)."""
        return self.Lm.T @ x

    def charges(self, x, omega):
        """Surface charge density per triangle, (Nt, Nexc)."""
        m = self.mesh
        b = m.tri_basis
        lab = np.where(b >= 0, m.edge_len[np.maximum(b, 0)], 0.0)
        cV = m.tri_sign * lab / m.area[:, None]
        div = np.einsum("ti,tie->te", cV, np.where((b >= 0)[..., None], x[np.maximum(b, 0)], 0))
        # a via segment drains its upper triangles and feeds its lower ones
        for k, g in enumerate(m.via_segments):
            t = g["top_tris"]
            if t is not None:
                div[t] += np.multiply.outer(via_charge(g.get("top_share"), m.area[t]), x[m.n_basis + k])
            t = g["bottom_tris"]
            if t is not None:
                div[t] -= np.multiply.outer(via_charge(g.get("bottom_share"), m.area[t]), x[m.n_basis + k])
        return -div / (1j * omega)

    def via_currents(self, x):
        """Current flowing down each via segment (mesh.via_segments), (Nseg, Nexc)."""
        return x[self.mesh.n_basis:self.mesh.n_basis + self.mesh.n_vias]

    def frill_voltages(self, x):
        """Voltage between via barrel and plane at each antipad (mesh.frills)."""
        return x[self.mesh.n_basis + self.mesh.n_vias:]

    LV_NEAR, LV_FAR = 5.0, 15.0  # line_voltage: closed form / 3-point / centroid limits, in triangle sizes

    def line_voltage(self, greens, q, pts, layer="top"):
        """Voltage to the plane below (ground or an inner plane) at in-plane
        points of a metal layer from the triangle charges q (Nt, Nexc) of
        all layers. In a box q may be None: the matrix (points, Nt) that gives the voltages of any q."""
        m = self.mesh
        li = m.layer_names.index(layer)
        out = 0.0
        for ls in range(len(m.layer_names)):
            on = np.nonzero(m.tri_layer == ls)[0]
            if not on.size:
                continue
            if isinstance(greens, _FlippedSection):
                pr = greens.named(layer, m.layer_names[ls])
            else:
                pr = greens.pair(li, ls)
            if pr is None or getattr(pr, "zero", False):
                continue
            V = m.verts[on]
            # like the matrix fill: closed-form 1/R near a triangle, 3-point rule farther away, centroid far away
            size = np.sqrt(np.sum((V - np.roll(V, 1, axis=1)) ** 2, axis=-1)).max(1)
            if _fast.ENABLED and self.box is None:  # one pass, no (triangles x points) matrix
                out = out + _fast.line_volts(np.ascontiguousarray(pts, float), V, m.centroid[on], m.area[on], size, np.ascontiguousarray(q[on], complex),
                                             np.ascontiguousarray(pr._splw.x, float), np.ascontiguousarray(pr._splw.c, complex), complex(pr.cW), float(pr.dz),
                                             self.LV_NEAR, self.LV_FAR, TRI7_BARY, TRI7_W, TRI3_BARY, TRI3_W) / EPS0
                continue
            if _fast.ENABLED:
                o, tab = np.array(self.box[:2]), greens.table(li, ls)
                K = _fast.box_line_matrix(np.ascontiguousarray(pts - o, float), V - o, m.centroid[on] - o, m.area[on], size,
                                          np.ascontiguousarray(pr._splw.x, float), np.ascontiguousarray(pr._splw.c, complex), complex(pr.cW),
                                          float(pr.dz), self.LV_NEAR, self.LV_FAR, TRI7_BARY, TRI7_W, TRI3_BARY, TRI3_W, tab.c, tab.h,
                                          greens.a, greens.b) / EPS0
                if q is None:
                    if np.isscalar(out):
                        out = np.zeros((len(pts), len(m.tris)), complex)
                    out[:, on] = K
                else:
                    out = out + K @ q[on]
                continue
            dist = np.linalg.norm(pts[None] - m.centroid[on][:, None], axis=-1)  # (Nt,M)
            rel = np.sqrt(dist**2 + pr.dz**2) / size[:, None]
            K0W = np.empty(rel.shape, complex)
            near = rel < self.LV_NEAR
            for sel, bary, wts in ((near, TRI7_BARY, TRI7_W), (~near & (rel < self.LV_FAR), TRI3_BARY, TRI3_W),
                                   (rel >= self.LV_FAR, np.full((1, 3), 1 / 3), np.ones(1))):
                t, k = np.nonzero(sel)
                if not t.size:
                    continue
                d = pts[k][:, None] - np.einsum("lc,tcd->tld", bary, V)[t]  # (pairs, L, 2)
                R = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)
                W = pr.smooth_w(R)
                if pr.cW and sel is not near:
                    W = W + pr.cW / (4 * np.pi * np.sqrt(R * R + pr.dz**2))
                K0W[t, k] = (W @ wts) * m.area[on][t]
            if pr.cW:
                rows = np.nonzero(near.any(1))[0]
                cols = np.nonzero(near.any(0))[0]
                if rows.size:
                    I0, _ = potential_integrals(V[rows], pts[cols], pr.dz)
                    K0W[np.ix_(rows, cols)] += np.where(near[np.ix_(rows, cols)], pr.cW * I0 / (4 * np.pi), 0)
            if self.box is not None:
                qp, qw = quad_points(V, TRI7_BARY), TRI7_W[None, :] * m.area[on][:, None]
                K0W = K0W + np.einsum("qlm,ql->qm", greens.line_voltage_kernel(li, ls, pts, qp), qw)
            out = out + (K0W.T @ (np.eye(len(m.tris)) if q is None else q)[on]) / EPS0
        return out

    def current_density(self, x):
        """Surface current density vector at triangle centroids, (Nt, 2, Nexc)."""
        m = self.mesh
        b = m.tri_basis
        lab = np.where(b >= 0, m.edge_len[np.maximum(b, 0)], 0.0)
        cA = m.tri_sign * lab / (2 * m.area[:, None])
        rv = m.centroid[:, None, :] - m.verts  # (Nt,3,2)
        xb = np.where((b >= 0)[..., None], x[np.maximum(b, 0)], 0)  # (Nt,3,Nexc)
        return np.einsum("ti,tid,tie->tde", cA, rv, xb)

    def memory_estimate(self, interp=None):
        """Peak memory [bytes] of a dense sweep: Z, its LU and a fill
        workspace (3 N x N complex128; 4 above N ~32.8 k, see _dense_solve), plus the FreqInterp anchors kept at
        once (order + 1 of them, complex128 or complex64). None for the
        H-matrix method (its memory depends on the compression)."""
        if self.method in ("hmatrix", "pfft"):
            return None
        n = int(self.mesh.n_unknowns)
        # above 2 N^2 >= 2^31 the solve goes through numpy's ILP64 LAPACK, which copies Z once more (_dense_solve):
        # 4 N x N. Counting 3 there let two station runs (N 44 k / 52 k) exceed their job memory caps, 2026-11-26
        need = (4 if 2 * n * n >= 2 ** 31 - 1 else 3) * 16 * n * n
        if interp is not None:
            item = np.dtype(interp.dtype or np.complex128).itemsize
            need += (interp.order + 1) * item * n * n
        return need

    def _wait_memory(self, need, wait):
        """Before the first fill: compare the estimate with MemAvailable. wait
        <= 0: warn only; wait > 0: poll every 30 s for up to `wait` seconds,
        then raise MemoryError (other jobs on a shared machine can grow after
        the solver chose its method)."""
        from .freqinterp import _available_memory

        if need is None:
            return
        avail = _available_memory()
        if need <= avail:
            return
        msg = f"estimated {need / 1e9:.1f} GB > available {avail / 1e9:.1f} GB (N = {self.mesh.n_unknowns})"
        if not wait or wait <= 0:
            if self.verbose:
                print(f"  memory: {msg}; continuing (sweep(wait_memory=s) waits instead)", flush=True)
            return
        if self.verbose:
            print(f"  memory: {msg}; waiting up to {wait / 60:.0f} min", flush=True)
        t0 = time.time()
        while time.time() - t0 < wait:
            time.sleep(min(30.0, max(1.0, wait / 20)))
            avail = _available_memory()
            if need <= avail:
                if self.verbose:
                    print(f"  memory: {avail / 1e9:.1f} GB available after {(time.time() - t0) / 60:.1f} min",
                          flush=True)
                return
        raise MemoryError(f"{msg} after waiting {wait / 60:.0f} min")

    def _plan_box(self, freqs, adaptive=False):
        """BoxInterp for a sweep over freqs, or None: fill every frequency."""
        from .boxinterp import BoxInterp

        if BoxInterp.why_not(self) is not None:
            return None
        bi = BoxInterp(self)
        return bi if bi.plan(freqs, adaptive) else None

    def _checkpoint_key(self, freqs, values):
        m = self.mesh
        return np.array([len(freqs), float(np.sum(freqs)), float(m.n_unknowns), float(np.sum(m.nodes)),
                         float(np.sum(m.nodes ** 2)), float(len(m.tris)),
                         float(sum(zlib.crc32(str(v).encode()) % 1000003 for v in sorted((values or {}).items())))]
                        + [float(p) for pq in self.pairs for p in pq]
                        + [float(k) + float(p["deembed"]) for k, p in enumerate(self.iports) if p["kind"] == "slot" and p.get("deembed")]
                        + ([97.0] if self.stack.sigma and self.SHEET_LOSS else []))  # copper loss of sheets (sheetloss.py)

    def sweep(self, freqs, keep_currents=False, interp="auto", values=None, checkpoint=None, wait_memory=None,
              smooth_ports=False, adaptive=None, start=7, max_points=None):
        """S-parameters at freqs.

        interp : "auto" (default) -> interpolate Z between anchor fills
                 (FreqInterp with its defaults) when the sweep has at least
                 twice as many frequencies as anchors, else fill every point;
                 a FreqInterp -> use it; None -> exact fill at every point.
                 Plane openings: "auto" makes their blocks from a few fills where the kernels allow it (apinterp.py).
                 Shielding box closed at the top: "auto" interpolates between a few fills with the box resonances taken
                 out (boxinterp.py), and fills the frequencies where that would not be good enough.
        values : {lumped name: value} overriding the layout's components.
        checkpoint : path of an .npz written after every frequency; a sweep
                 restarted with the same path, frequencies, mesh and values
                 resumes from it (skips the frequencies already done; with
                 keep_currents every frequency is solved again).
        wait_memory : seconds to wait for enough MemAvailable before the
                 first fill (memory_estimate), then MemoryError; None takes
                 $MOM25D_WAIT_MEMORY (default 0: warn only).
        smooth_ports : fit gamma and Z0 of the feed lines over all frequencies together (portfit.py) instead of one
                 by one: no spikes in S where nearly all power is reflected. Needs 6 or more frequencies.
        adaptive : True or an error in |S| (True: 1e-3): solve only as many of the frequencies as a rational fit of S
                 needs and interpolate the others (adaptive.py), for any solver method; port data smooth over
                 frequency. `solved` and `error` of the result tell which and how well; currents exist at solved
                 frequencies only. start: number of first points (or a list of frequencies), max_points: limit."""
        import os

        freqs = np.atleast_1d(np.asarray(freqs, float))
        self._fmax = float(freqs.max(initial=0.0))
        if any(p.get("deembed") and p["kind"] == "slot" for p in self.iports):
            self._slot_calibration()  # a port that cannot be de-embedded is refused before the first solve
        if adaptive and len(np.unique(freqs)) > 7:
            return self._adaptive_sweep(freqs, 1e-3 if adaptive is True else float(adaptive), start, max_points, keep_currents,
                                        values, checkpoint, wait_memory, interp)
        self.values = dict(values or {})
        if self.ports and self.z0_fixed is None and all(p.z0_from == "reciprocity" for p in self.ports):
            raise ValueError(self.NO_Z0)  # before the first solve, not after it
        exact_box = interp is None  # every frequency filled, no BoxInterp or OpeningInterp
        if self.box is not None and interp not in (None, "auto"):
            raise NotImplementedError("shielding box: no FreqInterp (Z is not smooth across box resonances)")
        if self.method in ("hmatrix", "pfft") or getattr(self.mesh, "n_ap", 0) or self.box is not None:
            interp = None  # FreqInterp stores dense matrices (and has no aperture rows)
        if isinstance(interp, str):
            if interp != "auto":
                raise ValueError("interp must be 'auto', None or a FreqInterp")
            from .freqinterp import FreqInterp

            interp = FreqInterp().setup(self, freqs)
            if len(freqs) < 2 * len(interp.anchors):
                interp = None
        elif interp is not None:
            interp.setup(self, freqs)
        if interp is not None:
            if self.verbose:
                print(f"  FreqInterp: {len(interp.anchors)} anchor fills for {len(freqs)} frequencies "
                      f"(order {interp.order}, k_e = {interp.k_ratio:.3f} k0)")
        if wait_memory is None:
            wait_memory = float(os.environ.get("MOM25D_WAIT_MEMORY", 0) or 0)
        nf, npt, ni = len(freqs), len(self.ports), len(self.iports)
        n = npt + ni  # feed ports, then internal ports
        S = np.zeros((nf, n, n), complex)
        gam = np.zeros((nf, n), complex)
        zl = np.zeros((nf, n), complex)
        zr = np.zeros((nf, n))
        res = np.zeros((nf, n))
        cur = []
        waves = np.zeros((nf, n, n), complex)
        samples = [tuple(np.zeros((nf, len(pm.s), n), complex) for _ in "IV") for pm in self.pm]
        gap_currents = np.zeros((nf, ni, n), complex)
        layers = list(dict.fromkeys(p.layer for p in self.ports))
        done_mask = np.zeros(nf, bool)
        key = self._checkpoint_key(freqs, self.values) if checkpoint else None
        if checkpoint and os.path.exists(checkpoint) and not keep_currents:
            try:
                ck = np.load(checkpoint)
                if ck["key"].shape == key.shape and np.allclose(ck["key"], key, rtol=1e-12, atol=0) \
                        and ck["S"].shape == S.shape and ("gap" in ck or not smooth_ports):  # older files: no port data
                    done_mask = ck["done"].astype(bool)
                    S[:], gam[:], zl[:], zr[:], res[:], waves[:] = (ck[k] for k in ("S", "gam", "zl", "zr", "res", "waves"))
                    if "gap" in ck:
                        gap_currents[:] = ck["gap"]
                        for p, (I, V) in enumerate(samples):
                            I[:], V[:] = ck[f"I{p}"], ck[f"V{p}"]
                    else:
                        samples = None
                    if self.verbose:
                        print(f"  checkpoint: resuming, {int(done_mask.sum())} of {nf} frequencies already done",
                              flush=True)
                elif self.verbose:
                    print("  checkpoint: file does not match this sweep; starting afresh", flush=True)
            except Exception as exc:  # unreadable (e.g. killed while writing): start afresh
                if self.verbose:
                    print(f"  checkpoint: unreadable ({exc}); starting afresh", flush=True)
                done_mask[:] = False
        if not done_mask.all():
            self._wait_memory(self.memory_estimate(interp), wait_memory)
            left = np.unique(freqs[~done_mask])  # interpolated between fills when enough frequencies are to come:
            if self.method == "pfft":  # near couplings
                self._operator().near_interp.plan = () if self._adaptive else left if left.size >= 8 else None
            if getattr(self.mesh, "n_ap", 0):  # plane openings
                q = self.apertures().interp
                q.off = self._exact if self._adaptive else exact_box
                q.plan = () if self._adaptive else left if left.size >= q.MIN else None
        box = self._box_plan or (self._plan_box(freqs[~done_mask]) if self.box is not None and not exact_box else None)
        self._steady = samples is not None  # port data kept: line data of short fit windows can be replaced afterwards
        t_start = time.time()
        n_new = 0
        for fi, f in enumerate(freqs):
            if done_mask[fi]:
                continue
            if self.verbose and n_new:
                done = time.time() - t_start
                eta = done / n_new * (nf - fi)
                if interp is not None and interp.n_fills:
                    # anchor fills come in bursts: count them separately
                    per_fill = interp.fill_time / interp.n_fills
                    per_point = (done - interp.fill_time) / n_new
                    eta = per_point * (nf - fi) + per_fill * (len(interp.anchors) - interp.n_fills)
                print(f"  [{fi}/{nf}] elapsed {done / 60:5.1f} min, ETC {eta / 60:5.1f} min "
                      f"(done at {time.strftime('%H:%M', time.localtime(time.time() + eta))})",
                      flush=True)
            bi = box if box is not None and box.covers(f) else None
            g = self.greens(f) if bi is None else bi.greens(f)
            x = self.solve_currents(f, greens=g, interp=bi or interp)
            if keep_currents:
                cur.append(x)
            q = self.charges(x, g.omega)
            phi = [None] * npt
            flipped = {}
            for lay in layers:
                ps = [p for p in range(npt) if self.ports[p].layer == lay]
                gl = g
                if self.above[ps[0]]:  # voltage to the plane above = to the ground of the section upside down
                    sec = self.stack.section(lay)
                    if sec not in flipped:
                        flipped[sec] = _FlippedSection(f, self.stack.at(f).flipped_section(sec), self.rho_max)
                    gl = flipped[sec]
                if bi is not None:
                    vp = bi.line_voltage(f, q, ps)
                else:
                    vp = self.line_voltage(gl, q, np.concatenate([self.pm[p].vpts for p in ps]), lay)
                for p, v in zip(ps, np.split(vp, np.cumsum([len(self.pm[p].vpts) for p in ps])[:-1])):
                    phi[p] = v
            IV = self._modes([(self.pm[p].currents(x), self.pm[p].voltages(phi[p])) for p in range(npt)])  # at the sample points
            for p in range(npt if samples else 0):
                samples[p][0][fi], samples[p][1][fi] = IV[p]
            if ni:
                gap_currents[fi] = self.Lm[:, self.iport_index].T @ x  # (ni, n) current through each source
            S[fi], zr[fi], gam[fi], zl[fi], res[fi], waves[fi] = self._extract(
                f, IV, gap_currents[fi])
            done_mask[fi] = True
            n_new += 1
            if self.verbose:  # machine-readable progress (simulation manager ETC)
                print(f"PROGRESS {int(done_mask.sum())}/{nf}", flush=True)
            if checkpoint:  # atomic: a kill while writing leaves the previous file
                tmp = checkpoint + ".tmp.npz"
                raw = {f"{q}{p}": iv[k] for p, iv in enumerate(samples) for k, q in enumerate("IV")} if samples is not None else {}
                if samples is not None:
                    raw["gap"] = gap_currents
                np.savez(tmp, key=key, done=done_mask, S=S, gam=gam, zl=zl, zr=zr, res=res, waves=waves, **raw)
                os.replace(tmp, checkpoint)
        out = SweepResult(freqs, S, zr, gam, zl, res, [p.name for p in self.ports] + [ip["name"] for ip in self.iports],
                          cur if keep_currents else None, waves, None if samples is None else (samples, gap_currents), pairs=list(self.pairs))
        if npt and self._steady and self._line_refs != "off":
            out = self._steady_lines(out)
        out = self.smooth_ports(out) if smooth_ports and nf >= 6 and npt else out
        return out if self._adaptive or self._line_refs == "off" else self._check_ports(out)

    def _window(self, p, gamma):
        """Electrical length (rad) of port p's fit window."""
        return abs(gamma.imag) * (self.pm[p].s[-1] - self.pm[p].s[0])

    def _short_window(self, p, gamma):
        """1 where the fit window is too short electrically for a single frequency, 0 where it is long enough, smooth between."""
        lo, hi = self.LINE_WINDOW
        x = np.clip((hi - self._window(p, gamma)) / (hi - lo), 0, 1)
        return x * x * (3 - 2 * x)

    def _steady_lines(self, r):
        """SweepResult r with the line data of electrically short fit windows taken from a higher frequency (decision 82).

        Behind a short or an open all standing waves look alike at low frequency: the samples then give gamma Z0 or gamma / Z0 but
        not both, and S from the currents alone is wrong. Series impedance and shunt admittance per metre of a line vary slowly, so
        they are taken where the window is about 0.5 rad long (a frequency of the sweep, or one more solve, kept for later sweeps)."""
        from dataclasses import replace

        lines = list(self._port_lines())
        need = [[self._short_window(m[0], est(f)) for m, est, _ in lines] for f in r.freqs]
        if not np.any(need):
            return r
        samples, gap = r.samples
        refs = self._line_refs or {}
        for k, (members, est, _) in enumerate(lines):
            if k in refs or not np.any(np.array(need)[:, k]):
                continue
            p = members[0]
            win = np.array([self._window(p, r.gamma[i, p]) for i in range(len(r.freqs))])
            miss = np.array([self._misfit.get(f, np.ones(p + 1))[p] for f in r.freqs])
            ok = np.nonzero((win > 0.35) & (win < 0.8) & (miss < 0.005))[0]
            if ok.size:
                i = ok[np.abs(win[ok] - 0.5).argmin()]
                refs[k] = (r.freqs[i], r.gamma[i, p], r.z0_line[i, p])
        if any(k not in refs and np.any(np.array(need)[:, k]) for k in range(len(lines))):
            state, self._line_refs, verbose, self.verbose = self._line_refs, "off", self.verbose, False
            try:
                for k, (members, est, _) in enumerate(lines):
                    if k in refs or not np.any(np.array(need)[:, k]):
                        continue
                    f0 = 0.5 / self._window(members[0], est(1e9)) * 1e9
                    q = self.sweep([f0], interp=None, values=self.values)
                    for j, (mem, _, _) in enumerate(lines):
                        if j == k or 0.35 < self._window(mem[0], q.gamma[0, mem[0]]) < 0.8:
                            refs.setdefault(j, (f0, q.gamma[0, mem[0]], q.z0_line[0, mem[0]]))
            finally:
                self._line_refs, self.verbose = state, verbose
        self._line_refs = refs
        out = replace(r, **{q: getattr(r, q).copy() for q in ("S", "z0", "gamma", "z0_line", "fit_residual", "waves")})
        for i, f in enumerate(r.freqs):
            if not np.any(need[i]):
                continue
            ln = []
            for k, (members, _, _) in enumerate(lines):
                p, w = members[0], need[i][k]
                g, z = r.gamma[i, p], r.z0_line[i, p]
                if w:
                    g1, z1 = self._carry_line(f, *refs[k], self.ports[p])
                    g, z = w * g1 + (1 - w) * g, w * z1 + (1 - w) * z
                ln.append((g, z))
            out.S[i], out.z0[i], out.gamma[i], out.z0_line[i], out.fit_residual[i], out.waves[i] = self._extract(
                f, [(I[i], V[i]) for I, V in samples], gap[i], ln)
        return out

    def _carry_line(self, f, f0, gamma, z0, port):
        """gamma, Z0 at f of a line known at f0: inductance and capacitance per metre as there, loss of the copper as its surface
        impedance, dielectric loss angle constant. Only |Z0| and the attenuation are taken from f0, not the phase of Z0, which a
        leaking or badly fitted feed gets wrong."""
        w, w0, z, beta = 2 * np.pi * f, 2 * np.pi * f0, abs(z0), abs(gamma.imag)
        if self.lossless:
            return 1j * beta * f / f0, z + 0j
        a, b = self.stack.surface_impedance(f), self.stack.surface_impedance(f0)
        # split the attenuation: dielectric first, the rest to the copper, but no more than twice the loss of a uniform current
        tand = max((getattr(d, "tand", 0.0) or 0.0 for d in getattr(self.stack, "layers", [self.stack])), default=0.0)
        ad = min(max(gamma.real, 0.0), 0.5 * beta * tand)
        R = min(2 * z * max(gamma.real - ad, 0.0), 4 * np.real(b) / port.width) if b else 0.0
        X = R * np.imag(b) / np.real(b) if R else 0.0
        Z = 1j * w * (beta * z - X) / w0 + (R / np.real(b) * a if R else 0.0)
        Y = (2 * ad / z + 1j * beta / z) * w / w0
        g = np.sqrt(Z * Y)
        g = g if g.imag > 0 else -g
        return g, Z / g

    def _check_ports(self, r):
        """Warn where a feed carries more than the one wave that its S-parameters assume (decision 80). Returns r."""
        npt = len(self.ports)
        if not npt or not len(r.freqs):
            return r
        res = np.array([self._misfit.get(f, np.zeros(npt)) for f in r.freqs])
        bad = [p for p in range(npt) if res[:, p].max() > self.FIT_WARN]
        S = np.nan_to_num(r.renormalize(50.0))
        gap = np.abs(S - S.swapaxes(1, 2))[:, :npt].max(0)  # a feed with one wave gives S_ij = S_ji
        if self.components:  # an amplifier's S-parameters are not reciprocal
            gap[:] = 0.0
        i, j = np.unravel_index(gap.argmax(), gap.shape)
        recip = f"|S({r.port_names[i]},{r.port_names[j]}) - S({r.port_names[j]},{r.port_names[i]})| {gap[i, j]:.2f} (linear)" if gap[i, j] > self.RECIP_WARN else ""
        if recip and not bad:
            bad = [res.max(0).argmax()]
        if bad:
            at = [f"{r.port_names[p]} ({res[:, p].max():.2f} at {r.freqs[res[:, p].argmax()] / 1e9:.3g} GHz)" for p in bad]
            warnings.warn(f"feed not described by one line wave: port {', '.join(at[:4])}{' ...' if len(at) > 4 else ''}, misfit of current and "
                          f"voltage along the feed relative to its waves (linear){', ' + recip if recip else ''}; S-parameters off by about as much or more. The feed radiates "
                          "into parallel plates or a surface wave, runs beside other copper or a second feed, or its fit window starts too close "
                          "to a discontinuity. Longer feed or `margin`, fence vias, Solver(pairs=), or fewer GHz.", stacklevel=3)
        return r

    def _adaptive_sweep(self, freqs, tol, start, max_points, keep_currents, values, checkpoint, wait_memory, interp="auto"):
        """sweep(adaptive=tol)."""
        import os
        import pickle
        from dataclasses import fields, replace

        from .adaptive import adaptive, clip_gain
        from .portfit import smooth_lines

        f, inverse = np.unique(freqs, return_inverse=True)
        npt, verbose, t0 = len(self.ports), self.verbose, time.time()
        # single-frequency results by index, line data, solved indices. A restarted sweep takes the same path through
        # the frequencies in the checkpoint without solving them again.
        done, cache, order = {}, {}, []
        key = self._checkpoint_key(f, values) if checkpoint else None
        if checkpoint and os.path.exists(checkpoint):
            with open(checkpoint, "rb") as h:
                k, saved = pickle.load(h)
            if np.shape(k) == key.shape and np.allclose(k, key, rtol=1e-12, atol=0) and (
                    not keep_currents or all(r.currents for r in saved.values())):
                done = saved
            if verbose:
                print(f"  checkpoint: {len(done)} solved frequencies" if done else "  checkpoint: of another sweep, not used",
                      flush=True)

        def merge(idx):
            rs = [done[i] for i in idx]
            out = {q.name: np.concatenate([getattr(r, q.name) for r in rs]) for q in fields(SweepResult)
                   if isinstance(getattr(rs[0], q.name), np.ndarray)}
            samples = [tuple(np.concatenate([r.samples[0][p][q] for r in rs]) for q in (0, 1)) for p in range(npt)]
            return replace(rs[0], samples=(samples, np.concatenate([r.samples[1] for r in rs])), currents=None, **out)

        def solve(new):
            for i in new:
                if i not in done:
                    self.verbose = False
                    try:
                        done[i] = self.sweep([f[i]], keep_currents, None, values, wait_memory=wait_memory)
                    finally:
                        self.verbose = verbose
                    if checkpoint:
                        with open(checkpoint + ".tmp", "wb") as h:
                            pickle.dump((key, done), h)
                        os.replace(checkpoint + ".tmp", checkpoint)
                order.append(i)
                if verbose:
                    print(f"  adaptive sweep: {f[i] / 1e9:.4f} GHz solved ({len(order)} of {len(f)}), "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
            r = merge(order)
            state[0] = r = self.smooth_ports(r, cache) if npt and len(order) >= 6 else r
            return r.S.reshape(len(order), -1)

        def report(idx, err, diff):
            if verbose:
                print(f"  last frequency predicted to {err:.1e}, fits agree to {diff:.1e} (target {tol:.0e})\n"
                      f"PROGRESS {len(idx)}/{min(len(f), len(idx) + (1 if diff < tol else 3))}", flush=True)

        state = [None]
        if np.ndim(start):
            start = [int(np.abs(f - x).argmin()) for x in np.ravel(start)]
        self._adaptive, self._exact = True, interp is None
        self._box_plan = self._plan_box(f, True) if self.box is not None and interp is not None else None
        try:
            Y, solved, err, ok = adaptive(f, solve, start, tol, max_points=max_points, report=report)
        finally:
            self._adaptive, self._box_plan = False, None
        if not ok:
            warnings.warn(f"adaptive sweep stopped at {len(order)} points before reaching {tol:g} in |S| "
                          f"(last prediction off by {err:.1e})", RuntimeWarning, stacklevel=3)
        r, k = state[0], np.argsort(order)
        fs = f[np.array(order)[k]]

        def spread(a):  # slowly varying port data at all frequencies
            return np.stack([np.interp(f, fs, a[k, p]) for p in range(a.shape[1])], 1)
        gam, zl = spread(r.gamma), spread(r.z0_line)
        ratio = spread(r.z0 / np.abs(r.z0_line))
        if npt and len(order) >= 6:
            for g, members in enumerate(self.groups.values()):
                gm, z = smooth_lines(fs, [cache[g, x] for x in fs], self.lossless, at=f)
                gam[:, members], zl[:, members] = gm[:, None], z[:, None]
        waves = np.full(Y.shape[:1] + r.waves.shape[1:], np.nan + 0j)
        waves[order] = r.waves
        cur = [done[i].currents[0] if i in done else None for i in range(len(f))] if keep_currents else None
        gain = max((np.linalg.svd(done[i].S, compute_uv=False).max(initial=0.0) for i in order), default=np.inf)
        out = dict(S=clip_gain(Y.reshape(waves.shape), gain, tol), z0=ratio * np.abs(zl), gamma=gam, z0_line=zl, waves=waves,
                   fit_residual=spread(r.fit_residual), solved=solved)
        return self._check_ports(replace(r, freqs=freqs, currents=cur and [cur[i] for i in inverse], samples=None, error=err,
                                         **{q: v[inverse] for q, v in out.items()}))

    def smooth_ports(self, r, cache=None):
        """SweepResult r (single-frequency port fits) with gamma and Z0 of the feed lines smooth over frequency (portfit.py).
        cache: dict kept between calls that add frequencies."""
        from dataclasses import replace

        from .portfit import line_point, smooth_lines

        cache = {} if cache is None else cache
        samples, gap = r.samples
        lines = []
        for k, members in enumerate(self.groups.values()):
            s_list, p0 = [self.pm[p].s for p in members], members[0]
            for i, f in enumerate(r.freqs):
                if (k, f) not in cache:
                    cache[k, f] = line_point(f, r.gamma[i, p0], r.z0_line[i, p0], s_list, [samples[p][0][i] for p in members],
                                             [samples[p][1][i] for p in members], self.v_weight)
            lines.append(smooth_lines(r.freqs, [cache[k, f] for f in r.freqs], self.lossless))
        new = [self._extract(f, [(I[i], V[i]) for I, V in samples], gap[i], [(g[i], z[i]) for g, z in lines])
               for i, f in enumerate(r.freqs)]
        S, zr, gam, zl, res, waves = (np.array(v) for v in zip(*new))
        return replace(r, S=S, z0=zr, gamma=gam, z0_line=zl, fit_residual=res, waves=waves)

    def _port_lines(self):
        """Per port group: (member ports, function f -> (gamma0, bounds) of the line's analytic estimate)."""
        out = []
        for members in self.groups.values():
            port = self.ports[members[0]]
            hp, er = self.stack.return_line(port.layer) if self.above[members[0]] else (
                self.stack.level_h(port.layer), self.stack.eps_below(port.layer))
            # dielectric above the line (buried / stripline) raises eps_eff
            # beyond the microstrip estimate: search a wider range
            bnd = (0.7, 1.3) if not self.stack.covered(port.layer) else (0.7, 1.8)
            out.append((members, lambda f, w=port.width, h=hp, e=er: (1e-3 + 1j) * analytic.beta(w, h, e, f), bnd))
        return out

    def _extract(self, f, samples, gap_currents, lines=None):
        """S and line data at one frequency from the ports' samples: per port (I, V), each (Ns, Nexc).
        lines: per port group (gamma, Z0) to use instead of fitting them at this frequency alone.
        Returns S, z0, gamma, z0_line, fit residual, incident waves."""
        npt, ni = len(self.ports), len(self.iports)
        n = npt + ni
        zi = np.array([ip["z_ref"] for ip in self.iports], float)
        gam, zl, zr, res = np.zeros(n, complex), np.zeros(n, complex), np.zeros(n), np.zeros(n)
        Acoef, Bcoef = np.zeros((2, n, n), complex)
        miss = np.zeros(npt)
        for k, (members, est, bnd) in enumerate(self._port_lines()):
            keys = [(p, e) for p in members for e in range(n)]
            s_list = [self.pm[p].s for p, _ in keys]
            I_list, V_list = ([samples[p][q][:, e] for p, e in keys] for q in (0, 1))
            if lines is None and self._steady and self._short_window(members[0], est(f)) == 1:  # not to be found here: _steady_lines
                gm = est(f)
                coefs, z0, r = _wave_residual(gm, _wave_groups(s_list, I_list, V_list), self.v_weight)
                z0 = z0 if z0.real > 0 else 50.0 + 0j
            elif lines is None:
                gm, z0, coefs, r = fit_waves(s_list, I_list, V_list, est(f), lossless=self.lossless, bounds=bnd,
                                             v_weight=self.v_weight)
            else:
                gm, z0 = lines[k]
                coefs, _, r = _wave_residual(gm, _wave_groups(s_list, I_list, V_list), self.v_weight, z0,
                                             0.3 * self._short_window(members[0], gm) if self.v_weight else 0.0)
                r = np.sqrt(r)
            for (p, e), (a, bb) in zip(keys, coefs):
                Acoef[p, e], Bcoef[p, e] = a, bb
            for p in members:
                gam[p], zl[p], res[p] = gm, z0, r
                M = np.exp(np.outer(self.pm[p].s, [gm, -gm]))
                AB, (I, V) = np.array([Acoef[p], Bcoef[p]]), samples[p]
                miss[p] = np.sqrt((np.sum(np.abs(M @ AB - I) ** 2) + np.sum(np.abs((M * [1, -1]) @ AB - V / z0) ** 2))
                                  / max(np.sum(np.abs(I) ** 2) + np.sum(np.abs(V / z0) ** 2), 1e-300))
                w = self._short_window(p, gm) if lines is not None and self.v_weight else 0.0
                if w:  # waves for the real |Z0|: at low frequency the phase of Z0 counts (R comparable to omega L)
                    A, B, c = Acoef[p].copy(), Bcoef[p].copy(), np.exp(1j * w * np.angle(z0))
                    Acoef[p], Bcoef[p] = 0.5 * (A + B + c * (A - B)), 0.5 * (A + B - c * (A - B))
        self._misfit[f] = miss
        if ni:  # internal ports: V = Vs - z_ref I, power waves a = Vs / 2 sqrt(z), b = (V - z I) / 2 sqrt(z)
            Vs = np.zeros((ni, n))
            Vs[:, npt:] = np.eye(ni)
            V = Vs - zi[:, None] * gap_currents
            # without the current through the capacitance of a box port's gap (decisions 77, 92)
            cur = gap_currents - 2j * np.pi * f * self._gap_capacitance() @ V
            Acoef[npt:] = (V + zi[:, None] * cur) / (2 * zi[:, None])  # current-normalized: a / sqrt(z)
            Bcoef[npt:] = -(V - zi[:, None] * cur) / (2 * zi[:, None])  # -b / sqrt(z)
            zl[npt:] = zi
            for k in [k for k, ip in enumerate(self.iports) if ip["kind"] == "slot"]:
                # source I_s = 1 A with z_ref in parallel, V = -(port vector . m) = -gap_currents (decision 91):
                # a / sqrt(z) = I_s / 2, -b / sqrt(z) = I_s / 2 - V / z
                Acoef[npt + k] = Vs[k] / 2
                Bcoef[npt + k] = Vs[k] / 2 + gap_currents[k] / zi[k]
                zy = self._slot_port(k, f)
                if zy is not None:  # behind the strap's inductance and the open end's capacitance (decision 94)
                    v, i = -gap_currents[k], Vs[k] + gap_currents[k] / zi[k]
                    v = v - zy[0] * i
                    i = i - zy[1] * v
                    gam[npt + k], zl[npt + k] = zy[2:]
                    Acoef[npt + k], Bcoef[npt + k] = (i + v / zi[k]) / 2, (i - v / zi[k]) / 2
        SI = -Bcoef @ np.linalg.inv(Acoef)  # S for current-normalized waves
        if npt and self.z0_fixed is None:
            zr[:npt] = self._reciprocal_z0(SI[:npt, :npt], zl[:npt].real)
            if ni:
                zr[:npt] = self._anchor_z0(SI, zr[:npt], zi)
        elif npt:
            zr[:npt] = self.z0_fixed
        zr[npt:] = zi
        d = np.sqrt(zr)
        return d[:, None] * SI / d[None, :], zr, gam, zl, res, Acoef

    def _slot_port(self, k, f):
        """(Z, Y) to be taken off internal port k at f, gamma and Z0 of its line (slotcal.py), or None."""
        return self._slot_calibration()(self, k, f)

    def _slot_calibration(self):
        if self._slot_cal is None:
            from .slotcal import SlotCalibration

            self._slot_cal = SlotCalibration(self)
        return self._slot_cal

    def _gap_capacitance(self):
        """Capacitance matrix [F] of the internal ports' gaps, to be taken off: box ports (box.port_capacitances), 0 for the others."""
        if self._gap_c is None:
            from .box import port_capacitances

            self._gap_c = port_capacitances(self, self.iports)
        return self._gap_c

    def _anchor_z0(self, SI, zfeed, zi, prior=1e-4):
        """Feed reference impedances refined by reciprocity with the internal
        ports, whose reference z_ref is exact: per feed group, the
        coupling-weighted mean of log(z_i |SI_ij / SI_ji|) over internal
        ports i and members j, with the feed-only estimate as a weak prior."""
        npt = len(zfeed)
        z = np.array(zfeed, float)
        cmin = getattr(self, "z0_recip_min", None)
        for members in self.groups.values():
            num, den = prior * np.log(np.mean(z[members])), prior
            for j in members:
                for k, zk in enumerate(zi):
                    i = npt + k
                    w = min(abs(SI[i, j]), abs(SI[j, i])) ** 2
                    if w > 0 and (cmin is None or w >= cmin**2):
                        num += w * np.log(zk * abs(SI[i, j] / SI[j, i]))
                        den += w
            z[members] = np.exp(num / den)
        return z

    NO_Z0 = "every port has z0_from='reciprocity': at least one needs 'voltage', or give the reference: Solver(z0=50.0)"

    def _reciprocal_z0(self, SI, zphi, prior=1e-4):
        """Port reference impedances that make S reciprocal.

        With current-normalized waves S = D SI D^-1, D = diag(sqrt(Z0)), so
        reciprocity fixes the ratios Z0_i / Z0_j = SI_ji / SI_ij between port
        groups that couple. The absolute level (and the ratio for groups that
        barely couple) comes from the scalar-potential estimate zphi, which is
        exact in the quasi-static limit.

        Groups of ports with z0_from="reciprocity" (invalid line voltage) are
        left out of that fit; each then gets the coupling-weighted mean of
        Z0_j SI_ji / SI_ij over the "voltage" ports j.
        """
        groups = list(self.groups.values())
        recip = np.array([self.ports[m[0]].z0_from == "reciprocity" for m in groups])
        if recip.all():
            raise ValueError(self.NO_Z0)
        cmin = getattr(self, "z0_recip_min", None)
        if not recip.any():
            return self._voltage_z0(SI, zphi, groups, prior, cmin)
        gid = np.empty(len(self.ports), int)
        for k, members in enumerate(groups):
            gid[members] = k
        vport = ~recip[gid]
        z = np.array(zphi, float)
        vidx = np.nonzero(vport)[0]  # voltage ports, in port order
        vgroups = [np.nonzero(np.isin(vidx, g))[0] for g, r in zip(groups, recip) if not r]
        z[vidx] = self._voltage_z0(SI[np.ix_(vidx, vidx)], z[vidx], vgroups, prior, cmin)
        for k in np.nonzero(recip)[0]:
            num = den = 0.0
            for i in groups[k]:
                for j in np.nonzero(vport)[0]:
                    w = min(abs(SI[i, j]), abs(SI[j, i])) ** 2
                    if w > 0 and (cmin is None or w >= cmin**2):
                        num += w * np.log(z[j] * abs(SI[j, i] / SI[i, j]))
                        den += w
            if den == 0:
                raise ValueError(f"port group {k} (z0_from='reciprocity') does not couple to any voltage port")
            z[groups[k]] = np.exp(num / den)
        return z

    @staticmethod
    def _voltage_z0(SI, zphi, groups, prior, cmin=None):
        """Reciprocity + scalar-potential fit of Z0 over the given groups."""
        if len(groups) == 1:
            return zphi
        gid = np.empty(len(zphi), int)
        for k, members in enumerate(groups):
            gid[members] = k
        rows, rhs, wts = [], [], []
        for i in range(len(gid)):
            for j in range(i + 1, len(gid)):
                if gid[i] != gid[j]:
                    w = min(abs(SI[i, j]), abs(SI[j, i])) ** 2
                    if w > 0 and (cmin is None or w >= cmin**2):
                        r = np.zeros(len(groups))
                        r[gid[i]], r[gid[j]] = 1, -1
                        rows.append(r)
                        rhs.append(np.log(abs(SI[j, i] / SI[i, j])))
                        wts.append(w)
        for k, members in enumerate(groups):
            r = np.zeros(len(groups))
            r[k] = 1
            rows.append(r)
            rhs.append(np.log(np.mean(zphi[members])))
            wts.append(prior)
        sw = np.sqrt(wts)
        logz, *_ = np.linalg.lstsq(np.array(rows) * sw[:, None], np.array(rhs) * sw, rcond=None)
        # keep the absolute level of the scalar-potential estimate
        logz += np.mean(np.log(zphi)) - np.mean(logz[gid])
        return np.exp(logz[gid])
