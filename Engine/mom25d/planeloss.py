"""Copper loss of planes with openings (decision 96).

The magnetic currents of an opening (aperture.py) stand for the field of the copper around it: the current of a line in the
opening flows on the closed plane, half of it perhaps on either face. That copper was lossless. Here every face of a section next to
an opening gets the skin-effect loss of the tangential H on it, in first order (field of perfect copper):

    matrix += Zs sum over faces Int H_a . H_b dS,    H_a the field of unknown a on the copper.

- H is magnetostatic, so the integrals are needed once per model. Magnetic charge div M of the openings, with images in the planes
  of the section (H = grad Int g div M / (j w mu0), g = 2 sum 1 / (4 pi R)), and vertical currents (vias) with theirs.
- Sections with meshed copper are left out: greens.py gives their planes the loss of a solid sheet, openings included, and the
  product of that field with the openings' would be needed as well.
- At a copper edge |H|^2 goes as 1 / distance. The first cell of width e takes the field at the distance e and the integral of
  1 / x from Lewin's stopping distance t / 290 to e.
"""

import numpy as np
import scipy.sparse as sp

from .backref import BackRef
from .constants import MU0

STOP = 1 / 290.8  # stopping distance of a rectangular edge / thickness (Lewin; Vainshtein): e^-pi / (4 pi)
REACH = 4.0  # copper up to this many section heights ...
CHUNK = 512  # points at a time
GRADE = 0.3  # growth of the distance between points per distance from the openings
REACH_WIDTH = 2.0  # ... plus this many mean widths of the opening away from it counts


class _Images:
    """-(1 / rho) d/drho of g = 2 sum 1 / (4 pi sqrt(rho^2 + z_n^2)), z_n = z0 + 2 n d over all n (d None: open, n = 0 only), without
    the direct term if it is singular (z0 = 0)."""

    def __init__(self, z0, d, rho_max, tmin):
        self.direct = z0 == 0.0
        self.rho = np.r_[0.0, np.geomspace(1e-3 * tmin, 1.01 * rho_max, 600)]
        r2 = self.rho[:, None] ** 2
        if d is None:
            z = np.array([z0])
        else:
            z = z0 + 2 * d * np.arange(-60, 61)
        if self.direct:
            z = z[z != 0]
        f = ((r2 + z[None] ** 2) ** -1.5).sum(1) if z.size else np.zeros(self.rho.size)
        if d is not None:  # images farther away as a line
            for a in (z0 + 121 * d, 121 * d - z0):
                R = np.sqrt(r2[:, 0] + a * a)
                f += 1 / (2 * d) / (R * (R + a))  # Int_a^inf dz (rho^2 + z^2)^-3/2
        self.f = f / (2 * np.pi)

    def __call__(self, rho):
        return np.interp(rho, self.rho, self.f)


def _grad_inverse(P, V):
    """grad_t Int_T dS' / R at points P of the plane of the triangles V, pair by pair ((n, 2), (n, 3, 2)); P off their edges."""
    out = np.zeros_like(P)
    for i in range(3):
        a, b = V[:, i], V[:, (i + 1) % 3]
        t = b - a
        L = np.linalg.norm(t, axis=1, keepdims=True)
        t = t / L
        n = np.stack([t[:, 1], -t[:, 0]], 1)  # outwards, triangles run counter-clockwise
        la, lb = ((a - P) * t).sum(1), ((b - P) * t).sum(1)
        h2 = ((a - P) * n).sum(1) ** 2
        Ra, Rb = np.sqrt(la**2 + h2), np.sqrt(lb**2 + h2)
        up = la + lb > 0  # the form without cancellation
        f = np.log(np.where(up, Rb + lb, Ra - la) / np.where(up, Ra + la, Rb - lb))
        out -= n * f[:, None]
    return out


class PlaneLoss:
    """Loss matrix of the openings and vertical currents of an ApertureModel; `add(Y, freq)`."""

    model = BackRef()

    def __init__(self, model):
        self.model = model
        sol = model.solver
        self.stack = st = sol.stack
        n_main = sol.mesh.n_unknowns - model.n
        self.vert = np.array(sorted({v[0] for v in model._vert if v[0] >= sol.mesh.n_basis}), int)  # vias, not the walls of thick metal
        self.col = {k: i for i, k in enumerate(self.vert)}
        self.off = [g["off"] - n_main for g in model.groups]
        n = model.n + self.vert.size
        self.Q = {}  # True: faces of planes with openings, half the foil each; False: other planes -> Int H_a . H_b (openings, vias)
        names = {k: p for p, k in st.planes.items()}
        by_plane = {g["lo"]: i for i, g in enumerate(model.groups)}
        meshed = {st.section(sol.mesh.layer_names[k]) for k in np.unique(sol.mesh.tri_layer)}
        for s in sorted({g["sec"][side] for g in model.groups for side in ("up", "dn")} - meshed):
            zlo = float(st.z[st.bounds[s]])
            closed = st.section_top_pec(s)
            zhi = float(st.z[st.bounds[s + 1]]) if closed else None
            faces = [(names.get(st.bounds[s], "gnd"), zlo)]
            if closed:
                faces.append((names.get(st.bounds[s + 1], "top"), zhi))
            src = [(by_plane[p], z, sg) for (p, z), sg in zip(faces, (1.0, -1.0)) if p in by_plane]
            for p, z in faces:
                own = p in by_plane
                if not own and not st.ground_loss:
                    continue
                pts, W = self._points([i for i, _, _ in src], by_plane.get(p), zlo, zhi)
                if not len(pts):
                    continue
                fields = [(self._charge_field(k, pts, abs(z - zs), zlo, zhi), sg) for k, zs, sg in src]
                R = np.linalg.cholesky(W)  # W = R R^T
                C = sp.block_diag([self._div(k) for k, _, _ in src] + [sp.identity(self.vert.size)], format="csr")
                at = np.concatenate([self.off[k] + np.arange(model.groups[k]["mesh"].n_basis) for k, _, _ in src]
                                    + [model.n + np.arange(self.vert.size)])
                q = np.zeros((C.shape[0],) * 2)  # over triangles (magnetic charge) and vertical currents
                for a in range(0, len(pts), CHUNK):
                    part = slice(a, a + CHUNK)
                    H = np.concatenate([sg * f(part) for f, sg in fields] + [self._via_field(pts[part], z, zlo, zhi)], axis=2)
                    H = np.einsum("pab,apn->bpn", R[part], H).reshape(-1, H.shape[2])
                    q += H.T @ H
                Q = self.Q.setdefault(own, np.zeros((n, n)))
                Q[np.ix_(at, at)] += C.T @ (C.T @ q).T

    # ------------------------------------------------------------ copper
    def _points(self, sources, own, zlo, zhi):
        """Points and weight tensors on the copper of one face near the openings `sources`; own: the group whose openings are
        in this very face."""
        import shapely

        from .mesh import Layout

        groups = self.model.groups
        reg = {i: shapely.union_all(shapely.polygons(groups[i]["mesh"].verts)) for i in sources}
        h = zhi - zlo if zhi is not None else 0.0
        area, e, cell, far = None, np.inf, np.inf, 0.0
        for i, r in reg.items():
            R = REACH * h + REACH_WIDTH * 2 * r.area / r.length
            b = r.buffer(R, quad_segs=2)  # finer arcs would only add points
            far = max(far, R)
            area = b if area is None else area.union(b)
            c = groups[i]["mesh"].cells
            cell = min(cell, 1.5 * c["max_cell"])
            e = min(e, c["edge_cell"] or 0.3 * c["max_cell"])
        rim = None
        if own is not None:
            area = area.difference(reg[own].buffer(1e-9))
            rim = reg[own].boundary
        else:
            cell = max(cell, 0.3 * h)
        lay = Layout()
        lay.add_polygon(area, layer="copper")
        near = shapely.union_all(list(reg.values()))
        shapely.prepare(near)
        m = lay.mesh(cell + GRADE * far, e if own is not None else None, kind="tri", edge_growth=0.0,
                     size=lambda p: cell + GRADE * shapely.distance(shapely.points(p), near))
        P, A = m.centroid.copy(), m.area
        W = A[:, None, None] * np.eye(2)[None]
        if rim is not None:
            c = shapely.points(P)
            near = np.nonzero(shapely.distance(c, rim) < 1.02 * e)[0]
            foot = shapely.get_coordinates(shapely.shortest_line(c[near], rim)).reshape(-1, 2, 2)[:, 1]
            nrm = P[near] - foot
            nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
            P[near] = foot + e * nrm
            stop = STOP * self.stack.t
            nn = nrm[:, :, None] * nrm[:, None, :]
            W[near] += A[near, None, None] * (np.log(e / min(stop, 0.5 * e)) - 1) * nn
        keep = np.ones(len(P), bool)
        for v in self.model.solver.mesh.vias:  # not inside a barrel
            keep &= np.hypot(*(P - v.xy).T) > 0.5 * v.drill
        return P[keep], W[keep]

    # ------------------------------------------------------------ fields
    def _div(self, i):
        """(triangles, basis functions): div f on each triangle of group i."""
        am = self.model.groups[i]["mesh"]
        b = am.tri_basis
        ok = b >= 0
        div = am.tri_sign * np.where(ok, am.edge_len[np.maximum(b, 0)], 0.0) / am.area[:, None]
        return sp.csr_matrix((div[ok], (np.nonzero(ok)[0], b[ok])), shape=(len(am.area), am.n_basis))

    def _charge_field(self, i, pts, z0, zlo, zhi):
        """Function: slice of pts -> (2, points, triangles), grad Int_T g dS' for each triangle of group i."""
        from .aperture import quad_points
        from .integrals import TRI7_BARY, TRI7_W

        am = self.model.groups[i]["mesh"]
        V, A, cen = am.verts, am.area, am.centroid
        size = np.max(np.linalg.norm(V - np.roll(V, 1, axis=1), axis=-1), axis=1)
        d = zhi - zlo if zhi is not None else None
        far = np.linalg.norm(np.maximum(pts.max(0), cen.max(0)) - np.minimum(pts.min(0), cen.min(0))) + size.max()
        F = _Images(z0, d, far, min(d or np.inf, size.min()))
        Q7 = quad_points(V, TRI7_BARY)

        def field(part):
            p = pts[part]
            r = p[:, None] - cen[None]
            rho = np.hypot(r[..., 0], r[..., 1])
            w = F(rho)
            if F.direct:
                with np.errstate(divide="ignore"):
                    w = w + 1 / (2 * np.pi * rho**3)
            G = -r * (w * A)[..., None]
            k, t = np.nonzero(rho < 5 * size)
            rq = p[k][:, None] - Q7[t]
            g = -(rq * (F(np.hypot(rq[..., 0], rq[..., 1])) * TRI7_W)[..., None]).sum(1) * A[t][:, None]
            if F.direct:
                g += _grad_inverse(p[k], V[t]) / (2 * np.pi)
            G[k, t] = g
            return np.moveaxis(G, 2, 0)
        return field

    def _via_field(self, pts, z, zlo, zhi):
        """(2, points, vertical unknowns): H of 1 A along each."""
        out = np.zeros((2, len(pts), self.vert.size))
        for idx, xy, wv, za, zb, sg, _ in self.model._vert:
            za, zb = max(za, zlo), zb if zhi is None else min(zb, zhi)  # its part in this section
            if idx not in self.col or zb - za < 1e-12:
                continue
            for p, w in zip(xy, wv):
                d = pts - p
                rho = np.hypot(d[:, 0], d[:, 1])
                if zhi is not None and abs(za - zlo) < 1e-12 and abs(zb - zhi) < 1e-12:
                    h = 1 / (2 * np.pi * rho)
                else:
                    h = self.model._hphi(rho, za, zb, z, zlo, zhi)
                out[:, :, self.col[idx]] += sg * w * h / rho * np.stack([-d[:, 1], d[:, 0]])
        return out

    # ------------------------------------------------------------ matrix
    def add(self, Y, freq):
        """Adds the loss among the openings to Y; (D_mv, D_vv) at freq, v: the unknowns self.vert."""
        from . import _fast

        st, n = self.stack, self.model.n
        a = 1 / (2j * np.pi * freq * MU0)
        Dmv, Dvv = np.zeros((n, self.vert.size), complex), np.zeros((self.vert.size,) * 2, complex)
        for own, Q in self.Q.items():
            z = complex(st.surface_impedance(freq, 0.5 * st.t if own else st.t))
            if _fast.ENABLED:
                _fast.add_real(Y, Q, a * a * z)
            else:
                Y += a * a * z * Q[:n, :n]
            Dmv += a * z * Q[:n, n:]
            Dvv += z * Q[n:, n:]
        return Dmv, Dvv
