"""Uneven part of the field in an antipad (uneven.py, decision 58)."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv, jvp

import mom25d.mesh as M
from mom25d import Dielectric, Layout, Solver, Stackup, mm
from mom25d.antipad import FrillModel
from mom25d.uneven import Hole, _bessel, shapes

pytest.importorskip("triangle")
SPEC = (2, 2, 2)


def test_bessel_recurrence():
    x = np.r_[0.0, np.geomspace(1e-6, 2000, 4000)].reshape(-1, 1)
    for n in range(-5, 7):
        assert np.abs(_bessel(n, x) - jv(n, x)).max() < 1e-12


def test_radial_transforms():
    """P^ and X^ against the direct integrals of the shapes' own fields: Int E . grad(J_m c) and Int E . (z x grad)(J_m c)."""
    a, b = 0.15 * mm, 0.6 * mm
    h = Hole(a, b, SPEC)
    for m in (1, 2):
        for kb in (0.3, 3.0, 19.0, 60.0):
            k = kb / b
            T = h.transforms(m, np.array([k + 0j]))[:, 0]
            for j in range(2):
                R = lambda r: (t := (r - a) / (b - a)) * np.sqrt(max(1 - t, 0)) * np.cos(j * np.pi * t)
                Q = lambda r: np.cos(j * np.pi * (r - a) / (b - a))
                dQ = lambda r: -j * np.pi / (b - a) * np.sin(j * np.pi * (r - a) / (b - a))
                kw = dict(limit=400, epsabs=0, epsrel=1e-9)
                assert T[j] == pytest.approx(quad(lambda r: R(r) * jv(m, k * r) * r, a, b, **kw)[0], rel=1e-5, abs=1e-14)
                # E = z x grad(Q c) = -(Q / r) c' r^ + Q' c phi^; -grad P has div(-grad P) = div E, z x grad X the same curl
                p = quad(lambda r: Q(r) * k * jvp(m, k * r) + dQ(r) * jv(m, k * r), a, b, **kw)[0]
                assert T[2 + j] == pytest.approx(p / k ** 2, rel=1e-5, abs=1e-14)
                x = quad(lambda r: dQ(r) * k * jvp(m, k * r) * r + Q(r) * m ** 2 / r * jv(m, k * r), a, b, **kw)[0]
                assert T[4 + j] == pytest.approx(x / k ** 2, rel=1e-5, abs=1e-14)


def test_against_meshed_openings():
    """Two antipads 0.92 mm apart under a trace: the "h" shapes put on the triangle mesh of aperture.py (independent
    kernels and code) give the same self and mutual terms and the same coupling to the trace."""
    from shapely.geometry import Point

    a, b, f = 0.15 * mm, 0.4 * mm, 15e9
    O = np.array([[0, 0], [0.85 * mm, 0.35 * mm]])
    st = Stackup([Dielectric(0.17 * mm, 3.4, 0.004), Dielectric(0.25 * mm, 3.0, 0.004)], {"L1": 2}, "air", planes={"P1": 1})
    lay = Layout()
    lay.add_plane("P1")
    lay.add_rect(-2 * mm, -0.18 * mm, 2 * mm, 0.18 * mm, layer="L1")
    lay.add_port("1", (-2 * mm, 0), "-x", 0.36 * mm, 5 * mm, layer="L1")
    for o in O:
        lay.add_via(*o, drill=2 * a, pad=0.4 * mm, top="L1", bottom="gnd", antipad=2 * b)
    m = lay.mesh(0.25 * mm, kind="tri")
    s = Solver(m, st, verbose=False)
    fm = FrillModel(s)
    g = s.greens(f)
    C, F = fm.blocks(g, g.omega)
    np.testing.assert_allclose(F, F.T, atol=1e-9 * np.abs(F).max())
    n0 = int(fm.offset[-1])
    holes = Layout()
    for o in O:
        holes.add_polygon(Point(*o).buffer(b, quad_segs=24).difference(Point(*o).buffer(a, quad_segs=12)), layer="aperture")
    am = holes.mesh(0.1 * mm, 0.05 * mm, kind="tri")
    m2 = lay.mesh(0.25 * mm, kind="tri")
    m2.set_apertures([dict(planes=("P1", "P1"), mesh=am)])
    B, Y = Solver(m2, st, verbose=False, z0=50.0).apertures().blocks(f)
    nb = am.n_basis
    p0, p1 = am.nodes[am.edge_nodes[:nb, 0]], am.nodes[am.edge_nodes[:nb, 1]]
    t = p1 - p0
    n = np.stack([t[:, 1], -t[:, 0]], 1) / np.hypot(*t.T)[:, None]
    n *= np.sign(((am.centroid[am.tm[:nb]] - am.centroid[am.tp[:nb]]) * n).sum(1))[:, None]
    cols, pick, ns = [], [], len(shapes(SPEC))
    for k, o in enumerate(O):
        q = 0.5 * (p0 + p1) - o
        r, ph = np.hypot(*q.T), np.arctan2(q[:, 1], q[:, 0])
        x = np.clip((r - a) / (b - a), 0, 1)
        er = np.stack([np.cos(ph), np.sin(ph)], 1)
        ep = np.stack([-er[:, 1], er[:, 0]], 1)
        for i, (kind, mu, j, sn) in enumerate(shapes(SPEC)):
            if kind == "e":
                continue
            c, dc = (np.sin(mu * ph), mu * np.cos(mu * ph)) if sn else (np.cos(mu * ph), -mu * np.sin(mu * ph))
            v = (-j * np.pi / (b - a) * np.sin(j * np.pi * x) * c)[:, None] * er + (np.cos(j * np.pi * x) * dc / r)[:, None] * ep
            cols.append(np.where(r < b, (v * n).sum(1), 0))  # M = -z x E = grad(Q c)
            pick.append(n0 + k * ns + i)
    T = np.array(cols).T
    Fu, Fm = F[np.ix_(pick, pick)], -T.T @ Y @ T
    d = np.sqrt(np.abs(np.diag(Fu)))
    e = np.abs(Fm - Fu) / np.outer(d, d)
    h = len(pick) // 2
    assert e.max() < 0.12  # the mesh: falls with its cells
    assert e[:h, h:].max() < 0.003 < 0.02 < (np.abs(Fu) / np.outer(d, d))[:h, h:].max()
    assert np.array_equal(m.tris, m2.tris)
    Cu, Cm = C[:m.n_basis, pick], -(B.toarray()[:m.n_basis] @ T)
    assert np.all(np.abs(Cm - Cu).max(0) < 0.1 * np.abs(Cu).max(0))


def caged(planes, f):
    """L1 line -> 0.3 mm via through `planes` 1.2 mm openings, six cage vias -> line on the bottom level."""
    n = planes + 1
    st = Stackup([Dielectric(2 * mm, 1.0, 1e-5)] + [Dielectric(0.17 * mm, 3.4, 0.004)] * n, {"L1": n + 1, "LB": 1}, "air",
                 planes={f"P{k}": k for k in range(2, n + 1)})
    lay, w = Layout(), 0.36 * mm
    pl = list(st.planes)
    for p in pl:
        lay.add_plane(p)
    lay.add_rect(-2 * mm, -w / 2, 0, w / 2, layer="L1")
    lay.add_rect(0, -w / 2, 2 * mm, w / 2, layer="LB")
    lay.add_port("1", (-2 * mm, 0), "-x", w, 5 * mm, layer="L1")
    lay.add_port("2", (2 * mm, 0), "+x", w, 12 * mm, layer="LB", margin=1.2 * mm)
    lay.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="LB", antipad=1.2 * mm)
    for a in np.pi / 6 + np.arange(6) * np.pi / 3:
        lay.add_via(0.9 * mm * np.cos(a), 0.9 * mm * np.sin(a), drill=0.3 * mm, pad=0.3 * mm, top=pl[-1], bottom=pl[0],
                    connect=tuple(pl[1:-1]))
    return Solver(lay.mesh(0.25 * mm, 0.06 * mm, kind="tri"), st, verbose=False).sweep(np.asarray(f), interp=None).S


def test_caged_via_vs_palace(monkeypatch):
    """Two planes, 10 and 20 GHz. Palace (data/ref_caged_via_palace.py --NP=2): |S11| -16.35 / -12.10 dB, S21 phase
    -88.44 / 184.37 deg, less what it gives for a straight line of zero length (-1.53 / -2.64 deg)."""
    f, ph = [10e9, 20e9], np.array([-86.91, -172.99])
    S = caged(2, f)
    s11, d = np.abs(S[:, 0, 0]), np.angle(S[:, 1, 0] * np.exp(-1j * np.radians(ph)), deg=True)
    assert np.all(np.abs(s11 - 10 ** (np.array([-16.35, -12.10]) / 20)) < 0.035)
    assert np.all(np.abs(d) < 1.5)
    assert np.linalg.svd(S, compute_uv=False).max() < 1.003
    monkeypatch.setattr(M, "FRILL_UNEVEN", None)
    S = caged(2, f)
    assert np.all(np.abs(S[:, 0, 0]) < 0.06)  # Palace 0.152, 0.248
    assert np.angle(S[1, 1, 0] * np.exp(-1j * np.radians(ph[1])), deg=True) > 10
