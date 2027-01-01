"""Uneven part of the field in an antipad (uneven.py, decisions 58 and 59)."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import jv, jvp

import mom25d.mesh as M
from mom25d import Dielectric, GHz, Layout, Solver, Stackup, mm
from mom25d.antipad import FrillModel
from mom25d.uneven import Hole, _bessel, radial_q, shapes

pytest.importorskip("numba")  # meshes without the triangle package too
SPEC = (2, 1, 4)


def slope(j, t):
    """dQ_j/dt of uneven.radial_q, written out on its own."""
    if j in (2, 3):
        return (4 if j == 2 else 7) * t ** (j - 1) * np.sqrt(np.clip(1 - t, 0, 1))
    n = {0: 0, 1: 1}.get(j, j - 2)
    return -n * np.pi * np.sin(n * np.pi * t)


def test_radial_functions():
    t = np.linspace(0, 1, 7)[1:-1]
    for j in range(6):
        for x in t:
            assert radial_q(j, x) - radial_q(j, 0) == pytest.approx(quad(lambda y: slope(j, y), 0, x)[0], abs=1e-9)


def test_bessel_recurrence():
    x = np.r_[0.0, np.geomspace(1e-6, 2000, 4000)].reshape(-1, 1)
    for n in range(-5, 7):
        assert np.abs(_bessel(n, x) - jv(n, x)).max() < 1e-12


def test_radial_transforms():
    """P^ and X^ against the direct integrals of the shapes' own fields: Int E . grad(J_m c) and Int E . (z x grad)(J_m c)."""
    a, b = 0.15 * mm, 0.6 * mm
    nr, nq = 2, 5
    h = Hole(a, b, (2, nr, nq))
    for m in (1, 2):
        for kb in (0.3, 3.0, 19.0, 60.0):
            k = kb / b
            T = h.transforms(m, np.array([k + 0j]))[:, 0]
            for j in range(nq):
                R = lambda r: (t := (r - a) / (b - a)) * np.sqrt(max(1 - t, 0)) * np.cos(j * np.pi * t)
                Q = lambda r: float(radial_q(j, (r - a) / (b - a)))
                dQ = lambda r: slope(j, (r - a) / (b - a)) / (b - a)
                kw = dict(limit=400, epsabs=0, epsrel=1e-9)
                if j < nr:
                    assert T[j] == pytest.approx(quad(lambda r: R(r) * jv(m, k * r) * r, a, b, **kw)[0], rel=1e-5, abs=1e-14)
                # E = z x grad(Q c) = -(Q / r) c' r^ + Q' c phi^; -grad P has div(-grad P) = div E, z x grad X the same curl
                p = quad(lambda r: Q(r) * k * jvp(m, k * r) + dQ(r) * jv(m, k * r), a, b, **kw)[0]
                assert T[nr + j] == pytest.approx(p / k ** 2, rel=1e-5, abs=1e-14)
                x = quad(lambda r: dQ(r) * k * jvp(m, k * r) * r + Q(r) * m ** 2 / r * jv(m, k * r), a, b, **kw)[0]
                assert T[nr + nq + j] == pytest.approx(x / k ** 2, rel=1e-5, abs=1e-14)


def test_against_meshed_openings(monkeypatch):
    """Two antipads 0.92 mm apart under a trace: the "h" shapes put on the triangle mesh of aperture.py (independent
    kernels and code) give the same self and mutual terms and the same coupling to the trace."""
    from shapely.geometry import Point

    monkeypatch.setattr(M, "FRILL_UNEVEN", SPEC)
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
    am = holes.mesh(0.07 * mm, 0.035 * mm, kind="tri", edge_growth=0)  # the fields of `shapes` are put on it as drawn
    m2 = lay.mesh(0.25 * mm, kind="tri")
    m2.set_apertures([dict(planes=("P1", "P1"), mesh=am)])
    s2 = Solver(m2, st, verbose=False, z0=50.0)  # kept: its aperture model does not keep it (decision 63)
    B, Y = s2.apertures().blocks(f)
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
            v = (slope(j, x) / (b - a) * c)[:, None] * er + (radial_q(j, x) * dc / r)[:, None] * ep
            cols.append(np.where(r < b, (v * n).sum(1), 0))  # M = -z x E = grad(Q c)
            pick.append(n0 + k * ns + i)
    T = np.array(cols).T
    Fu, Fm = F[np.ix_(pick, pick)], -T.T @ Y @ T
    d = np.sqrt(np.abs(np.diag(Fu)))
    e = np.abs(Fm - Fu) / np.outer(d, d)
    h = len(pick) // 2
    assert e.max() < 0.09  # the mesh: 0.145 / 0.074 / 0.045 with cells of 0.1 / 0.07 / 0.05 mm
    assert e[:h, h:].max() < 0.004 < 0.02 < (np.abs(Fu) / np.outer(d, d))[:h, h:].max()
    assert np.array_equal(m.tris, m2.tris)
    Cu, Cm = C[:m.n_basis, pick], -(B.toarray()[:m.n_basis] @ T)
    assert np.all(np.abs(Cm - Cu).max(0) < 0.07 * np.abs(Cu).max(0))


@pytest.mark.parametrize("d", [0.0, 0.9])
def test_coupling_of_two_antipads_vs_quadrature(d):
    """UnevenField._couple (a few Bessel functions, matrix products) against the angular integral done numerically, on a path with
    a complex part; also with the axisymmetric rings of the other antipad."""
    from mom25d.uneven import UnevenField, _bessels, _trig

    rng, spec, th = np.random.default_rng(1), (2, 1, 2), 0.7
    k = np.concatenate([np.linspace(0.01, 6, 30) + 0.3j, np.linspace(6, 60, 80) + 0j])
    A = [(m, j, _trig(m, sn, j == 0)) for m in (1, 2) for sn in (False, True) for j in range(3)] + [None]
    T1, T2 = ({m: rng.normal(size=(3, k.size)) + 1j * rng.normal(size=(3, k.size)) for m in (1, 2)} for _ in range(2))
    ring, T2r = [(0, q, _trig(0, False)) for q in range(2)], {0: rng.normal(size=(2, k.size))}
    J = _bessels(2 * spec[0], k * d) if d else [1.0]
    al = 2 * np.pi * np.arange(400) / 400
    c = lambda p: p[2] @ np.exp(1j * p[0] * np.outer([1, -1], al))
    e = np.exp(-1j * np.outer(k, d * np.cos(al - th)))
    for B, T in ((A, T2), (ring, T2r)):
        got = UnevenField._couple(1 / k, A, T1, B, T, J, th)
        for i, p in enumerate(A):
            for j, q in enumerate(B):
                ref = 0.0
                if p and q:
                    ang = 1j ** p[0] * (-1j) ** q[0] * (e * c(p) * c(q)).mean(1) * 2 * np.pi
                    ref = (ang / k * T1[p[0]][p[1]] * T[q[0]][q[1]]).sum()
                assert got[i, j] == pytest.approx(ref, abs=1e-8)
        if not d:
            break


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
    """Two planes, 20 and 30 GHz. Palace (data/ref_caged_via_palace.py --NP=2 --gnd=2 --Y=7 --L=7 --air=5): |S11| -11.93 /
    -11.17 dB, S21 phase -177.29 / 95.20 deg, less its phase error on a straight line of the same feeds (-2.93 / -3.49 deg)."""
    f, ph = [20e9, 30e9], np.array([-174.36, 98.69])
    S = caged(2, f)
    s11, d = 0.5 * np.abs(S[:, 0, 0] + S[:, 1, 1]), np.angle(S[:, 1, 0] * np.exp(-1j * np.radians(ph)), deg=True)
    assert np.all(np.abs(s11 - 10 ** (np.array([-11.93, -11.17]) / 20)) < [0.006, 0.007])  # cosine shapes only (decision 58): 0.020, 0.036
    assert np.all(np.abs(d) < 1.0)
    assert np.linalg.svd(S, compute_uv=False).max() < 1.003
    monkeypatch.setattr(M, "FRILL_UNEVEN", None)
    S = caged(2, f)
    assert np.all(np.abs(S[:, 0, 0]) < 0.06)  # Palace 0.253, 0.276
    assert np.angle(S[0, 1, 0] * np.exp(-1j * np.radians(ph[0])), deg=True) > 10


def test_antipads_couple_to_the_whole_board():
    """24 mm line, 0.1 mm above and below a plane, that changes sides six times: antipad= against meshed openings. The potential of an opening at
    the line was cut off at 15 layer heights, which acted as a voltage in series there (|dS| 0.05 at 10 GHz; decision 109)."""
    from shapely.geometry import Point

    def board(meshed):
        st = Stackup([Dielectric(h * mm, 3.0, 0.003) for h in (0.2, 0.1, 0.1)], {"LB": 1, "L1": 3}, "air", planes={"P": 2})
        lay = Layout()
        lay.add_plane("P")
        x = np.linspace(-6, 6, 4)
        for i, (a, b) in enumerate(zip(x, x[1:])):
            lay.add_rect(a * mm, -0.12 * mm, b * mm, 0.12 * mm, layer="LB" if i % 2 else "L1")
            if i < 2:
                lay.add_via(b * mm, 0, 0.2 * mm, pad=0.4 * mm, top="L1", bottom="LB", antipad=None if meshed else 0.8 * mm)
                if meshed:
                    lay.add_aperture("P", Point(b * mm, 0).buffer(0.4 * mm, quad_segs=12), max_cell=0.12 * mm, edge_cell=0.03 * mm)
        for x in np.arange(-5.5, 6):
            for s in (-1, 1):
                lay.add_via(x * mm, s * 1.2 * mm, 0.2 * mm, pad=0.2 * mm, top="P", bottom="gnd")
        for n, k in (("1", -1), ("2", 1)):
            lay.add_port(n, (6 * k * mm, 0), (k, 0), 0.24 * mm, 6 * mm, layer="L1")
        return Solver(lay.mesh(0.25 * mm, edge_cell=0.05 * mm, kind="tri"), st, verbose=False).sweep([0.1 * GHz, 10 * GHz, 30 * GHz], interp=None).S

    d = abs(board(True) - board(False)).max((1, 2))
    print(d)
    assert d[0] < 1e-3 and d[1:].max() < 0.02  # at 0.1 GHz 0.09: currents alone fitted in the feeds of every model with an opening (decision 111)
