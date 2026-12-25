import os

import numpy as np
import pytest

from mom25d import GHz, Layout, Solver, Substrate, analytic, mm

pytest.importorskip("triangle")
pytest.importorskip("shapely")

DATA = os.path.join(os.path.dirname(__file__), "data")


def notch_layout():
    W, Ls = 0.6 * mm, 12 * mm
    lay = Layout()
    lay.add_rect(-W / 2 - 1 * mm, -W / 2, W / 2 + 1 * mm, W / 2)
    lay.add_rect(-W / 2, W / 2, W / 2, W / 2 + Ls)
    lay.add_port("P1", (-W / 2 - 1 * mm, 0), "-x", W, 12 * mm)
    lay.add_port("P2", (W / 2 + 1 * mm, 0), "+x", W, 12 * mm)
    return lay


@pytest.mark.parametrize("angle,aspect", [(15.0, None), (20.0, None), (25.0, None), (20.0, 5.0)])
def test_tri_mesh_quality_and_ports(angle, aspect):
    """Isotropic (aspect = 1/tan(angle)): every angle >= min_angle. With an
    anisotropic edge band, only its cells (edge_cell x aspect*edge_cell)
    go below: smallest angle atan(1/aspect)."""
    iso = 1 / np.tan(np.radians(angle))
    lay = notch_layout()
    m = lay.mesh(0.5 * mm, 0.05 * mm, kind="tri", min_angle=angle, max_aspect=aspect or iso)
    amin, rmax = m.quality()
    if aspect is None:
        assert amin >= angle - 0.1
    else:
        assert amin >= np.degrees(np.arctan(1 / aspect)) - 0.1 and rmax < 4
    # structured feeds: every cut is a full row of mesh edges across the line
    for p in lay.ports:
        s = m.cut_positions(p)
        assert s[0] == 0 and s[-1] == pytest.approx(p.length) and np.any(np.isclose(s, p.s_gap))
        assert np.max(np.diff(s)) <= 0.05 * mm * (aspect or iso) * (1 + 1e-9)
        for si in s[1:-1]:
            idx, _ = m.cut_edges(p, si)
            assert m.edge_len[idx].sum() == pytest.approx(p.width, rel=1e-9)
    # copper area is reproduced exactly (no staircase)
    W, Ls = 0.6 * mm, 12 * mm
    area = (W + 2 * mm) * W + W * Ls + 2 * 12 * mm * W
    assert m.area.sum() == pytest.approx(area, rel=1e-9)


def test_tri_rejects_bad_angle():
    with pytest.raises(ValueError):
        notch_layout().mesh(0.5 * mm, 0.05 * mm, kind="tri", min_angle=35)


def test_tri_through_line():
    ER, H = 3.55, 0.508 * mm
    W = analytic.width_for_z0(50, H, ER)
    lay = Layout()
    lay.add_rect(0, -W / 2, 10 * mm, W / 2)
    lay.add_port("P1", (0, 0), "-x", W, 20 * mm)
    lay.add_port("P2", (10 * mm, 0), "+x", W, 20 * mm)
    f = np.array([2, 10]) * GHz
    m = lay.mesh(0.6 * mm, 0.08 * mm, kind="tri", min_angle=15)
    r = Solver(m, Substrate(ER, H), verbose=False).sweep(f)
    np.testing.assert_allclose(r.eeff[:, 0], analytic.eeff(W, H, ER, f), rtol=5e-3)
    z0 = r.z0_line[:, 0].real  # grid mesh: 50.55, 51.28 ohm
    assert z0[0] == pytest.approx(50, rel=0.03) and z0[0] < z0[1] < 1.025 * z0[0]
    assert np.all(np.abs(r.S[:, 0, 0]) < 5e-3)
    np.testing.assert_allclose(np.abs(r.S[:, 1, 0]), 1, atol=5e-3)
    phase = np.angle(r.S[:, 1, 0] * np.exp(1j * analytic.beta(W, H, ER, f) * 10 * mm))
    assert np.all(np.abs(phase) < np.deg2rad(0.5))


def test_tri_notch_filter_vs_openems():
    ref = np.loadtxt(os.path.join(DATA, "notch_openems.txt"))
    f = np.array([2.0, 3.6, 3.65, 3.7, 6.0]) * GHz
    m = notch_layout().mesh(0.5 * mm, 0.05 * mm, kind="tri", min_angle=15)
    r = Solver(m, Substrate(3.66, 0.254 * mm), verbose=False).sweep(f)
    s21 = r.db(1, 0, r.renormalize(50))
    ref21 = 20 * np.log10(np.interp(f, ref[:, 0], ref[:, 2]))
    band = np.abs(ref21) < 15
    assert np.max(np.abs(s21[band] - ref21[band])) < 0.3
    p = np.polyfit(f[1:4] / GHz, s21[1:4], 2)
    assert -p[1] / (2 * p[0]) == pytest.approx(3.671, rel=3e-3)


def test_tri_oblique_line():
    """A 45-degree line between two Manhattan feeds is meshed exactly (no
    staircase): lossless, matched, and its electrical length is the true
    path length."""
    from shapely.geometry import LineString

    ER, H = 3.66, 0.254 * mm
    W = 0.5561 * mm
    a = 3 * mm  # diagonal run: a in x and a in y
    lay = Layout()
    path = LineString([(-1 * mm, 0), (0, 0), (a, a), (a + 1 * mm, a)])
    lay.add_polygon(path.buffer(W / 2, cap_style="flat", join_style="mitre"))
    lay.add_port("P1", (-1 * mm, 0), "-x", W, 8 * mm)
    lay.add_port("P2", (a + 1 * mm, a), "+x", W, 8 * mm)
    m = lay.mesh(0.4 * mm, 0.06 * mm, kind="tri", min_angle=15)
    f = np.array([3, 8]) * GHz
    S = Solver(m, Substrate(ER, H), verbose=False).sweep(f).S
    assert np.all(np.abs(np.sum(np.abs(S) ** 2, axis=1) - 1) < 5e-3)
    assert np.all(np.abs(S[:, 0, 0]) < 0.08)  # two 45-degree mitred bends
    beta = analytic.beta(W, H, ER, f)
    ph = -np.unwrap(np.angle(S[:, 1, 0]))
    L = ph / beta
    # mesh-converged: -0.06..-0.08 mm (mitred bends); a w/2.5 staircase grid
    # gives +0.9 mm on a 6 mm diagonal
    assert np.all(np.abs(L - (2 * mm + np.sqrt(2) * a)) < 0.12 * mm)


def test_tri_shunt_via_vs_openems():
    """test_vias.test_shunt_via_vs_openems on the unstructured mesh."""
    ER, H, W = 3.66, 0.254 * mm, 0.5561 * mm
    d = np.loadtxt(os.path.join(DATA, "via_shunt_openems.txt"))[[13, 39]]  # 3.75, 10.25 GHz
    f, s11_ref, s21_ref = d[:, 0], d[:, 1] + 1j * d[:, 2], d[:, 3] + 1j * d[:, 4]
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    lay.add_port("P1", (-3 * mm, 0), "-x", W, 6 * mm)
    lay.add_port("P2", (3 * mm, 0), "+x", W, 6 * mm)
    lay.add_via(0, 0, drill=0.3 * mm, pad=W)
    m = lay.mesh(0.25 * mm, 0.05 * mm, kind="tri", min_angle=15)
    t = m.via_tris[0]
    assert t.size >= 3 and np.all(np.hypot(*m.centroid[t].T) < 0.15 * mm)
    S = Solver(m, Substrate(ER, H), verbose=False).sweep(f).renormalize(50)
    np.testing.assert_allclose(np.abs(S[:, 1, 0]), np.abs(s21_ref), rtol=0.2)
    np.testing.assert_allclose(np.abs(S[:, 0, 0]), np.abs(s11_ref), atol=0.01)
    assert np.allclose(S[:, 0, 0], S[:, 1, 1], atol=3e-3)  # symmetric layout


def test_tri_oblique_ports():
    """A straight line at 30 degrees with feeds along it equals the same
    line along x (rotation invariance of the whole chain: mesh, cuts,
    voltage samples, wave fit)."""
    ER, H, W, L = 3.66, 0.254 * mm, 0.5561 * mm, 4 * mm
    f = np.array([3, 9]) * GHz
    out = []
    for ang in (0.0, 30.0):
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        from shapely.geometry import LineString

        lay = Layout()
        a, b = -0.5 * L * u, 0.5 * L * u
        lay.add_polygon(LineString([a, b]).buffer(W / 2, cap_style="flat"))
        lay.add_port("P1", tuple(a), ang + 180, W, 8 * mm)
        lay.add_port("P2", tuple(b), ang, W, 8 * mm)
        assert lay.ports[0].aligned == (ang == 0)
        m = lay.mesh(0.4 * mm, 0.06 * mm, kind="tri")
        out.append(Solver(m, Substrate(ER, H), verbose=False).sweep(f))
    r0, r1 = out
    np.testing.assert_allclose(r1.eeff, r0.eeff, rtol=2e-3)
    np.testing.assert_allclose(r1.z0_line.real, r0.z0_line.real, rtol=5e-3)
    np.testing.assert_allclose(r1.S, r0.S, atol=5e-3)
    with pytest.raises(ValueError):  # the tensor grid cannot hold an oblique feed
        lay.mesh(0.4 * mm, 0.06 * mm)


def _random_layout(seed):
    """(layout, edge cell, cell size, copper as drawn): a pour with clearances round random lines, via pads that just touch copper edges (or
    miss them by up to a few um), sometimes a gap port."""
    import shapely
    from shapely import affinity
    from shapely.geometry import Point, Polygon, box

    r = np.random.default_rng(seed)
    gap, sig = r.choice([0.1, 0.15, 0.25]), []
    for _ in range(r.integers(2, 6)):
        x, y = r.uniform(1, 5, 2)
        a = r.choice([0, 0, 90, 45, 30, r.uniform(0, 180)])
        line = box(x - r.uniform(0.3, 1.2), y - 0.15, x + r.uniform(0.3, 1.2), y + 0.15)
        sig.append(affinity.rotate(line, a, origin=(x, y)))
    s = shapely.union_all(sig)
    pour = box(0, 0, 6, 6).difference(s.buffer(gap, quad_segs=int(r.choice([4, 8, 16]))))
    lay, b, xy = Layout(), pour.boundary, []
    for _ in range(r.integers(2, 12)):
        rad, p = r.choice([0.15, 0.2, 0.3]), b.interpolate(r.uniform(0, b.length))
        q = b.interpolate(b.project(p) + 1e-3)
        t = np.array([q.x - p.x, q.y - p.y])
        t /= np.hypot(*t) + 1e-30
        n = np.array([-t[1], t[0]]) * r.choice([1, -1])
        c = np.array([p.x, p.y]) + n * (rad + r.choice([0, 1e-4, 1e-3, 3e-3, -1e-3, -0.02, 0.05]))
        if all(np.hypot(*(c - v)) > 0.62 for v in xy):
            xy.append(c)
            lay.add_via(c[0] * mm, c[1] * mm, drill=rad * mm, pad=2 * rad * mm)
    lay.add_polygon(affinity.scale(shapely.union_all([pour, s]), mm, mm, origin=(0, 0)))
    if r.random() < 0.5:
        p, a = b.interpolate(r.uniform(0, b.length)), np.radians(r.choice([0, 90, r.uniform(0, 360)]))
        p, t = np.array([p.x, p.y]), np.array([np.cos(a), np.sin(a)])
        lay.add_gap_port("G", tuple((p - 0.2 * t) * mm), tuple((p + 0.3 * t) * mm), 0.12 * mm)
    e, d = float(r.choice([0, 0.02, 0.03, 0.05, 0.08])) * mm, float(r.choice([0.2, 0.3, 0.45])) * mm
    drawn = shapely.union_all([lay._poly_union("top")] + [Point(v.xy).buffer(v.pad / 2, quad_segs=8) for v in lay.all_vias()]
                              + [Polygon(p.corners()) for p in lay.ports + lay.lumped])
    return lay, e, d, drawn


# decision 56. Before: 268, 2235, 6339 copper left out and 1882, 2938 a clearance filled, all without an error; 17644 a line left out;
# 898, 4931 crash of the triangulator; 27, 38 "overlapping triangles"; 19212 "hanging node". 16018: shapely's point_on_surface lies on the outline
@pytest.mark.parametrize("seed", [27, 38, 268, 898, 1882, 2235, 2938, 4931, 6339, 16018, 17644, 19212])
def test_tri_mesh_is_the_copper_as_drawn(seed):
    from mom25d.trimesh import triangulate_layout

    lay, e, d, drawn = _random_layout(seed)
    N, T, *_ = triangulate_layout(lay, d, e or None)
    P = N[T]
    u, v = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    area = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    assert abs(area - drawn.area) < 0.2 * (0.05 * min(e or d, d)) * drawn.length  # the copper is snapped to 0.05 edge_cell


@pytest.mark.parametrize("edge", [0.05, None])
def test_tri_clearance_between_touching_pieces(edge):
    """Two C-shaped pieces that meet in two corner points shut in a clearance that is no hole of either. Before decision 56:
    "overlapping triangles" with an edge cell, and without one the 2 x 2 mm clearance was meshed as copper, without an error."""
    from shapely.geometry import Polygon

    lay = Layout()
    left = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 3), (2, 3), (2, 4), (0, 4)]
    right = [(4, 0), (2, 1), (3, 1), (3, 3), (2, 3), (4, 4)]
    polys = [Polygon(np.array(p) * mm) for p in (left, right)]
    for p in polys:
        lay.add_polygon(p)
    m = lay.mesh(0.3 * mm, edge and edge * mm, kind="tri")
    assert m.area.sum() == pytest.approx(sum(p.area for p in polys), rel=5e-3)


def test_tri_check_refuses_wrong_copper():
    from shapely.geometry import box

    from mom25d.trimesh import _check_conforming

    N = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) * mm
    T = np.array([[0, 1, 2], [0, 2, 3]])
    one, other = box(0, 0, 1 * mm, 1 * mm), box(2 * mm, 0, 3 * mm, 1 * mm)
    _check_conforming(N, T, one, 1e-6, "top")
    with pytest.raises(ValueError, match="copper left out"):
        _check_conforming(N, T, one.union(other), 1e-6, "top")
    with pytest.raises(ValueError, match="outside the copper"):
        _check_conforming(N, T, box(0, 0, 1 * mm, 0.3 * mm), 1e-6, "top")
