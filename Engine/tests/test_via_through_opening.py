"""Vias that pass a plane inside one of its openings, and solvers at low frequency (decision 102).
pytest -q Engine/tests/test_via_through_opening.py"""
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from mom25d import Dielectric, Layout, Solver, Stackup, _fast, aperture, mm

F = np.array([0.01e9, 1e9, 10e9])


def _line(opening, method="dense", f=F, length=8.0):
    """Line between two via ports to the ground 0.3 mm below; opening: over a plane with an opening round line and vias."""
    lay = Layout()
    if opening:
        lay.add_plane("L2")
        lay.add_aperture("L2", box(-(length / 2 + 1) * mm, -1 * mm, (length / 2 + 1) * mm, 1 * mm), max_cell=0.5 * mm, edge_cell=0.15 * mm)
    lay.add_rect(-length / 2 * mm, -0.15 * mm, length / 2 * mm, 0.15 * mm, layer="L1")
    for name, s in (("1", -1), ("2", 1)):
        lay.add_via_port(name, lay.add_via(s * (length / 2 - 0.2) * mm, 0, 0.15 * mm, pad=0.2 * mm, top="L1", bottom="gnd"))
    st = Stackup([Dielectric(0.2 * mm, 3.0, 0.002), Dielectric(0.1 * mm, 3.0, 0.002)], {"L1": 2}, "air", planes={"L2": 1} if opening else {})
    return Solver(lay.mesh(0.15 * mm, edge_cell=0.04 * mm, kind="tri"), st, verbose=False, method=method)


def test_via_through_opening_as_without_the_plane():
    """Before: S21 0 / 0.005 / 0.54 at 0.01 / 1 / 10 GHz, a capacitor in series with each via; the FFT solver stopped."""
    S = _line(True).sweep(F, interp=None).S
    ref = _line(False).sweep(F, interp=None).S
    assert np.all(np.abs(S - ref).max((1, 2)) < [1e-4, 5e-3, 3e-2])
    assert np.linalg.svd(S, compute_uv=False).max() < 1.0005
    if _fast.ENABLED:
        assert np.abs(_line(True, "pfft").sweep(F, interp=None).S - S).max() < 5e-5


@pytest.mark.skipif(not _fast.ENABLED, reason="needs numba")
def test_end_charges_compiled_equals_numpy(monkeypatch):
    f = 5e9
    one, two = _line(True, length=2.0), _line(True, length=2.0)
    B = one.apertures().blocks(f)[0]
    monkeypatch.setattr(_fast, "ENABLED", False)
    C = two.apertures().blocks(f)[0]
    assert abs(B - C).max() < 1e-10 * abs(B).max()


def test_path_at_low_frequency():
    """The tail of the path had panels no wider than the wavenumber: 4.4 million nodes at 0.01 GHz."""
    k = 2 * np.pi * 0.01e9 / 3e8
    (a, _, _), (b, _, _) = aperture._path(k, 2 * k, 0.1 * mm, 20 * mm)
    assert a.size + b.size < 60000


def test_hmatrix_at_low_frequency():
    """Far blocks kept charges in current loops: |dS| 0.025 at 0.3 GHz, 0.007 at 1 GHz."""
    f = np.array([0.3e9, 1e9])
    S, ref = (_line(False, m).sweep(f, interp=None).S for m in ("hmatrix", "dense"))
    assert np.all(np.abs(S - ref).max((1, 2)) < [2e-3, 5e-4])
    with pytest.warns(RuntimeWarning, match="H-matrix solver at"):
        _line(False, "hmatrix").sweep([0.02e9], interp=None)


def _slotted(cell=0.25):
    """Line in a stitched pour over a slot in the plane below, via ports at its ends."""
    lay = Layout()
    lay.add_plane("L2")
    lay.add_aperture("L2", box(-1.9 * mm, -0.4 * mm, 1.9 * mm, 0.4 * mm), max_cell=0.2 * mm, edge_cell=0.05 * mm)
    lay.add_rect(-2.5 * mm, -0.15 * mm, 2.5 * mm, 0.15 * mm, layer="L1")
    for s in (1, -1):
        lo, hi = sorted((0.35 * s, 1.0 * s))
        lay.add_rect(-2.5 * mm, lo * mm, 2.5 * mm, hi * mm, layer="L1")
        for x in np.arange(-2.2, 2.3, 0.55):
            lay.add_via(x * mm, 0.7 * s * mm, 0.15 * mm, pad=0.2 * mm, top="L1", bottom="gnd", connect=("L2",))
    for name, s in (("1", -1), ("2", 1)):
        lay.add_via_port(name, lay.add_via(2.3 * s * mm, 0, 0.15 * mm, pad=0.2 * mm, top="L1", bottom="L2"))
    st = Stackup([Dielectric(0.2 * mm, 3.0, 0.002), Dielectric(0.1 * mm, 3.0, 0.002)], {"L1": 2}, "air", planes={"L2": 1})
    return lay.mesh(cell * mm, edge_cell=0.06 * mm, kind="tri"), st


def test_line_over_a_slot_with_fence_vias_at_low_frequency():
    """|S11| of a short line goes as f. Before: 0.055 / 0.012 / 0.071 per GHz at 0.1 / 0.3 / 1 GHz, |S21| above 1. And a quasi-static
    Solver on the same mesh must leave the unknowns of the first one's mesh alone: before, S21 0.05 instead of 1 afterwards."""
    m, st = _slotted()
    f = np.array([0.03e9, 0.1e9, 0.3e9, 1e9])
    S = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    per_f = np.abs(S[:, 0, 0]) / f
    assert np.ptp(per_f) < 0.02 * per_f.mean()
    delay = np.angle(S[:, 1, 0]) / f
    assert np.ptp(delay) < 0.005 * abs(delay.mean())
    Q = Solver(m, st, verbose=False, method="dense", vias="quasi-static").sweep(f[-1:], interp=None).S
    assert np.abs(Q - S[-1:]).max() < 0.005
    again = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    assert np.abs(again - S).max() < 1e-9


def _caged(f, how, opening=(0.25, 0.1), **k):
    """Via from L1 to a bottom line through two planes with 1.2 mm round openings, six ground vias round it: as ref_caged_via_palace.py."""
    st = Stackup([Dielectric(2 * mm, 1.0, 1e-5)] + [Dielectric(0.17 * mm, 3.4, 0.004)] * 3, {"L1": 4, "LB": 1}, "air", planes={"P2": 2, "P3": 3})
    lay, w = Layout(), 0.36 * mm
    for p in ("P2", "P3"):
        lay.add_plane(p)
        if how == "opening":
            lay.add_aperture(p, Point(0, 0).buffer(0.6 * mm, quad_segs=6), max_cell=opening[0] * mm, edge_cell=opening[1] * mm)
    lay.add_rect(-2 * mm, -w / 2, 0, w / 2, layer="L1")
    lay.add_rect(0, -w / 2, 2 * mm, w / 2, layer="LB")
    lay.add_port("1", (-2 * mm, 0), "-x", w, 5 * mm, layer="L1")
    lay.add_port("2", (2 * mm, 0), "+x", w, 12 * mm, layer="LB", margin=1.2 * mm)
    lay.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="LB", **({} if how == "opening" else dict(antipad=1.2 * mm)))
    for a in np.pi / 6 + np.arange(6) * np.pi / 3:
        lay.add_via(0.9 * mm * np.cos(a), 0.9 * mm * np.sin(a), drill=0.3 * mm, pad=0.3 * mm, top="P3", bottom="P2")
    m = lay.mesh(0.25 * mm, 0.06 * mm, kind="tri")
    return m, st, Solver(m, st, verbose=False, **{"method": "dense", **k}).sweep(np.asarray(f), interp=None).S


def test_caged_via_through_meshed_openings():
    """|S11| at 20 / 30 GHz 0.253 / 0.276 (Palace); 0.305 / 0.354 with the opening going through the barrel (decision 102). The openings'
    cells must not matter: with the current of the filaments passing through their triangles there was a resonance at 22 GHz."""
    f = [10e9, 20e9, 22e9, 30e9]
    m, st, S = _caged(f, "opening")
    assert m.whole_vias[0].connect == ("P2", "P3") and m.layout.vias[0].connect == ()
    s11 = 0.5 * np.abs(S[:, 0, 0] + S[:, 1, 1])
    assert abs(s11[1] - 0.253) < 0.01 and abs(s11[3] - 0.276) < 0.016
    phase = np.degrees(np.angle(S[[1, 3], 1, 0] * np.exp(-1j * np.radians([-174.36, 98.69]))))
    assert np.abs(phase).max() < 3
    assert np.linalg.svd(S, compute_uv=False).max() < 1.0005
    ref = _caged(f, "antipad")[2]
    assert np.abs(S - ref).max() < 0.03
    if _fast.ENABLED:
        for method in ("pfft", "hmatrix"):
            T = Solver(m, st, verbose=False, method=method).sweep(np.asarray(f), interp=None).S
            assert np.abs(T - S).max() < 5e-5


def test_field_of_a_charged_via_piece():
    """The linear current function between two planes: what a disc round the via sees, against images of its charge."""
    er, t = 3.0, 0.2 * mm
    st = Stackup([Dielectric(0.3 * mm, er), Dielectric(t, er), Dielectric(0.1 * mm, er)], {"L1": 3}, "air", planes={"P1": 1, "P2": 2})
    k = aperture.ApertureKernels(1e8, st, "P1", "P1", {"up": [], "dn": []}, 10 * mm, {1: ([(0.0, t)], [])})
    rho = np.array([0.02, 0.05, 0.1, 0.3]) * mm
    n = 2000
    z = (np.arange(n) + 0.5) / n * t + 2 * t * np.arange(-200, 201)[:, None]
    enclosed = np.array([1 + 2 / n * ((z / np.hypot(z, r)).sum(0) - np.sign(z).sum(0)).sum() for r in rho])
    assert np.abs(2 * np.pi * k.sides["up"]["pieces"][0](rho)[:, 1] - enclosed).max() < 1e-3


def test_via_pair_in_a_shared_opening_vs_palace():
    """Two vias through one oblong opening per plane (ref_via_pair_palace.py). Before decision 102 |S11| of the differential mode at 10 GHz was 0.76."""
    st = Stackup([Dielectric(2 * mm, 1.0, 1e-5)] + [Dielectric(0.17 * mm, 3.4, 0.004)] * 3, {"L1": 4, "LB": 1}, "air", planes={"P2": 2, "P3": 3})
    lay, w = Layout(), 0.36 * mm
    for p in ("P2", "P3"):
        lay.add_plane(p)
        lay.add_aperture(p, LineString([(0, -0.4 * mm), (0, 0.4 * mm)]).buffer(0.6 * mm, quad_segs=6), max_cell=0.2 * mm, edge_cell=0.08 * mm)
    for i, y in enumerate((-0.4 * mm, 0.4 * mm)):
        lay.add_rect(-2 * mm, y - w / 2, 0, y + w / 2, layer="L1")
        lay.add_rect(0, y - w / 2, 2 * mm, y + w / 2, layer="LB")
        lay.add_port("13"[i], (-2 * mm, y), "-x", w, 6 * mm, layer="L1")
        lay.add_port("24"[i], (2 * mm, y), "+x", w, 12 * mm, layer="LB", margin=1.2 * mm)
        lay.add_via(0, y, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="LB")
        for a in np.arange(5) * np.pi / 4:
            lay.add_via(0.9 * mm * np.cos(a), np.sign(y) * (0.4 + 0.9 * np.sin(a)) * mm, drill=0.3 * mm, pad=0.3 * mm, top="P3", bottom="P2")
    S = Solver(lay.mesh(0.25 * mm, 0.06 * mm, kind="tri"), st, verbose=False, pairs=[("1", "3"), ("2", "4")]).sweep([10e9, 20e9, 30e9], interp=None).S
    for a, b, palace in ((0, 1, (0.086, 0.138, 0.127)), (2, 3, (0.338, 0.543, 0.623))):
        assert np.abs(0.5 * np.abs(S[:, a, a] + S[:, b, b]) - palace).max() < 0.02


@pytest.mark.parametrize("hole", ["antipad", "opening"])
def test_small_pad_does_not_depend_on_the_angle_of_the_board(hole):
    """0.25 mm pad on a 0.15 mm via, edge cells of 0.05 mm = the whole ring of copper round the hole: the current of the filaments entered
    wherever a triangle happened to lie, and S moved by up to 0.05 at 25 GHz when the board was turned."""
    from shapely import affinity
    from shapely.geometry import Point, box

    from mom25d import Dielectric, GHz, Layout, Solver, Stackup, mm

    st = Stackup([Dielectric(0.15 * mm, 3.7), Dielectric(0.2 * mm, 3.0), Dielectric(0.1 * mm, 4.5)], {"L1": 3, "LB": 1}, "air", planes={"P": 2})
    S = []
    for deg, cell in ((0, 1.0), (33, 1.0), (0, 0.5)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        at = lambda x, y: ((c * x - s * y) * mm, (s * x + c * y) * mm)
        turn = lambda g: affinity.affine_transform(g, [c * mm, -s * mm, s * mm, c * mm, 0, 0])
        lay = Layout()
        lay.add_plane("P")
        lay.add_polygon(turn(box(-2, -0.1, 0, 0.1)), layer="L1")
        lay.add_polygon(turn(box(0, -0.1, 2, 0.1)), layer="LB")
        lay.add_via(0, 0, 0.15 * mm, pad=0.25 * mm, top="L1", bottom="LB", antipad=0.5 * mm if hole == "antipad" else None)
        if hole == "opening":
            lay.add_aperture("P", turn(Point(0, 0).buffer(0.25, quad_segs=6)), max_cell=0.1 * mm, edge_cell=0.04 * mm)
        for x, y in ((0, 0.6), (0, -0.6), (0.6, 0.6), (0.6, -0.6)):
            lay.add_via(*at(x, y), 0.15 * mm, pad=0.15 * mm, top="P", bottom="gnd")
        lay.add_port("1", at(-2, 0), float(np.degrees(np.arctan2(-s, -c))), 0.2 * mm, 5 * mm, layer="L1")
        lay.add_port("2", at(2, 0), deg, 0.2 * mm, 5 * mm, layer="LB")
        m = lay.mesh(0.25 * cell * mm, edge_cell=0.05 * cell * mm, kind="tri")
        S.append(Solver(m, st, verbose=False, method="dense").sweep([25 * GHz], interp=None).S[0])
    assert np.abs(S[1] - S[0]).max() < 3e-3
    assert np.abs(S[2] - S[0]).max() < 0.012


def test_via_in_a_narrow_line_does_not_depend_on_the_angle_of_the_board():
    """0.15 mm via in a 0.2 mm line, edge cells of 0.05 mm: the triangles in the hole lay as they fell, and the inductance of the
    via was 20 % low or 10 % high (|S21| 0.081 to 0.115 at 25 GHz). With the wall resolved, 8 filaments and cells of 0.01 mm: 0.1034. The via is a
    short, so its wall is resolved here as well (decision 116); with wall=False 3 % less."""
    from mom25d import GHz

    st = Stackup([Dielectric(0.2 * mm, 3.7)], {"L1": 1}, "air")
    for deg in (0, 22.5, 45):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        lay = Layout()
        for name, x, a in (("1", -2, deg + 180), ("2", 2, deg)):
            lay.add_port(name, (x * c * mm, x * s * mm), a, 0.2 * mm, 5 * mm, layer="L1")
        lay.add_polygon(LineString([(-2 * c * mm, -2 * s * mm), (2 * c * mm, 2 * s * mm)]).buffer(0.1 * mm, cap_style="flat"), layer="L1")
        lay.add_via(0, 0, 0.15 * mm, pad=0.15 * mm, top="L1", bottom="gnd")
        S = Solver(lay.mesh(0.25 * mm, edge_cell=0.05 * mm, kind="tri"), st, verbose=False, method="dense").sweep([25 * GHz], interp=None).S
        assert abs(S[0, 1, 0]) == pytest.approx(0.1034, abs=0.0015)


def test_resolved_wall():
    """add_via(wall=True): 0.3 mm shunt via in a 1.2 mm line on 0.254 mm of eps_r 3.66, |S21| at 12.75 GHz. Cells of 0.1 / 0.025 mm and 16 filaments: 0.351 (0.371 by default)."""
    st = Stackup([Dielectric(0.254 * mm, 3.66)], {"L1": 1}, "air")

    def s21(wall):
        lay = Layout()
        lay.add_rect(-3 * mm, -0.6 * mm, 3 * mm, 0.6 * mm, layer="L1")
        for n, k in (("1", -1), ("2", 1)):
            lay.add_port(n, (3 * k * mm, 0), (k, 0), 1.2 * mm, 6 * mm, layer="L1")
        lay.add_via(0, 0, 0.3 * mm, pad=0.3 * mm, top="L1", bottom="gnd", wall=wall)
        m = lay.mesh(0.25 * mm, edge_cell=0.06 * mm, kind="tri")
        s = Solver(m, st, verbose=False, method="dense")
        assert s.mesh.n_vias == (Solver.OPENING_FILAMENTS if wall else Solver.AUTO_FILAMENTS)
        return abs(s.sweep([12.75e9], interp=None).renormalize(50)[0, 1, 0])

    assert s21(True) == pytest.approx(0.351, abs=0.003)
    assert s21(False) == pytest.approx(0.371, abs=0.005)


def test_shorts_are_found():
    """The wall is resolved by itself where a via shorts a line or the end of a stub, not in fences, pads and ports (decision 116)."""
    lay = Layout()
    lay.add_plane("P")
    lay.add_rect(-3 * mm, -0.15 * mm, 3 * mm, 0.15 * mm, layer="L1")
    lay.add_rect(-0.15 * mm, 0, 0.15 * mm, 1 * mm, layer="L1")  # shorted stub
    lay.add_rect(-3 * mm, -3 * mm, 3 * mm, -1 * mm, layer="L1")  # ground with a fence
    lay.add_rect(1 * mm, 1 * mm, 1.6 * mm, 1.6 * mm, layer="L1")  # grounded pad
    lay.add_rect(-3 * mm, 2 * mm, 3 * mm, 2.3 * mm, layer="L1")  # line on a via port
    lay.add_gap_port("1", (-2.95 * mm, -0.1 * mm), (-2.95 * mm, -1.05 * mm), 0.1 * mm, layer="L1")  # its bridge joins line and ground
    via = dict(drill=0.2 * mm, pad=0.2 * mm, top="L1")
    short = lay.add_via(0, 0.9 * mm, bottom="P", **via)
    others = [lay.add_via(x * mm, -1.3 * mm, bottom="gnd", connect=("P",), **via) for x in (-2, 0, 2)]
    others += [lay.add_via(1.3 * mm, 1.3 * mm, bottom="P", **via)]
    others += [lay.add_via(-2.8 * mm, 2.15 * mm, bottom="P", **via)]
    lay.add_via_port("2", others[-1])
    n = lay.mesh(0.3 * mm, edge_cell=0.05 * mm, kind="tri").n_unknowns
    assert short.resolved and not any(v.resolved for v in others)
    short.wall = False
    assert lay.mesh(0.3 * mm, edge_cell=0.05 * mm, kind="tri").n_unknowns < n and not short.resolved


@pytest.mark.parametrize("via", [False, True])
def test_thick_copper_over_an_opening_at_low_frequency(via):
    """35 um copper, 0.2 mm above a slot, or with a via through an opening: |S11| (slot) and the phase of S21 go as f. The current of the side walls
    had the field of a homogeneous section, which left a charge in loops of magnetic current: |S11| 0.54 at 0.6 GHz, |S| 1.1 (decision 112)."""
    st = Stackup([Dielectric(0.2 * mm, e, 0.003) for e in (3.7, 3.7, 3.0)] + [Dielectric(0.035 * mm, 1.0)], {"LB": 1, "L1": 3, "T": 4}, "air", planes={"P": 2})
    lay = Layout()
    lay.add_plane("P")
    lay.add_rect(-4 * mm, -0.15 * mm, (0.15 if via else 4) * mm, 0.15 * mm, layer="L1")
    if via:
        lay.add_rect(-0.15 * mm, -0.15 * mm, 4 * mm, 0.15 * mm, layer="LB")
        lay.add_via(0, 0, 0.15 * mm, pad=0.25 * mm, top="L1", bottom="LB")
    a, b = (0.4, 0.4) if via else (1.5, 0.5)
    lay.add_aperture("P", box(-a * mm, -b * mm, a * mm, b * mm), max_cell=0.12 * mm, edge_cell=0.04 * mm)
    lay.add_thickness("L1", "T", t=0.035 * mm)
    lay.add_port("1", (-4 * mm, 0), "-x", 0.3 * mm, 8 * mm, layer="L1")
    lay.add_port("2", (4 * mm, 0), "+x", 0.3 * mm, 8 * mm, layer="LB" if via else "L1")
    f = np.array([0.3, 0.6, 1.0, 2.0])
    sol = Solver(lay.mesh(0.25 * mm, edge_cell=0.05 * mm, kind="tri"), st, verbose=False, method="dense")
    assert sol.v_weight > 0  # the opening is far from the cuts of the feeds (decision 111)
    S = sol.sweep(f * 1e9, interp=None).S
    phase = np.degrees(np.angle(S[:, 1, 0])) / f
    print(abs(S[:, 0, 0]), phase)
    assert np.ptp(phase) < 0.3
    assert np.linalg.svd(S, compute_uv=False).max() < 1.001
    if not via:
        assert np.ptp(abs(S[:, 0, 0]) / f) < 0.003
