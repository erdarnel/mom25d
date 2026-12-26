"""Full-wave via currents (viawave.py, Solver(vias="full")) and split barrels (Mesh.split_barrels)."""
import warnings

import numpy as np
import pytest
from scipy.special import hankel2

from mom25d import Dielectric, Layout, Solver, Stackup, Substrate, mm
from mom25d.constants import C0, MU0
from mom25d.viawave import SectionKernels

GHz = 1e9
F = np.array([3.75, 8.25, 12.75]) * GHz
W, H = 0.5561 * mm, 0.254 * mm
# openEMS, tests/data/ref_shunt_via_fine_openems.py, L / mu0 [um]: 6 --big (PEC edges on mesh lines: via too large,
# inductance too low) and 8 --big --thirds (edge correction). The two bracket the answer.
OPENEMS = {1.0: ([21.68, 21.52, 21.48], [23.91, 24.04, 24.06]), 3.66: ([21.02, 20.11, 19.14], [23.56, 22.63, 21.62])}


def test_full_height_current_in_a_closed_section_is_the_tem_wave():
    f, h, er = 20 * GHz, 0.5 * mm, 3.5 * (1 - 0.004j)
    k0 = 2 * np.pi * f / C0
    sec = Stackup([Dielectric(0.2 * mm, 3.5, 0.004), Dielectric(0.3 * mm, 3.5, 0.004)], {"m": 1}, "pec")
    r = np.array([0.05, 0.3, 1, 5, 20]) * mm
    ref = -(k0**2) * h * hankel2(0, k0 * np.sqrt(er) * r) / 4j
    np.testing.assert_allclose(SectionKernels(f, sec, [(0, h)], 0.03).K(0, 0, r), ref, rtol=1e-6)


def test_kernels_in_air_vs_images():
    f = 40 * GHz
    k = 2 * np.pi * f / C0
    sec = Stackup([Dielectric(1 * mm, 1.0), Dielectric(0.7 * mm, 1.0), Dielectric(0.8 * mm, 1.0)], {"a": 1, "b": 2, "c": 3}, "air")
    sp, zl = [(1 * mm, 2.5 * mm), (0, 1 * mm)], [1 * mm, 1.7 * mm, 2.5 * mm]
    S = SectionKernels(f, sec, sp, 0.03)
    t, w = np.polynomial.legendre.leggauss(400)
    q = [(0.5 * (a + b) + 0.5 * (b - a) * t, 0.5 * (b - a) * w) for a, b in sp]

    def G(r, z, zz, s):
        R1, R2 = np.sqrt(r * r + (z - zz) ** 2), np.sqrt(r * r + (z + zz) ** 2)
        return (np.exp(-1j * k * R1) / R1 + s * np.exp(-1j * k * R2) / R2) / (4 * np.pi)

    cur = lambda n, fn: -np.ones(400) if fn == 0 else -(2 * (q[n][0] - sp[n][0]) / (sp[n][1] - sp[n][0]) - 1)
    rho = lambda n, fn: 0.0 if fn == 0 else -2 / (sp[n][1] - sp[n][0])  # barrel charge
    for r in (0.1 * mm, 0.5 * mm, 4 * mm):
        for n in (0, 1):
            for b in (0, 1):
                y, wy = q[n]
                for i in range(3):
                    ref = (wy * rho(n, b) * G(r, zl[i], y, -1)).sum()
                    assert abs(S.D(2 * n + b, i, np.array([r]))[0] - ref) < 1e-3
                for m in (0, 1):
                    for a in (0, 1):
                        z, wz = q[m]
                        ref = -k * k * (wz * cur(m, a)) @ G(r, z[:, None], y[None], 1) @ (wy * cur(n, b))
                        ref += rho(m, a) * rho(n, b) * (wz @ G(r, z[:, None], y[None], -1) @ wy)
                        assert abs(S.K(2 * m + a, 2 * n + b, np.array([r]))[0] - ref) < 1e-3


def shunt(er, vias, split, drill=2 * 0.59017 * 0.26587 * mm):
    """L / mu0 [um] of a via (drill: circle equivalent to the reference's square) under a through line, and sum |S|^2."""
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    lay.add_port("P1", (-3 * mm, 0), "-x", W, 12 * mm)
    lay.add_port("P2", (3 * mm, 0), "+x", W, 12 * mm)
    lay.add_via(0, 0, drill=drill, pad=W)
    m = lay.mesh(0.25 * mm, 0.05 * mm, kind="tri", size=lambda p: np.maximum(0.05 * mm, 0.35 * (np.hypot(*p.T) - 0.2 * mm)))
    if split:
        m.split_barrels(split)
    res = Solver(m, Stackup([Dielectric(H, er)], {"top": 1}), verbose=False, vias=vias).sweep(F, interp=None)
    z = res.z0_line[:, 0].real
    S = np.array([res.renormalize(z[i])[i] for i in range(F.size)])
    a = np.abs(S[:, 1, 0])
    return z / 2 * a / np.sqrt(1 - a * a) / (2 * np.pi * F) / MU0 * 1e6, (np.abs(S[:, :, 0]) ** 2).sum(1)


@pytest.mark.parametrize("er", [1.0, 3.66])
def test_split_full_wave_via_vs_openems(er):
    pytest.importorskip("triangle")
    L, p = shunt(er, "full", 4)
    lo, hi = OPENEMS[er]
    assert np.all(L > np.array(lo)) and np.all(L < 1.02 * np.array(hi))  # 2 %: line fit in air at 3.75 GHz
    # power that leaves by the ports: in air the via radiates (openEMS 0.997 at 12.75 GHz; here 0.990-0.993, port fit)
    np.testing.assert_allclose(p, 1, atol=3e-3 if er > 1 else 1e-2)
    assert np.all(p < 1.002)


def caged(planes, f, split=4):
    """Shorted caged via: L1 line -> 0.3 mm via through planes - 1 openings of 1.2 mm -> lowest plane; six cage vias."""
    n = planes  # dielectrics; the lowest plane is the ground
    st = Stackup([Dielectric(0.17 * mm, 3.4, 0.004)] * n, {"L1": n}, "air", planes={f"P{k}": k for k in range(1, n)})
    lay, w = Layout(), 0.36 * mm
    for p in st.planes:
        lay.add_plane(p)
    lay.add_rect(-2 * mm, -w / 2, 0, w / 2, layer="L1")
    lay.add_port("1", (-2 * mm, 0), "-x", w, 8 * mm, layer="L1", margin=1.2 * mm)
    lay.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="L1", bottom="gnd", antipad=1.2 * mm)
    pl = [f"P{k}" for k in range(1, n)]
    for a in np.pi / 6 + np.arange(6) * np.pi / 3:
        lay.add_via(0.9 * mm * np.cos(a), 0.9 * mm * np.sin(a), drill=0.3 * mm, pad=0.3 * mm, top=pl[-1], bottom="gnd",
                    connect=tuple(pl[:-1]))
    m = lay.mesh(0.25 * mm, 0.06 * mm, kind="tri").split_barrels(split)
    s = Solver(m, st, verbose=False, vias="full")
    return s, s.sweep(np.asarray(f), interp=None)


def test_caged_via_vs_openems():
    """Phase of S11 [deg] at 10, 20, 30 GHz between two openEMS meshes (tests/data/ref_caged_via_openems.py), +- 6 deg."""
    pytest.importorskip("triangle")
    s, r = caged(5, [10 * GHz, 20 * GHz, 30 * GHz])
    assert len(s.mesh.frills) == 4 and len(s.mesh.frills[0]["seg_up"]) == 4
    z = r.z0_line[:, 0].real
    a = np.array([np.angle(r.renormalize(z[i])[i, 0, 0], deg=True) for i in range(3)])
    assert np.all(a > np.array([61.8, -46.3, -147.2]) - 6) and np.all(a < np.array([67.6, -36.3, -134.0]) + 6)


def test_plate_current_agrees_with_the_frill_model():
    """Uniform via current in a closed section -> antipad frill: spectral form (viawave) against the mode sum (antipad)."""
    from mom25d.antipad import ring_spectrum
    from mom25d.viawave import _j0

    pytest.importorskip("triangle")
    s, _ = caged(3, [20 * GHz])
    g = s.greens(20 * GHz)
    s.impedance(20 * GHz, g)
    W, fm = s._wave, s._frills
    C, _ = fm.blocks(g, g.omega)
    fr = fm.frills[0]
    sd, sec, eps, t, far, plate = next(q for q in fm.sides[0] if q[4] == "pec")
    kr, wk = fm._path(g._sub.get(sec), eps, g.omega / C0, 400 / fr["a"], fr["b"])
    pc, sp = W.secs[sec].plate_current(kr, sd < 0)
    q = fr["seg_low" if sd < 0 else "seg_up"][0]
    fn = 2 * next(x[1] for x in W.pieces[sec][1] if x[0] == q)
    R = np.array([(ring_spectrum(j, kr, fm.nodes[0]) * wk * kr / (2 * np.pi) * _j0(kr * fr["a"]) * pc[fn]).sum() for j in range(4)])
    R[0] += sp[fn]
    np.testing.assert_allclose(sd * R, C[s.mesh.n_basis + q, :4], atol=1e-4)


def test_split_barrels_refuses_what_it_cannot_do():
    lay = Layout()
    lay.add_rect(-1 * mm, -1 * mm, 1 * mm, 1 * mm)
    k = lay.add_via(0, 0, drill=0.3 * mm)
    lay.add_via_port("V", k)
    with pytest.raises(NotImplementedError):
        lay.mesh(0.25 * mm).split_barrels()


@pytest.mark.parametrize("method", ["pfft", "hmatrix"])
@pytest.mark.parametrize("case", ["traces", "antipads", "thick"])
def test_compressed_solvers_match_dense(case, method):
    """The linear functions as unknowns of the operator (decision 52) against their elimination in the dense solver: vias between
    traces and ground (thin and thick copper), and pieces of a caged via that only meet antipads."""
    pytest.importorskip("triangle")
    pytest.importorskip("numba")
    f = np.array([1, 10, 30]) * GHz
    if case == "antipads":
        s, _ = caged(3, f[1:2])
        m, st = s.mesh, s.stack
    else:
        lay = Layout()
        lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
        lay.add_rect(-3 * mm, W / 2 + 0.2 * mm, 3 * mm, W / 2 + 1.2 * mm)
        for x in (-2, 0, 2):
            lay.add_via(x * mm, W / 2 + 0.7 * mm, drill=0.3 * mm)
        lay.add_via(0, 0, drill=0.2 * mm)
        lay.add_port("P1", (-3 * mm, 0), "-x", W, 6 * mm)
        lay.add_port("P2", (3 * mm, 0), "+x", W, 6 * mm)
        st = Stackup([Dielectric(H, 3.66, 0.0037)], {"top": 1})
        if case == "thick":
            lay.add_thickness("top", "top_t")
            st = THICK
        m = lay.mesh(0.4 * mm, 0.08 * mm, kind="tri").split_barrels(4)
    a, b = (Solver(m, st, verbose=False, method=k, vias="full") for k in ("dense", method))
    assert np.abs(a.sweep(f, interp=None).renormalize(50) - b.sweep(f, interp=None).renormalize(50)).max() < 3e-4
    assert b._hop.nl_via and max(b._hop.stats["gmres_iterations"]) < 30


def test_auto_method_with_full_wave_vias(monkeypatch):
    pytest.importorskip("triangle")
    pytest.importorskip("numba")
    s, _ = caged(3, [10 * GHz])
    assert s.method == "dense"
    monkeypatch.setattr(Solver, "HMATRIX_N", 100)
    monkeypatch.setattr(Solver, "AUTO_NEAR", 1.0)
    assert Solver(s.mesh, s.stack, verbose=False, vias="full").method == "pfft"


def _pair():
    """Two GCPW lines 4 mm apart in one stitched pour, 50 ohm gap ports at the line ends."""
    from shapely.affinity import scale
    from shapely.geometry import box

    lay = Layout()
    lines = [box(-4, y - 0.25, 4, y + 0.25) for y in (-2, 2)]
    pour = box(-5.5, -5, 5.5, 5)
    for q in lines:
        pour = pour.difference(q.buffer(0.2, join_style=2))
    for g in lines + [pour]:
        lay.add_polygon(scale(g, mm, mm, origin=(0, 0)))
    for y in (-2, 2):
        for x in np.arange(-4.5, 4.6, 1.5):
            for s in (-1, 1):
                lay.add_via(x * mm, (y + 0.85 * s) * mm, drill=0.3 * mm)
        for s in (-1, 1):
            lay.add_via(4.5 * s * mm, y * mm, drill=0.3 * mm)
            lay.add_gap_port(f"P{y}{s}", (3.99 * s * mm, y * mm), (4.21 * s * mm, y * mm), 0.5 * mm)
    return lay


def test_stitched_line_pair_vs_palace():
    """Coupling between lines through stitched ground with the default vias (decision 53). Palace: near end -59.4 / -55.3 dB, far end
    -55.0 / -50.1 dB at 10 / 20 GHz; openEMS within 0.6 dB of that. The quasi-static vias give -42.9 / -34.7 and -39.6 / -29.1 dB."""
    pytest.importorskip("triangle")
    r = Solver(_pair().mesh(0.6 * mm, 0.08 * mm, kind="tri"), Substrate(3.66, H, 0.0037), verbose=False).sweep(np.array([10, 20]) * GHz, interp=None)
    db = 20 * np.log10(np.abs(r.renormalize(50)[:, :, 0]))
    np.testing.assert_allclose(db[:, 2:], [[-59.4, -55.0], [-55.3, -50.1]], atol=1.5)


THICK = Stackup([Dielectric(H, 3.66, 0.0037), Dielectric(0.035 * mm, 1.0)], {"top": 1, "top_t": 2})


def test_thick_stitched_line_pair_vs_palace():
    """The same pair in 35 um copper (decision 60). Palace, copper as solid blocks: near end -58.3 / -55.1 dB, far end -55.5 / -50.5 dB at
    10 / 20 GHz. The quasi-static vias, the only ones with thick metal before, give -43.4 / -35.9 and -39.9 / -28.8 dB."""
    pytest.importorskip("triangle")
    lay = _pair()
    lay.add_thickness("top", "top_t")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = Solver(lay.mesh(0.8 * mm, 0.12 * mm, kind="tri"), THICK, verbose=False)
    assert s.vias_full and s.mesh.n_walls
    r = s.sweep(np.array([10, 20]) * GHz, interp=None).renormalize(50)
    np.testing.assert_allclose(20 * np.log10(np.abs(r[:, 2:, 0])), [[-58.3, -55.5], [-55.1, -50.5]], atol=1.5)
    assert np.linalg.norm(r, 2, axis=(1, 2)).max() < 1


def test_via_between_thick_levels_vs_palace():
    """35 um strips on two levels, a via through a 0.7 mm opening between them; one piece of the via lies inside the lower strip. S21 phase in
    Palace at 15 GHz 145.5 deg (thin copper 143.9 deg)."""
    pytest.importorskip("triangle")
    from test_antipad import transition

    t = 0.035 * mm
    st = Stackup([Dielectric(H, 3.66), Dielectric(t, 3.66), Dielectric(H - t, 3.66), Dielectric(H, 3.66), Dielectric(t, 1.0)],
                 {"inner": 1, "inner_t": 2, "top": 4, "top_t": 5}, planes={"L2": 3})
    lay = transition(0.7 * mm).layout
    lay.add_thickness("top", "top_t")
    lay.add_thickness("inner", "inner_t")
    S = Solver(lay.mesh(0.4 * mm, 0.08 * mm, kind="tri"), st, verbose=False).sweep([15 * GHz], interp=None).S[0]
    assert abs(np.angle(S[1, 0], deg=True) - 145.5) < 1.5 and abs(abs(S[0, 0]) - 0.22) < 0.03
    assert np.linalg.norm(S, 2) < 1.002


def test_default_vias():
    """vias="auto": 4 filaments except in vias that pass a plane and via ports; an earlier split by the user is kept; a later quasi-static
    Solver on the same mesh gets the vias as drawn; box: quasi-static with a warning."""
    from test_antipad import plane_stack, transition

    s = Solver(transition(0.7 * mm), plane_stack(), verbose=False)
    m = s.mesh
    assert s.vias_full and len(m.vias) == 1 + 4 * 4 and len(m.whole_vias) == 5 and m.vias[0].drill == 0.3 * mm
    q = Solver(m, plane_stack(), verbose=False, vias="quasi-static")
    assert len(q.mesh.vias) == 5 and not q.vias_full and len(s.mesh.vias) == 17
    assert len(Solver(transition(None).split_barrels(3), plane_stack(), verbose=False).mesh.vias) == 15
    sub = Substrate(3.66, H, 0.0037)

    def pad(**kw):
        lay = Layout()
        lay.add_rect(-1 * mm, -1 * mm, 1 * mm, 1 * mm)
        lay.add_via(-0.5 * mm, 0, drill=0.3 * mm)
        lay.add_via(0.5 * mm, 0, drill=0.3 * mm)
        return lay

    lay = pad()
    lay.add_via_port("V", 1)
    s = Solver(lay.mesh(0.25 * mm), sub, verbose=False)
    assert len(s.mesh.vias) == 5 and np.count_nonzero(s.mesh.internal_port_vectors()) == 1
    assert Solver(s.mesh, sub, verbose=False).mesh is s.mesh


def test_no_barrel_charge_at_a_plane_without_antipad():
    """A via that passes a plane without a given antipad (hole of the barrel's own size): full-wave gives the same as before, not the
    capacitance of that hole (|S11| was 0.66 at 15 GHz)."""
    from test_antipad import plane_stack, transition

    a, b = (Solver(transition(None), plane_stack(), verbose=False, vias=v).sweep([15 * GHz], interp=None).renormalize(50)[0] for v in ("auto", "quasi-static"))
    assert abs(abs(a[0, 0]) - abs(b[0, 0])) < 0.04 and abs(np.angle(a[1, 0] / b[1, 0], deg=True)) < 2


def test_default_vias_fall_back_with_a_warning():
    """Shielding box: quasi-static vias, as drawn, with a warning; not when they are asked for."""
    lay = Layout()
    lay.add_rect(-1 * mm, -W / 2, 1 * mm, W / 2)
    lay.add_port("1", (-1 * mm, 0), "-x", W, 4 * mm)
    lay.add_via(0, 0, drill=0.3 * mm)
    st = Stackup([Dielectric(H, 3.66)] * 2, {"top": 1}, "pec")
    lay.add_box(-6 * mm, -3 * mm, 3 * mm, 3 * mm)
    m = lay.mesh(0.4 * mm)
    with pytest.warns(UserWarning, match="shielding box"):
        s = Solver(m, st, verbose=False)
    assert not s.vias_full and len(s.mesh.vias) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Solver(m, st, verbose=False, vias="quasi-static")
