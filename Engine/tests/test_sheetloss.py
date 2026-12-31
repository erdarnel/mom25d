"""Copper loss of strips meshed as one sheet (decision 97), against a 2-D boundary-element solution of the thick strip over a plane
(perfect-conductor current, R = Rs Int J^2 / I^2 over strip and plane)."""
import numpy as np
import pytest

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, mm, sheetloss

SIG = 5.8e7


def _strip_r(W, H, t, f, edge, width_of_cells=0.15 * mm):
    """R / Rs [1/m] of the strip alone, from the attenuation; radiation and fit taken off with a run of (almost) no loss."""
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    for n, s in (("1", -1), ("2", 1)):
        lay.add_port(n, (s * 3 * mm, 0), "-x" if s < 0 else "+x", W, 10 * mm)
    m = lay.mesh(min(width_of_cells, W / 3), edge_cell=edge, kind="tri")
    r = []
    for sigma in (1e12, SIG):
        st = Stackup([Dielectric(H, 3.0, 0.0)], {"top": 1}, "air", sigma=sigma, t=t, ground_loss=False)
        s = Solver(m, st, verbose=False, tand_floor=0).sweep(np.asarray(f) * GHz, interp=None)
        r.append(s.gamma[:, 0].real * 2 * s.z0_line[:, 0].real)
    return (r[1] - r[0]) / np.sqrt(np.pi * np.asarray(f) * GHz * 4e-7 * np.pi / SIG)


@pytest.mark.parametrize("W, t, ref", [(0.3, 0.018, 2480), (1.0, 0.018, 836), (0.1, 0.01, 6959)])
def test_strip_loss_against_2d(W, t, ref):
    """0.1 mm of eps_r 3. Within 12 % of 2-D, and the same with half the edge cells: with all current on one face it was 50-80 %
    high and grew without limit."""
    r = _strip_r(W * mm, 0.1 * mm, t * mm, [5.0, 20.0], 0.04 * mm if W > 0.15 else 0.02 * mm)
    fine = _strip_r(W * mm, 0.1 * mm, t * mm, [5.0], 0.015 * mm if W > 0.15 else 0.01 * mm)
    assert np.all((r > 0.97 * ref) & (r < 1.12 * ref)), r
    assert fine[0] == pytest.approx(r[0], rel=0.03)


def test_stripline_loss_against_2d():
    """Strip half way between two planes (0.3 mm, 0.2 + 0.2 mm, 18 um): 2-D boundary elements with the closed-form Green's
    function of parallel plates give R / Rs 2359 1/m for the strip; the planes' share is not the strip's model."""
    W, t = 0.3 * mm, 0.018 * mm
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    for n, x in (("1", -1), ("2", 1)):
        lay.add_port(n, (x * 3 * mm, 0), "-x" if x < 0 else "+x", W, 8 * mm)
    m = lay.mesh(0.1 * mm, edge_cell=0.03 * mm, kind="tri")
    r = []
    for sigma in (1e12, SIG):
        st = Stackup([Dielectric(0.2 * mm, 3.0, 0.0), Dielectric(0.2 * mm + t, 3.0, 0.0)], {"top": 1}, "pec", sigma=sigma, t=t,
                     ground_loss=False)
        s = Solver(m, st, verbose=False, tand_floor=0).sweep([5 * GHz], interp=None)
        r.append(s.gamma[0, 0].real * 2 * s.z0_line[0, 0].real)
    ratio = (r[1] - r[0]) / np.sqrt(np.pi * 5e9 * 4e-7 * np.pi / SIG) / 2359
    assert 0.97 < ratio < 1.18, ratio


def test_low_frequency_is_the_dc_resistance():
    """Foil much thinner than the skin depth: the loss matrix gives a uniform current 1 / (sigma t W), whatever the two faces
    and edges. (S near DC holds this to some 40 % only.)"""
    W, t = 0.3 * mm, 2e-6
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    for n, x in (("1", -1), ("2", 1)):
        lay.add_port(n, (x * 3 * mm, 0), "-x" if x < 0 else "+x", W, 10 * mm)
    st = Stackup([Dielectric(0.1 * mm, 3.0, 0.0)], {"top": 1}, "air", sigma=SIG, t=t)
    s = Solver(lay.mesh(0.1 * mm, edge_cell=0.04 * mm, kind="tri"), st, verbose=False)
    zs, _ = s._zs(0.01 * GHz)
    m, gram = s.mesh, s.geometry().gram
    R = np.zeros((m.n_basis, m.n_basis), complex)
    np.add.at(R, gram[:2], sheetloss.gram_loss(zs, gram))
    d = m.nodes[m.edge_nodes[:, 1]] - m.nodes[m.edge_nodes[:, 0]]
    across = np.stack([d[:, 1], -d[:, 0]], 1) / m.edge_len[:, None]
    across *= np.sign((across * (m.centroid[m.tm] - m.centroid[m.tp])).sum(1))[:, None]  # from T+ to T-
    x = across[:, 0] / W  # RWG coefficients of 1 A along x
    assert (x @ R @ x).real == pytest.approx(np.ptp(m.nodes[:, 0]) / (SIG * t * W), rel=0.05)


def test_poisson_kernel_integral():
    """Over a rectangle against a midpoint sum; compiled and numpy."""
    from mom25d import _fast

    A = np.array([[-1.0, -0.2], [1, -0.2], [1, 0.2], [-1, 0.2]])
    B, s = np.roll(A, -1, 0), 0.3
    P = np.array([[0.0, 0.0], [0.3, 0.1], [1.5, 0.4], [0.0, 0.19]])
    x, y = 2 * (np.arange(800) + 0.5) / 800 - 1, 0.4 * (np.arange(200) + 0.5) / 200 - 0.2
    X, Y = np.meshgrid(x, y)
    ref = [(s / (2 * np.pi * ((X - p) ** 2 + (Y - q) ** 2 + s * s) ** 1.5)).sum() * 0.8 / X.size for p, q in P]
    assert sheetloss.poisson(P, np.full(4, s), A, B) == pytest.approx(ref, rel=1e-4)
    if _fast.ENABLED:
        _fast.ENABLED = False
        try:
            assert sheetloss.poisson(P, np.full(4, s), A, B) == pytest.approx(ref, rel=1e-4)
        finally:
            _fast.ENABLED = True


def test_solver_methods_agree_with_loss():
    """Dense, H-matrix and FFT solver put the same loss into the matrix."""
    pytest.importorskip("numba")
    lay = Layout()
    lay.add_rect(-2 * mm, -0.15 * mm, 2 * mm, 0.15 * mm)
    for n, s in (("1", -1), ("2", 1)):
        lay.add_port(n, (s * 2 * mm, 0), "-x" if s < 0 else "+x", 0.3 * mm, 5 * mm)
    m = lay.mesh(0.1 * mm, edge_cell=0.03 * mm, kind="tri")
    st = Stackup([Dielectric(0.1 * mm, 3.0, 0.002)], {"top": 1}, "air", sigma=SIG, t=18e-6)
    S = {k: Solver(m, st, verbose=False, method=k).sweep([10 * GHz], interp=None).S for k in ("dense", "hmatrix", "pfft")}
    assert np.abs(S["dense"] - S["hmatrix"]).max() < 5e-3 and np.abs(S["dense"] - S["pfft"]).max() < 1e-3


def test_both_planes_of_a_stripline_have_loss():
    """0.15 mm strip (18 um) 0.1 mm from one plane and 0.3 mm from the other, 2-D boundary elements: R / Rs of the planes 1082 + 83 1/m. The
    plane above had none, so upside down the loss came out far too low."""
    from mom25d.layered import make_greens

    W, t = 0.15 * mm, 0.018 * mm
    r_planes = {}
    for name, d in (("up", (0.1, 0.3)), ("down", (0.3, 0.1))):
        lay = Layout()
        lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
        for n, x in (("1", -1), ("2", 1)):
            lay.add_port(n, (x * 3 * mm, 0), "-x" if x < 0 else "+x", W, 8 * mm)
        m = lay.mesh(0.05 * mm, edge_cell=0.02 * mm, kind="tri")
        r = []
        for loss in (False, True):
            st = Stackup([Dielectric(q * mm, 3.0, 0.0) for q in d], {"top": 1}, "pec", sigma=SIG, t=t, ground_loss=loss)
            s = Solver(m, st, verbose=False, tand_floor=0).sweep([5 * GHz], interp=None)
            r.append(s.gamma[0, 0].real * 2 * s.z0_line[0, 0].real)
        r_planes[name] = (r[1] - r[0]) / np.sqrt(np.pi * 5e9 * 4e-7 * np.pi / SIG)
    assert r_planes["up"] == pytest.approx(r_planes["down"], rel=0.01)
    assert r_planes["up"] == pytest.approx(1165, rel=0.1)
    # a cover far away: the ground plane's own term
    near, far = (make_greens(5e9, Stackup([Dielectric(0.1 * mm, 3.0), Dielectric(20 * mm, 1.0)], {"top": 1}, top), 5 * mm) for top in ("air", "pec"))
    rho = np.array([0.0, 0.1, 0.5]) * mm
    assert far.plane_loss(0, 0, rho) == pytest.approx(near.plane_loss(0, 0, rho), rel=1e-2)
