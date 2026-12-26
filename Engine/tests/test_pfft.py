"""Pre-corrected FFT operator (pfft.py) and the charge-consistent preconditioner (hmatrix.py), decision 43."""

import numpy as np
import pytest
from test_fast import W, transition
from test_hmatrix import gcpw

from mom25d import Dielectric, Layout, Solver, Stackup, Substrate, _fast, mm
from mom25d.hmatrix import HOperator
from mom25d.nearinterp import NearInterp

pytestmark = pytest.mark.skipif(not _fast.ENABLED, reason="the FFT operator needs numba")
SUB = Substrate(3.66, 0.254 * mm, 0.0037, 5.8e7)


def test_loop_currents_carry_no_charge():
    """Z x of a loop current (no charge on any triangle) must scale with frequency, not blow up as 1 / f."""
    from scipy.linalg import null_space

    m = gcpw(2 * mm)
    s = Solver(m, SUB, verbose=False, method="pfft")
    s.solve_currents(1e9)
    op = s._hop
    N = null_space(op.div[:, :400].toarray())[:, 0]  # RWG only
    x = np.r_[N, np.zeros(op.N - 400)].astype(complex)
    assert np.abs(op.div @ x[:op.div.shape[1]]).max() < 1e-9 * np.abs(op.div).max()
    y = []
    for f in (1e8, 1e9):
        op.assemble(s.greens(f), 0.0)
        y.append(np.linalg.norm(op.matvec(x)))
    assert y[1] / y[0] == pytest.approx(10, rel=0.02)


@pytest.mark.parametrize("case", ["gcpw", "two levels"])
def test_s_matches_dense(case):
    m, st = (gcpw(), SUB) if case == "gcpw" else transition()
    f = np.array([1e9, 9e9, 30e9])
    a = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    b = Solver(m, st, verbose=False, method="pfft").sweep(f).S
    assert np.abs(a - b).max() < 3e-4


def test_without_vias():
    """No via unknowns: a plain line, S of the H-matrix and FFT solvers against dense."""
    lay = Layout()
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2)
    lay.add_port("1", (-3 * mm, 0), "-x", W, 6 * mm)
    lay.add_port("2", (3 * mm, 0), "+x", W, 6 * mm)
    m = lay.mesh(0.4 * mm, 0.08 * mm, kind="tri")
    a, b, c = (Solver(m, SUB, verbose=False, method=k).sweep([5e9], interp=None).S for k in ("dense", "hmatrix", "pfft"))
    assert np.abs(a - b).max() < 1e-4 and np.abs(a - c).max() < 1e-4


def test_antipad_and_planes():
    """Via through an antipad between two sections: frill rows and zero kernels between sections."""
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)] * 2, {"top": 2}, planes={"P": 1})
    lay = Layout()
    lay.add_plane("P")
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2, layer="top")
    lay.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="top", bottom="gnd", antipad=0.9 * mm)
    for n, x, d in (("1", -3 * mm, "-x"), ("2", 3 * mm, "+x")):
        lay.add_port(n, (x, 0), d, W, 5 * mm, layer="top")
    m = lay.mesh(0.4 * mm, 0.08 * mm, kind="tri")
    f = [10e9]
    a = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    b = Solver(m, st, verbose=False, method="pfft").sweep(f).S
    assert np.abs(a - b).max() < 1e-3


@pytest.mark.parametrize("t", [0.035, 0.1])
def test_thick_metal(t):
    """Side walls (decision 45): halves on two levels. At t = 0.1 mm the walls' vertical coupling reaches 4 mm, farther than the
    near pairs: grid values must not be taken out there."""
    from test_thick import _line

    from mom25d.pfft import PFFTOperator

    m, st = _line(t, "tri")
    st.sigma, st.t = 5.8e7, t * mm
    f = np.array([1e9, 8e9])
    a = Solver(m, st, verbose=False, method="dense").sweep(f, interp=None).S
    s = Solver(m, st, verbose=False, method="pfft")
    assert np.abs(a - s.sweep(f, interp=None).S).max() < 1e-4
    h, p, g = HOperator(s, verbose=False, tol=1e-8), PFFTOperator(s, verbose=False), s.greens(8e9)
    x = np.random.default_rng(1).standard_normal(m.n_unknowns) + 0j
    ya, yb = (op.assemble(g, *s._zs(8e9)).matvec(x) for op in (h, p))
    assert np.linalg.norm(ya - yb) < 3e-5 * np.linalg.norm(ya)
    assert np.linalg.norm((ya - yb)[m.wall]) < 3e-5 * np.linalg.norm(ya[m.wall])


def test_thick_gcpw_with_vias():
    """Thick copper on both sides of narrow gaps, ground vias."""
    lay, h, y1 = Layout(), 0.254 * mm, W / 2 + 1.2 * mm
    lay.add_rect(-mm, -W / 2, mm, W / 2)
    lay.add_port("P1", (-mm, 0), "-x", W, 5 * mm)
    lay.add_port("P2", (mm, 0), "+x", W, 5 * mm)
    lay.add_pour((-6 * mm, -y1, 6 * mm, y1), 0.2 * mm, via_pitch=mm, via_drill=0.3 * mm, via_pad=0.5 * mm)
    lay.add_thickness("top", "top_t")
    st = Stackup([Dielectric(h, 3.66, 0.0037), Dielectric(35e-6, 1.0)], {"top": 1, "top_t": 2}, sigma=5.8e7, t=35e-6)
    m = lay.mesh(0.3 * mm, 0.08 * mm, kind="tri")
    assert m.n_walls and m.n_vias
    a, b = (Solver(m, st, verbose=False, method=k).sweep([1e9, 20e9], interp=None).S for k in ("dense", "pfft"))
    assert np.abs(a - b).max() < 3e-4


def test_preconditioner_iterations_at_low_frequency():
    m = gcpw()
    s = Solver(m, SUB, verbose=False, method="hmatrix")
    s.solve_currents(0.5e9)
    assert HOperator.PREC_CHARGE and max(s._hop.stats["gmres_iterations"]) < 25


def test_gmres_goes_on_when_only_the_preconditioned_residual_dropped():
    """The true residual can still be near 1 when the preconditioned one has reached rtol: no stall (decision 61)."""
    from mom25d.blockgmres import block_gmres

    rng = np.random.default_rng(3)
    d = np.where(np.arange(200) < 100, 1.0, 1e6)
    E = np.eye(200) + 0.02 * rng.standard_normal((200, 200))
    B = np.where(d[:, None] == 1, rng.standard_normal((200, 2)), 0) + 0j
    first = block_gmres(lambda x: d[:, None] * x, B, lambda y: E @ (y / d[:, None]), maxiter=8)[1]
    X, res, _ = block_gmres(lambda x: d[:, None] * x, B, lambda y: E @ (y / d[:, None]))
    assert res.max() < 1e-6 and np.abs(X - B / d[:, None]).max() < 1e-6, first


@pytest.mark.parametrize("method", ["hmatrix", "pfft"])
def test_preconditioner_of_a_nearby_frequency(method, monkeypatch):
    """Kept over small steps (same S, more iterations at most), dropped for a large one, replaced when it fails."""
    m, st = transition()
    f = np.array([9e9, 9.5e9, 10e9, 20e9])

    def run(reuse, spoil=False):
        monkeypatch.setattr(HOperator, "REUSE", reuse)
        s, log = Solver(m, st, verbose=False, method=method), []
        solve = HOperator.solve

        def logged(op, *a, **k):
            if op._prec_old:
                op._pinfo["done"] = False
                if spoil:
                    op._prec = lambda y: y
            x = solve(op, *a, **k)
            op._pinfo["done"] = False  # it depends on run times
            log.append("kept" in op.stats["precond"])
            return x

        with monkeypatch.context() as c:
            c.setattr(HOperator, "solve", logged)
            return s.sweep(f, interp=None).S, log

    (a, la), (b, lb), (c, lc) = run(1.0), run(1.2), run(1.2, spoil=True)
    assert la == [False] * 4 and lb == [False, True, True, False] and lc == [False] * 4
    assert np.abs(a - b).max() < 1e-6 and np.abs(a - c).max() < 1e-6


@pytest.mark.parametrize("f0", [0.1e9, 5e9])
def test_near_couplings_interpolated_over_frequency(f0, monkeypatch):
    """Sweep, adaptive sweep and a second sweep: S as with exact fills, most frequencies without a fill (decision 62)."""
    m, st = transition()
    f = np.linspace(f0, f0 + 20e9, 10)

    def run(tol):
        monkeypatch.setattr(NearInterp, "TOL", tol)
        s = Solver(m, st, verbose=False, method="pfft")
        return s, s.sweep(f, adaptive=adaptive)

    adaptive = None
    (_, a), (s, b) = run(0), run(1e-4)
    fills, taken = s._hop.near_interp.count
    assert np.abs(a.S - b.S).max() < 1e-4
    assert 3 <= fills <= 8 and taken >= f.size - fills
    s.sweep(f[5:7])  # stored fills are used again
    assert s._hop.near_interp.count[0] == fills
    adaptive = 1e-3
    (_, a), (s, b) = run(0), run(1e-4)
    k = a.solved & b.solved
    assert np.abs(a.S - b.S)[k].max() < 2e-4 and s._hop.near_interp.count[1] > 0 and not s._adaptive


def test_near_couplings_are_filled_where_interpolation_fails(monkeypatch):
    """Too few fills over a wide band: noticed from the kernels, and filled."""
    m, st = transition()
    monkeypatch.setattr(NearInterp, "START", 10.0)
    s = Solver(m, st, verbose=False, method="pfft")
    f = np.linspace(1e9, 40e9, 8)
    b = s.sweep(f).S
    assert s._hop.near_interp.count[0] > 3
    monkeypatch.setattr(NearInterp, "TOL", 0)
    assert np.abs(b - Solver(m, st, verbose=False, method="pfft").sweep(f).S).max() < 1e-4


def test_no_memory_for_near_fills(monkeypatch):
    """Every frequency is filled once, and nothing is stored."""
    m, st = transition()
    monkeypatch.setattr(NearInterp, "MEMORY", 0.0)
    s = Solver(m, st, verbose=False, method="pfft")
    s.sweep(np.linspace(9e9, 11e9, 8))
    assert s._hop.near_interp.count == [8, 0] and not s._hop.near_interp.fills


def test_few_frequencies_store_nothing():
    m, st = transition()
    s = Solver(m, st, verbose=False, method="pfft")
    s.sweep([5e9, 6e9])
    assert not s._hop.near_interp.fills


@pytest.mark.parametrize("plane", [False, True])
def test_two_levels_apart(plane):
    """Copper on two levels that do not see each other's near field: farther apart than the near range (their charge coupling
    must stay on the grid), or on either side of a plane (exactly zero). Both ended in an AssertionError."""
    d = Dielectric(0.254 * mm, 3.66, 0.004)
    lay = Layout()
    if plane:
        st = Stackup([d] * 3, {"a": 1, "b": 3}, planes={"P": 2})
        lay.add_plane("P")
    else:
        st = Stackup([d, Dielectric(1.5 * mm, 3.66, 0.004)], {"a": 1, "b": 2})
    for n, y in (("a", 0), ("b", 0.3 * mm)):
        lay.add_rect(-2 * mm, y - W / 2, 2 * mm, y + W / 2, layer=n)
        for e, x, k in (("1", -2 * mm, "-x"), ("2", 2 * mm, "+x")):
            lay.add_port(n + e, (x, y), k, W, (6 if plane or n == "a" else 9) * mm, layer=n, margin=1.2 * mm)
    m = lay.mesh(0.25 * mm, 0.1 * mm, kind="tri")
    a, b = (Solver(m, st, verbose=False, method=k).sweep([1e9, 10e9], interp=None).S for k in ("dense", "pfft"))
    assert np.abs(a - b).max() < 3e-4
    assert (np.abs(a[:, 0, 2]).max() == 0) == plane


def test_uneven_mesh(monkeypatch):
    """Triangles many times larger than the grid cell are cut up for the grid (decision 51); it does not follow the longest edge."""
    from mom25d import pfft

    lay = Layout()
    lay.add_rect(-4 * mm, -W / 2, 4 * mm, W / 2)
    lay.add_rect(-4 * mm, W / 2 + 0.3 * mm, 4 * mm, 7 * mm)
    for n, x, d in (("1", -4 * mm, "-x"), ("2", 4 * mm, "+x")):
        lay.add_port(n, (x, 0), d, W, 5 * mm)
    m = lay.mesh(3 * mm, 0.1 * mm, kind="tri", size=lambda p: 0.2 * mm + 0.6 * np.maximum(0, p[:, 1] - W / 2 - 0.3 * mm))
    longest = pfft._extent(m, 1.0)[0].max()
    f = [1e9, 10e9, 25e9]
    a = Solver(m, SUB, verbose=False, method="dense").sweep(f, interp=None).S
    for cell in (None, longest / 8):
        if cell:
            monkeypatch.setattr(pfft, "cell_size", lambda mesh: cell)
        s = Solver(m, SUB, verbose=False, method="pfft")
        assert np.abs(a - s.sweep(f, interp=None).S).max() < 5e-4
        assert s._hop.cell < longest * 0.7
        assert s._hop.tsize.max() > 1.4 * s._hop.cell


def test_even_mesh_keeps_longest_edge():
    from mom25d import pfft

    lay = Layout()
    lay.add_rect(0, 0, 6 * mm, 4 * mm)
    m = lay.mesh(0.3 * mm, 0.3 * mm, kind="tri")
    d = pfft._extent(m, 1.0)[0]
    assert np.median(d) <= pfft.cell_size(m) <= d.max()
    assert 0 < pfft.near_share(m) <= 1


@pytest.mark.parametrize("d", [0.0, 0.1 * mm])
def test_compiled_potential_integrals(d):
    """The compiled 1/R integrals against the numpy ones, also at vertices, on edges and inside."""
    from mom25d import integrals

    V = gcpw(2 * mm).verts[:60]
    r = np.concatenate([V[:9].reshape(-1, 2), 0.5 * (V[:9, 0] + V[:9, 1]), V[:9].mean(1), V[-9:].mean(1)])
    for a, b in zip(integrals.potential_integrals(V, r, d), integrals._potential_integrals(V, r, d)):
        assert np.isfinite(a).all()
        assert np.abs(a - b).max() < 1e-12 * np.abs(b).max()
