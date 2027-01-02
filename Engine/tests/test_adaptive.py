"""Adaptive frequency sweep (adaptive.py) and port data smooth over frequency (portfit.py), decisions 46 and 47."""

import numpy as np
import pytest

from mom25d import GHz, Layout, Solver, Substrate, mm
from mom25d.adaptive import RationalFit, adaptive, clip_gain

SUB, W = Substrate(3.66, 0.254 * mm, 0.0005, 5.8e7), 0.55 * mm


def network(f, poles=((8.0, 0.08), (15.0, 0.05), (22.0, 0.3))):
    """Two-port made of resonators (f0, half width) in GHz and a short delay."""
    s = 1j * f
    H = sum(2 * w * s / (s**2 + 2 * w * s + f0**2) for f0, w in poles)
    return np.stack([1 - H, H * np.exp(-1j * f * 0.05)], 1)


@pytest.mark.parametrize("start", [5, 8, 11])
def test_finds_narrow_resonances(start):
    f = np.linspace(2, 30, 561)
    Y, asked = network(f), []

    def solve(new):
        asked.extend(new)
        return Y[asked]
    y, solved, err, ok = adaptive(f, solve, start)
    assert ok and err < 1e-3 and solved.sum() == len(asked) == len(set(asked)) < 40
    assert np.abs(y - Y).max() < 3e-3
    assert np.array_equal(y[solved], Y[solved])


def test_rational_fit_is_exact_for_a_rational_function():
    f = np.linspace(2, 30, 25)
    g = np.linspace(2, 30, 400)
    poles = ((9.0, 1.0), (20.0, 2.0))
    r = RationalFit(f, network(f, poles)[:, :1], 1e-9)
    assert np.abs(r(g) - network(g, poles)[:, :1]).max() < 1e-7


def test_limits():
    f = np.linspace(2, 30, 281)
    Y, asked = network(f), []

    def solve(new):
        asked.extend(new)
        return Y[asked]
    *_, ok = adaptive(f, solve, 5, max_points=8)
    assert not ok and len(asked) == 8


@pytest.fixture(scope="module")
def resonator():
    """Half-wave resonator (9.5 GHz) behind 0.1 mm gaps: nearly total reflection at the ports."""
    lay, g, L = Layout(), 0.1 * mm, 9 * mm
    lay.add_rect(-L / 2, -W / 2, L / 2, W / 2)
    for n, s, d in (("1", -1, "-x"), ("2", 1, "+x")):
        a, b = sorted((s * (L / 2 + g), s * (L / 2 + g + 4 * mm)))
        lay.add_rect(a, -W / 2, b, W / 2)
        lay.add_port(n, (s * (L / 2 + g + 4 * mm), 0), d, W, 6 * mm)
    return lay.mesh(0.5 * mm, 0.12 * mm, kind="tri")


def test_smooth_ports_and_adaptive_sweep(resonator, tmp_path):
    f = np.linspace(5, 12, 71) * GHz
    s = Solver(resonator, SUB, verbose=False, method="dense")
    raw = s.sweep(f, interp=None)
    full = s.smooth_ports(raw)
    # the single-frequency fit fails near 6.4 GHz, where the feeds' standing waves are all alike
    assert np.ptp(raw.eeff[:, 0]) > 0.3 and np.linalg.norm(raw.S, 2, axis=(1, 2)).max() > 1.005
    assert np.ptp(full.eeff[:, 0]) < 0.05 and np.linalg.norm(full.S, 2, axis=(1, 2)).max() < 1.001
    ck = str(tmp_path / "sweep.ck")
    r = s.sweep(f, adaptive=True, checkpoint=ck, keep_currents=True)
    assert r.solved.sum() < 25 and r.error < 1e-3
    assert np.abs(r.S - full.S).max() < 0.02  # line data from fewer points; the resonance moves S steeply
    assert np.all(np.isfinite(r.z0)) and np.all(np.isfinite(r.renormalize(50)))
    i, j = np.nonzero(r.solved)[0][0], np.nonzero(~r.solved)[0][0]
    assert np.isfinite(r.matched_currents(i, 0)).all()
    with pytest.raises(ValueError, match="interpolated"):
        r.matched_currents(j, 0)
    s.solve_currents = None  # everything needed is in the checkpoint
    r2 = s.sweep(f[::-1], adaptive=True, checkpoint=ck)
    assert np.allclose(r2.S[::-1], r.S, atol=1e-9)


def test_checkpoint_without_port_data(resonator, tmp_path):
    """Files written before the raw port data were stored still save their frequencies."""
    ck, f = str(tmp_path / "old.npz"), np.array([5.0, 8.0]) * GHz
    r = Solver(resonator, SUB, verbose=False, method="dense").sweep(f, interp=None, checkpoint=ck)
    with np.load(ck) as z:
        old = {k: z[k] for k in ("key", "done", "S", "gam", "zl", "zr", "res", "waves")}
    np.savez(ck, **old)
    s = Solver(resonator, SUB, verbose=False, method="dense")
    s.solve_currents = None
    assert np.array_equal(s.sweep(f, interp=None, checkpoint=ck).S, r.S)


def test_interpolated_s_is_passive():
    """Open stub on a line, almost without loss: the fits over frequency must not show as a gain (issue #6: 1.0011 at 1 GHz)."""
    w = 1.137 * mm
    lay = Layout()
    lay.add_rect(-w / 2 - 2 * mm, -w / 2, w / 2 + 2 * mm, w / 2)
    lay.add_rect(-w / 2, w / 2, w / 2, w / 2 + 6.65 * mm)
    lay.add_port("P1", (-w / 2 - 2 * mm, 0), "-x", w, 15 * mm)
    lay.add_port("P2", (w / 2 + 2 * mm, 0), "+x", w, 15 * mm)
    solver = Solver(lay.mesh(0.4 * mm, edge_cell=0.1 * mm), Substrate(eps_r=3.55, h=0.508 * mm, tand=0.0027, sigma=5.8e7), verbose=False)
    f = np.linspace(1, 10, 91) * GHz
    r = solver.sweep(f, adaptive=True)
    assert r.solved.sum() < 40
    assert np.linalg.svd(r.renormalize(50), compute_uv=False).max() <= 1
    assert abs(r.S - solver.sweep(f).S).max() < 0.01  # the smoothed port data (decision 47), 0.005


def test_clip_gain():
    """A gain that the solutions do not have is cut off; if they have one themselves, e.g. of an amplifier, S stays as it is."""
    q = np.linalg.qr(np.random.default_rng(1).standard_normal((2, 2)))[0]
    S = np.array([q @ np.diag([g, 0.5]) for g in (0.99, 1.002, 0.9)]) + 0j
    clipped = clip_gain(S.copy(), 0.995, 1e-3)
    assert np.linalg.svd(clipped, compute_uv=False)[:, 0] == pytest.approx([0.99, 1, 0.9], abs=1e-8)
    assert np.array_equal(clipped[[0, 2]], S[[0, 2]])
    assert np.array_equal(clip_gain(S.copy(), 1.01, 1e-3), S)
