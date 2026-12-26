"""Shielding box (box.py, Layout.add_box / add_box_port)."""

import numpy as np
import pytest

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, _fast, make_greens, mm
from mom25d.box import BoxedGreens
from mom25d.constants import C0
from mom25d.integrals import potential_integrals

pytestmark = pytest.mark.skipif(not _fast.ENABLED, reason="the box needs numba")


def test_box_table_equals_image_sum():
    """D(X, Y) is the sum of all other lateral images of the open kernel (lossy stack, so that sum converges)."""
    st = Stackup([Dielectric(0.3 * mm, 3.66, 0.25), Dielectric(0.3 * mm, 3.3, 0.25), Dielectric(0.4 * mm, 3.0, 0.25)],
                 {"m1": 1, "m2": 2}, "pec")
    a, b = 12 * mm, 9 * mm
    g = make_greens(29.25 * GHz, st, 0.16)
    B = BoxedGreens(g, (0, 0, a, b))
    q = np.arange(-4, 5)
    for i, j in ((1, 0), (0, 0)):
        p = g.pair(i, j)
        for X, Y in ((0.4 * mm, 0.3 * mm), (5 * mm, 2 * mm), (11.5 * mm, 8.7 * mm)):
            R = np.hypot(*np.meshgrid(X + 2 * a * q, Y + 2 * b * q))
            for n, k in enumerate((p.gA, p.gV, p.gW)):
                ref = k(R).sum() - k(np.array([np.hypot(X, Y)]))[0]
                assert abs(B.table(i, j)(X, Y)[n] - ref) < 2e-6 * abs(k(np.array([0.5 * mm]))[0])


def test_box_table_component_equals_full_table():
    """The compiled single component used for the port voltage is the numpy table, signs and shapes included."""
    st = Stackup([Dielectric(0.3 * mm, 3.66, 0.004), Dielectric(0.7 * mm, 1.0)], {"m1": 1}, "pec")
    T = BoxedGreens(make_greens(20 * GHz, st, 0.03), (0, 0, 12 * mm, 9 * mm)).table(0, 0)
    rng = np.random.default_rng(1)
    X, Y = rng.uniform(-13, 13, (5, 1, 40)) * mm, rng.uniform(-9.8, 9.8, (5, 7, 40)) * mm
    X[0, 0, :2] = 0.0
    full = T(X, Y)
    for c in range(3):
        one = T.component(X, Y, c)
        assert one.shape == (5, 7, 40)
        assert np.abs(one - full[..., c]).max() < 1e-13 * np.abs(full[..., c]).max()


def test_static_integrals_match_numpy():
    rng = np.random.default_rng(1)
    T = np.array([[0.0, 0.0], [1.0, 0.2], [0.3, 0.9]])
    r = rng.random((5, 2))
    for dz in (0.0, 0.3):
        I0, I1 = potential_integrals(T[None], r, dz)
        for k, p in enumerate(r):
            assert np.allclose(_fast._static(T, *p, dz), [I0[0, k], *I1[0, k]], rtol=1e-12, atol=1e-14)


def _abcd(S, z=50.0):
    Z = z * np.linalg.solve(np.eye(2) - S, np.eye(2) + S)
    return np.array([[Z[0, 0], np.linalg.det(Z)], [1, Z[1, 1]]]) / Z[1, 0]


def test_line_across_closed_box():
    """Strip from wall to wall in an air-filled box: a TEM line (rectangular coax). Two lengths remove the wall
    ports: phase constant k0; Z0 = 65.30 ohm from a 2-D finite-difference solution (6 x 2 mm shield, 2 mm strip)."""
    W, H, w = 6 * mm, 2 * mm, 2 * mm
    st = Stackup([Dielectric(H / 2, 1.0), Dielectric(H / 2, 1.0)], {"m": 1}, "pec")
    F = np.array([1.0, 6.0]) * GHz
    M = []
    for L in (10 * mm, 15 * mm):
        lay = Layout()
        lay.add_rect(0, W / 2 - w / 2, L, W / 2 + w / 2, layer="m")
        lay.add_box(0, 0, L, W)
        lay.add_box_port("1", (0, W / 2), w, "m")
        lay.add_box_port("2", (L, W / 2), w, "m")
        S = Solver(lay.mesh(0.5 * mm, 0.1 * mm), st, verbose=False).sweep(F).S
        assert np.allclose(np.sum(np.abs(S) ** 2, axis=1), 1, atol=1e-9)  # closed and lossless
        assert np.allclose(S, np.swapaxes(S, 1, 2), atol=1e-9)
        M.append([_abcd(s) for s in S])
    for f, A, B in zip(F, *M):
        k = 2 * np.pi * f / C0
        th = abs(np.angle(np.linalg.eigvals(B @ np.linalg.inv(A))[0]))
        assert th == pytest.approx(k * 5 * mm, rel=1e-3)
        assert (A[0, 1] / (1j * np.sin(k * 10 * mm))).real == pytest.approx(65.30, rel=0.01)


def test_cavity_resonances_seen_by_a_via_probe():
    """X11 of a small via probe in a closed air box goes through its poles at the TM_mn0 cavity frequencies."""
    a, b = 31.7 * mm, 10 * mm
    st = Stackup([Dielectric(0.5 * mm, 1.0), Dielectric(0.5 * mm, 1.0)], {"m": 1}, "pec")
    x, y = 7.3 * mm, 3.1 * mm
    lay = Layout()
    lay.add_rect(x - 0.2 * mm, y - 0.2 * mm, x + 0.2 * mm, y + 0.2 * mm, layer="m")
    lay.add_box(0, 0, a, b)
    lay.add_via(x, y, 0.15 * mm, 0.3 * mm, top="m", bottom="gnd")
    lay.add_via_port("P", 0)
    s = Solver(lay.mesh(0.1 * mm), st, verbose=False)
    for m, n in ((1, 1), (3, 1)):
        f0 = C0 / 2 * np.hypot(m / a, n / b)
        d = np.array([-1e-3, -5e-4, 5e-4, 1e-3])
        S = s.sweep(f0 * (1 + d)).S[:, 0, 0]
        assert np.allclose(np.abs(S), 1, atol=1e-3)
        X = (50 * (1 + S) / (1 - S)).imag
        # X = A + R / (d - p) with a common A: solve from three points, check the fourth
        from scipy.optimize import brentq

        h = lambda p: ((X[0] - X[1]) * (1 / (d[2] - p) - 1 / (d[3] - p))  # noqa: E731
                       - (X[2] - X[3]) * (1 / (d[0] - p) - 1 / (d[1] - p)))
        assert abs(brentq(h, -4e-4, 4e-4)) < 1e-4


def test_errors():
    st = Stackup([Dielectric(1 * mm, 1.0), Dielectric(1 * mm, 1.0)], {"m": 1}, "pec")
    lay = Layout().add_rect(0, 2 * mm, 5 * mm, 3 * mm, layer="m")
    with pytest.raises(ValueError, match="needs a box"):
        lay.add_box_port("1", (0, 2.5 * mm), 1 * mm, "m")
    lay.add_box(0, 0, 4 * mm, 5 * mm)
    with pytest.raises(ValueError, match="outside the shielding box"):
        lay.mesh(0.5 * mm)
    lay.add_box(0, 0, 10 * mm, 5 * mm)
    lay.add_box_port("1", (0, 2.5 * mm), 1 * mm, "m")
    with pytest.raises(NotImplementedError):
        Solver(lay.mesh(0.5 * mm), st, verbose=False, method="hmatrix")
    lay.add_box_port("2", (10 * mm, 2.5 * mm), 1 * mm, "m")
    with pytest.raises(ValueError, match="reaches the wall"):
        Solver(lay.mesh(0.5 * mm), st, verbose=False)


@pytest.mark.parametrize("kind", ["grid", "tri"])
def test_feed_ports_inside_a_box(kind):
    """An ordinary de-embedded feed line in a box much larger than its fields equals the open solution."""
    if kind == "tri":
        pytest.importorskip("triangle")
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)], {"top": 1})
    W, F = 0.5561 * mm, [10 * GHz]
    out = []
    for box in (False, True):
        lay = Layout()
        lay.add_rect(-2 * mm, -W / 2, 2 * mm, W / 2)
        lay.add_port("1", (-2 * mm, 0), "-x", W, 8 * mm)
        lay.add_port("2", (2 * mm, 0), "+x", W, 8 * mm)
        if box:
            lay.add_box(-13 * mm, -5 * mm, 13 * mm, 5 * mm)
        out.append(Solver(lay.mesh(0.4 * mm, 0.08 * mm, kind=kind), st, verbose=False).sweep(F))
    a, b = out
    assert b.z0_line[0, 0].real == pytest.approx(a.z0_line[0, 0].real, rel=5e-3)
    assert b.gamma[0, 0].imag == pytest.approx(a.gamma[0, 0].imag, rel=2e-3)
    assert abs(b.S[0, 1, 0] - a.S[0, 1, 0]) < 5e-3
