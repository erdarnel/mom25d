"""Vias that pass a plane inside one of its openings, and solvers at low frequency (decision 102).
pytest -q Engine/tests/test_via_through_opening.py"""
import numpy as np
import pytest
from shapely.geometry import box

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
