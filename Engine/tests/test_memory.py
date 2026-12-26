"""A solved model goes as soon as the last reference to its Solver does, not at Python's next garbage collection (decision 63)."""

import gc
import weakref

import numpy as np
import pytest
from test_fast import W, transition

from mom25d import Dielectric, Layout, Solver, Stackup, _fast, mm


def antipad():
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)] * 2, {"top": 2}, planes={"P": 1})
    lay = Layout()
    lay.add_plane("P")
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2, layer="top")
    lay.add_via(0, 0, drill=0.3 * mm, pad=0.5 * mm, top="top", bottom="gnd", antipad=0.9 * mm)
    lay.add_port("1", (-3 * mm, 0), "-x", W, 6 * mm)
    lay.add_port("2", (3 * mm, 0), "+x", W, 6 * mm)
    return lay.mesh(0.5 * mm, 0.12 * mm, kind="tri"), st


def opening():
    box = pytest.importorskip("shapely.geometry").box
    st = Stackup([Dielectric(0.254 * mm, 3.66, 0.004)] * 2, {"top": 2}, planes={"P": 1})
    lay = Layout()
    lay.add_plane("P")
    lay.add_rect(-3 * mm, -W / 2, 3 * mm, W / 2, layer="top")
    lay.add_aperture("P", box(-0.3 * mm, -0.8 * mm, 0.3 * mm, 0.8 * mm))
    lay.add_port("1", (-3 * mm, 0), "-x", W, 6 * mm)
    lay.add_port("2", (3 * mm, 0), "+x", W, 6 * mm)
    return lay.mesh(0.5 * mm, 0.12 * mm, kind="tri"), st


@pytest.mark.parametrize("method", ["dense", "hmatrix", "pfft"])
@pytest.mark.parametrize("case", [transition, antipad, opening])
def test_solver_is_freed(case, method):
    if method == "pfft" and (not _fast.ENABLED or case is opening):
        pytest.skip("not for this solver")
    m, st = case()
    Solver(m, st, verbose=False, method=method).sweep([5e9], interp=None)  # numba's first compilation keeps some references
    gc.collect()
    gc.disable()
    try:
        s = Solver(m, st, verbose=False, method=method)
        r = s.sweep([5e9, 6e9], interp=None)
        refs = [weakref.ref(x) for x in (s, s._hop) if x is not None]
        del s
        assert [x() for x in refs] == [None] * len(refs) and np.isfinite(r.S).all()
    finally:
        gc.enable()


def test_part_without_its_solver():
    m, st = transition()
    s = Solver(m, st, verbose=False, method="hmatrix")
    s.solve_currents(5e9)
    op = s._hop
    assert op.solver is s
    del s
    with pytest.raises(ReferenceError, match="keep a reference"):
        op.solver
