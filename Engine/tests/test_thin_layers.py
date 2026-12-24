"""Layered kernels of stacks a few micrometres thick (chips): thin layers and low frequencies."""

import numpy as np

from mom25d import Dielectric, GHz, Stackup
from mom25d.layered import LayeredGreens

um = 1e-6


def test_thin_layer_far_apart_levels():
    """A thin layer of the same material changes nothing. exp(K dz) used to overflow here (nan)."""
    rho = np.array([1.0, 5.0, 40.0, 200.0]) * um
    out = []
    for layers, top in (([5.0, 0.25, 14.75], 3), ([5.0, 15.0], 2)):
        st = Stackup([Dielectric(h * um, 4.1) for h in layers], {"low": 1, "high": top})
        pair = LayeredGreens(20 * GHz, st, rho_max=250 * um, levels=["low", "high"]).pair(0, 1)
        out.append([pair.gA(rho), pair.gV(rho)])
    assert np.allclose(out[0], out[1], rtol=1e-3)


def test_low_frequency_sampling():
    """The table of a thin stack at 1 GHz takes few wavenumbers and gives the kernel of an electrically small slab."""
    st = Stackup([Dielectric(14 * um, 4.1)])
    greens = LayeredGreens(1 * GHz, st, rho_max=600 * um)
    assert greens._kr_r.size < 50_000
    pair, rho = greens.pair(0, 0), np.array([5.0, 50.0, 500.0]) * um
    image = 1 / (4 * np.pi) * (1 / rho - 1 / np.hypot(rho, 28 * um))
    assert np.allclose(pair.gA(rho), image, rtol=2e-3)
