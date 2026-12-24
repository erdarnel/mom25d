"""Inductance and quality factor of the spiral inductor from 0.1 GHz to 60 GHz."""

import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(here, "..", "geometry"), os.path.join(here, "..", "..", "..", "Engine")]
RESULTS = os.path.join(here, "..", "results")

from mom25d import GHz  # noqa: E402
from onchip_inductor import structure, um  # noqa: E402

start = time.perf_counter()
coil = structure()
mesh = coil.mesh(edge=2 * um, cell=6 * um)
freqs = np.linspace(0.1, 60, 600) * GHz
result = coil.sweep(freqs, mesh=mesh)
print(f"{len(mesh.tris)} triangles in {mesh.cell.max() + 1} cells, {result.solved.sum()} frequencies solved, "
      f"estimated error {result.error:.1e}, {time.perf_counter() - start:.1f} s")
result.write_touchstone(os.path.join(RESULTS, "onchip_inductor.s1p"))

S = result.S[:, 0, 0]
Z = result.z0[0, 0] * (1 + S) / (1 - S)
inductance = Z.imag / (2 * np.pi * freqs)
quality = Z.imag / Z.real
k = np.argmax(quality)
print(f"L(1 GHz) = {np.interp(1 * GHz, freqs, inductance) * 1e9:.3f} nH, "
      f"R(0.1 GHz) = {Z.real[0]:.2f} ohm, largest Q {quality[k]:.1f} at {freqs[k] / GHz:.1f} GHz")

fig, ax = plt.subplots(1, 3, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1, 1.2, 1.2]))
top = mesh.tri_layer == mesh.layer_names.index("TOP.3")
ax[0].triplot(*(mesh.nodes.T / um), mesh.tris[top], lw=0.5, color="C0")
ax[0].set(aspect="equal", xlabel="x [um]", ylabel="y [um]", title="uppermost sheet of TOP")
ax[1].plot(freqs / GHz, inductance * 1e9)
ax[1].set(xlabel="frequency [GHz]", ylabel="L [nH]", ylim=(0, None), title="inductance")
ax[2].plot(freqs / GHz, quality)
ax[2].set(xlabel="frequency [GHz]", ylabel="Q", ylim=(0, None), title="quality factor")
for a in ax[1:]:
    a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "onchip_inductor.png"), dpi=130)
print("saved onchip_inductor.png / onchip_inductor.s1p")
