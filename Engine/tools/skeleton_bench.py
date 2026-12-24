"""Speed and accuracy of SkeletonSolver against the dense Solver on the same mesh.

    python Engine/tools/skeleton_bench.py [number of lines ...] [--dense LIMIT]

The structure is scalable: parallel lines of thick metal (3 um, four sheets) over a meshed ground plane on conducting
silicon, coupled through gaps of 4 um. Ports are at both ends of the outer lines. The dense Solver runs only up to
LIMIT unknowns (default 8000); it needs about 48 N^2 bytes. Both solvers take the number of threads from the
environment variable MOM25D_THREADS (the LU of the dense one from OPENBLAS_NUM_THREADS).
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np  # noqa: E402
from shapely import box  # noqa: E402

from mom25d import GHz  # noqa: E402
from mom25d.skeleton import Slab, Structure  # noqa: E402

um = 1e-6


def lines(n, length=300, width=6, gap=4):
    """n parallel lines, lengths in um."""
    chip = Structure([Slab(280 * um, 11.9, sigma=2.0), Slab(16 * um, 4.1), Slab(0.4 * um, 6.6)])
    chip.add_metal("ground", 281 * um, 0.5 * um, 2.3e7, ground=True)
    chip.add_metal("top", 291 * um, 3 * um, 3.0e7, sheets=4)
    y = (width + gap) * np.arange(n)
    chip.add_polygon("ground", box(-20 * um, -30 * um, (length + 20) * um, (y[-1] + width + 30) * um))
    for k in range(n):
        chip.add_polygon("top", box(0, y[k] * um, length * um, (y[k] + width) * um))
    for k in sorted({0, n - 1}):
        for side, x in (("a", 0), ("b", length)):
            line = np.array([[x, y[k]], [x, y[k] + width]]) * um
            chip.add_port(f"{k}{side}", "top", "ground", line=line)
    return chip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lines", type=int, nargs="*", default=[2, 6])
    parser.add_argument("--dense", type=int, default=8000, metavar="LIMIT", help="largest mesh for the dense Solver")
    options = parser.parse_args()
    freqs = np.linspace(1, 200, 200) * GHz
    small = lines(1, length=40)
    mesh = small.mesh(edge=2 * um)
    small.sweep(freqs[[0, -1]], mesh=mesh)  # compiles or loads the kernels of both solvers
    small.solve_dense(mesh, 100 * GHz)
    print("lines  RWG unknowns   mesh    one frequency   200 frequencies (solved)"
          "   dense, one frequency   largest |dS|")
    for n in options.lines:
        chip = lines(n)
        start = time.perf_counter()
        mesh = chip.mesh()
        meshed = time.perf_counter()
        result = chip.solver(mesh).sweep(freqs)
        swept = time.perf_counter()
        solver = chip.solver(mesh)
        solver.plan(freqs[0], freqs[-1])
        planned = time.perf_counter()
        S, _ = solver.solve(100 * GHz)
        solved = time.perf_counter()
        text = (f"{n:5d}  {mesh.n_basis:12d}  {meshed - start:4.1f} s  {solved - planned:12.2f} s"
                f"  {swept - meshed:15.1f} s ({result.solved.sum()})")
        if mesh.n_basis <= options.dense:
            start = time.perf_counter()
            reference = chip.solve_dense(mesh, 100 * GHz)
            text += f"  {time.perf_counter() - start:20.1f} s  {abs(S - reference).max():12.4f}"
        print(text, flush=True)


if __name__ == "__main__":
    main()
