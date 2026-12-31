# mom25d.skeleton — fast direct solver for chip passives

Inductors, transformers, couplers, baluns and matching networks of a chip in
seconds instead of minutes to hours. Two classes do the work:

- `Structure` takes the dielectrics, the metals with their thickness, the via
  layers, the polygons and the ports, and makes one mesh of them.
- `SkeletonSolver` computes S-parameters on that mesh, or on the mesh of an
  ordinary `Layout` with via ports.

The physics are those of `mom25d.Solver(vias="quasi-static")`: the same
mixed-potential integral equation with the same layered Green's functions. Only
the way to the S-parameters is different.

Needs the extra `chip` (`pip install -e '.[chip]'`): numba and shapely. The
first run compiles for one to four minutes; the result is kept on disk.

## Which solver for what

| | `mom25d.Solver` | `SkeletonSolver` |
|---|---|---|
| feed-line ports with de-embedding, gap ports, lumped elements | yes | no |
| inner planes with antipads or openings, `add_thickness` | yes | no |
| shielding box | yes | no |
| full-wave vias | yes | no, see "Limits" |
| current and field maps | yes | no |
| via ports, ports between two metals | yes | yes |
| ports across a gap in one metal (coils), via resistance | no | yes |
| metals of finite thickness as several sheets | by hand | `Structure` |
| method | dense matrix, or FFT / H-matrix with GMRES | direct, about N^1.4 in time and N in memory |

## Describing a chip

```python
import numpy as np
from shapely import box
from mom25d import GHz
from mom25d.skeleton import Slab, Structure

um = 1e-6
chip = Structure([Slab(280*um, 11.9, sigma=2.0),   # silicon, 2 S/m
                  Slab(16*um, 4.1),                # oxide
                  Slab(0.4*um, 6.6)])              # passivation, air above
chip.add_metal("M1",  z=281*um, t=0.5*um, sigma=2.3e7, ground=True)
chip.add_metal("TOP", z=291*um, t=3*um,   sigma=3.0e7, sheets=4)
chip.add_polygon("M1",  box(-20*um, -40*um, 220*um, 40*um))
chip.add_polygon("TOP", box(0, -4*um, 200*um, 4*um))
for name, x in (("P1", 0), ("P2", 200*um)):
    chip.add_port(name, "TOP", "M1", line=((x, -4*um), (x, 4*um)))

result = chip.sweep(np.linspace(1, 200, 400) * GHz, accuracy=1e-3)
result.write_touchstone("line.s2p")
print(result.error, result.reason, result.solved.sum())
```

- **Heights** are measured from the lower face of the first slab, in metres,
  as everything else. A slab has a permittivity, a loss tangent and a
  conductivity.
- **Bottom.** `bottom="air"` (default): nothing below the first slab, the
  ground is one of the metals and is meshed. `bottom="gnd"`: ideal ground
  plane at height 0, named "gnd" in ports and via layers.
- **Metals.** What belongs together is one metal. Two metals must not touch or
  overlap in height. Gaps within a metal below 0.1 um are closed.
- **Sheets.** A thick metal becomes several sheets, see below: two by default,
  one for a ground plane. Take `sheets=4` for metals of 1 um to 4 um. The loss
  of lines 2 um to 12 um wide and 3 um thick is then within 15 % of that of the
  exact cross-section up to 100 GHz (7 % on average), the phase constant within
  2.5 % (from 40 GHz on 1 %). Six sheets are better only up to 10 GHz, see
  "Accuracy". One sheet is enough only for metals much thinner than their width
  and than the distance to the metal below; a warning says so otherwise.
- **Ground.** `ground=True` gives a metal fine cells only below the others.
  Use it for every plane that is hundreds of micrometres wide: without it, the
  mesher puts few points into such metal (and warns).
- **Via layers.** `add_via_layer("V", "M1", "TOP", sigma)` and polygons on it.
  Neighbouring vias on the same conductors are combined to a few wide barrels
  with the resistance of all of them.
- **Ports.** `line` is the end of a conductor. The port lies between the two
  metals there, over the whole width of the line, and no other metal may lie
  between them at that place. If another conductor lies close in front of the
  line, the port moves inwards by about 1 um. For a coil, `line` and
  `minus_line` are its two ends on the same metal. The same holds for a port
  between two conductors at the same height, such as a coplanar line.
- **Mesh.** `chip.mesh(edge, cell, largest, aspect)` and
  `chip.sweep(freqs, mesh=mesh)`. The default edge cell of 0.3 um is made for
  100 GHz and more. Coils below some 50 GHz need only `edge=2*um, cell=6*um`.
  A conductor wider than `cell` has two or more cells between its edge cells:
  the field of the other turns drives eddy currents in it, and with a single
  cell a coil of 12 um wide metal had 27 % too much loss. `mesh.plot(ax)` shows
  the mesh.

An ordinary layout works as well, if its ports are via ports:

```python
S, error = SkeletonSolver(layout.mesh(0.4*mm, kind="tri"), stackup).solve([5e9, 10e9])
```

## Accuracy

Three errors add up, and only the first two are controlled by the program:

1. *Solver*: the difference to the full matrix of the same cells. The
   tolerance `tol` of the tree has little influence because the result is
   corrected with the residual of the full matrix. `solve` returns an estimate
   per frequency, and `sweep` tightens `tol` where it exceeds `accuracy`.
2. *Interpolation* between the solved frequencies, also held below
   `accuracy`. `result.error` is the larger of both. It is an estimate, not a
   bound. In tests with narrow resonances the true error stayed at about
   `accuracy` or below, but was up to 30 times `result.error`. A weakly coupled
   resonance much narrower than the distance of the solved frequencies can be
   missed: the largest error on random networks with such a resonance (Q = 50)
   was 0.01 at `accuracy=1e-3`.
3. *Mesh and sheets*: how well the cells represent the structure. Halve the
   cells once per kind of structure and compare. For thick metal at small gaps
   this is the largest of the three. More sheets are no way to check the loss:
   with six it is within 9 % up to 10 GHz (2.5 % on average), but at 100 GHz
   that of a line 12 um wide is 32 % too high, whether its cells are up to 8 um
   or up to 5 um wide. The current of the inner sheets fades within a skin depth
   of the edge, and the cells do not grow gradually enough to follow it.

`chip.solve_dense(mesh, freqs)` runs `mom25d.Solver` on the same mesh. The two
differ by some 1e-3 because the fast solver uses quadrilaterals where the dense
one uses pairs of triangles. With `vias="full"` it shows what full-wave vias
change. If two metals, or a metal and the ideal ground, are
much closer to each other than the cells are long, the dense solver needs finer
cells: its quadrature misses the peak of the field there.

**Thin films.** Two metals closer than 0.5 um (`structure.FILM_GAP`) get the
same cells where they lie on top of each other: `mesh()` meshes the part that
both share once, with cells of the size `cell`, and the rest of each metal as
before. The capacitance of a film is the small difference of two large
potentials, and their errors cancel only if both plates have the same cells.
With cells of their own, a plate of 30 x 20 um over a film of 50 nm, on a plate
that is 5 um larger on every side, gave 0.20 pF on the default mesh, 0.59 pF
with `edge=1*um, cell=3*um` and 0.78 pF with cells of 1 um. With the same cells
it is 0.76 to 0.78 pF on all of these meshes. If the shared mesh cannot be
made, `mesh()` warns and the two metals keep cells of their own. A metal shares
its cells with one other metal only: a second film on the same metal is named
in a warning. From 0.5 um on, metals keep their own cells: where two conductors
overlap on a few micrometres at a distance of 0.5 to 1 um, C can still come out
too small on a coarse mesh.

## Speed

`python Engine/tools/skeleton_bench.py 2 8 32` compares both solvers on
parallel lines of thick metal over a meshed ground plane on silicon. On six
cores:

| Lines | Unknowns | Mesh | One frequency | 200 frequencies (solved) | the same on 72 cores | `Solver`, one frequency | Largest difference in S at 100 GHz |
|---|---|---|---|---|---|---|---|
| 2 | 1,671 | 0.1 s | 0.04 s | 0.7 s (12) | 1.0 s | 2.4 s | 0.002 |
| 8 | 5,907 | 0.5 s | 0.3 s | 3.8 s (12) | 3.0 s | 17 s | 0.003 |
| 32 | 22,161 | 1.5 s | 2.0 s | 26 s (14) | 14 s | 258 s | 0.004 |
| 128 | 86,537 | 6.4 s | 4.5 s (72 cores) | - | 50 s | - | - |

Unknowns are the edges that the dense solver uses on the same mesh. "One
frequency" is any but the first, after a plan that is made once per mesh (0.2 s,
1.1 s, 6.7 s, and 19 s on 72 cores); the sweeps contain everything. Measured on
two Xeon Platinum 8360Y (Ice Lake, 72 cores) at a fixed 2.4 GHz. In core
seconds, one frequency costs 0.14, 1.1, 7 and 40. `Solver` ran with
`method="dense"` and `vias="quasi-static"`. Its FFT method is no help here (57 s
for 8 lines): the sheets lie so close together that almost half of all couplings
are near ones. With the solver of 2026-12-29 on a laptop (8 threads) it is 19 s
against 0.32 s for 8 lines, and 312 s against 2.5 s for 32.

An inductor (`Models/onchip_inductor`) takes 4 s with two threads of a laptop
for 600 frequencies, about 10 of them solved.

## How it works

1. **Cells** (`quadmesh`, `ladders`, `groundmesh`, `delaunay`, `cells`). Conductors are
   divided across by rungs from edge to edge, with one narrow cell at each
   edge and long cells between. Two triangles form a quadrilateral whose
   charge is spread evenly, so the current through their common edge follows
   from the others and is no unknown. This saves about half of the unknowns.
   The integrals of 1 / R between close cells are done in closed form once per
   mesh, with extra points where two metals face each other across a thin film.
2. **Sheets** (`structure`). A thick metal is cut into laminae with a sheet for
   each, the outer ones on its faces. The sheets are wider than the metal by
   ln 2 / pi times their distance (the field leaks between them) and their
   laminae thinner by the same ratio. Small barrels join them every 5 um. Their
   current enters each sheet with its centre on the barrel axis (`chipmesh`),
   otherwise they would short-circuit 3 % of the inductance.
3. **Tables** (`tables`). The Green's functions between all metal levels are
   tabulated in 10 to 20 ms per frequency. Levels in the same material share
   one closed-form spectrum, so many sheets cost nothing extra. Where a
   reflecting interface is closer than a quarter of the cells, up to four images
   are fitted to the Green's function and integrated in closed form as well.
4. **Elimination** (`tree`, `kernels`, `linalg`). Unknowns are branch currents,
   potentials and charges; the matrix is complex symmetric. A binary tree
   divides the cells. In each box the unknowns that act on the distant outside
   only through a few combinations are eliminated (recursive skeletonization).
   The choice is made once per mesh. A new frequency only fills and eliminates
   the boxes, in single precision and on all threads.
5. **Correction** (`correction`, `nearpairs`). The tree solves a slightly
   different matrix. One pass over all pairs of cells gives the residual of the
   full matrix, without storing it. With the symmetry of the problem this
   residual yields a correction of third order in the error of the tree, a
   Pade limit of the series, and the error estimate.
6. **Sweep** (`sweep`). A rational interpolation of the whole S-matrix
   (Loewner matrices) picks the next frequency where a family of interpolants
   disagrees most, and checks the result at further frequencies before it
   stops. Typical are 10 to 17 solved frequencies. Several are solved at the
   same time, each on a few threads (`threads` keeps BLAS from adding its own).

Structures larger than a chip are computed at a reduced scale and a
correspondingly higher frequency, so that the compiled kernels always see cells
of a few micrometres.

## Limits

- What the table at the top says is missing.
- On a `Layout`, the copper loss is that of one face of each sheet. `Solver` has
  both faces and the edges since decision 97 (strips: much less loss), so with
  `sigma` the two differ; `Solver.SHEET_LOSS = False` compares like with like.
  `Structure` is not concerned.
- One loss value per metal and frequency: no roughness, no etch bias, no
  temperature. Metals with a slope or a conformal passivation are not modelled.
- Sheets are fitted to conductors with a rectangular cross-section. For a pair
  of lines at a gap smaller than the metal thickness, the capacitance may be
  off by several per cent, and so may the inductance at low frequencies (9 %
  for two lines 2 um wide, 3 um thick and 2 um apart at 1 GHz).
- Capacitors with a film much thinner than their cells and a small margin of the
  larger plate need a finer mesh, see "Accuracy".
- Vias are quasi-static filaments, as with `Solver(vias="quasi-static")`. On a
  chip that is mostly enough: for two coupled lines of `skeleton_bench.py`,
  300 um long and 9.5 um above their ground plane, full-wave vias change S by
  0.001, 0.004 and 0.011 at 20 GHz, 100 GHz and 200 GHz. On boards it is not
  (decision 53 in `CLAUDE.md`): coupling through stitched ground comes out too
  high. A warning tells when a via is longer than 0.1 rad (12 um of oxide at
  200 GHz).
- Vias between two planes or under a metal cover launch a wave between the two.
  It is missing here. For a lid 300 um above a chip that changes nothing
  (0.001 in S at 150 GHz), for a line between two planes of a board it does
  (0.34 at 60 GHz with vias of 100 um). A warning tells how many ohms are left
  out.
- The current in wide via fields is spread over a few barrels.
- Layers thinner than about 20 nm, or a metal closer than that to an interface:
  the tables get slow and less accurate. A warning says so.
- `solve` below 1 MHz has only been tested on small structures.
- Two runs are bit-identical only if the kernels come from the cache. The run
  that compiles them rounds differently (1e-6 in Y).
