# Changelog

## Unreleased

- **Shielding box: sweeps about 4 times faster** (decision 64). The voltage at the feed ports took three quarters of every frequency. Notch filter in a 28.8 x 22.4 mm box, N 757, 1-7 GHz, 301 points
  adaptive (10 solved): 52 -> 14 s, S the same to 1e-12.
- **Solved models are freed at once** (decision 63): scripts that solve several models one after the other (H-matrix, FFT, antipads, plane openings) no longer hold the finished ones. Five FFT models of
  N 7 000: peak 2.87 -> 1.42 GB. Code that uses a part on its own must keep the Solver: `Solver(...).apertures().blocks(f)` in one line now raises ReferenceError.
- **FFT solver: near couplings interpolated over frequency** (decision 62) in sweeps of 8 or more frequencies and in adaptive sweeps, checked at every frequency; S changes by less than 1e-4.
  N 18 130, 20-25 GHz, 11 frequencies, set-up included: 23.0 -> 18.5 s per frequency, 5.0 -> 5.3 GB; an interpolated frequency on its own 13.6 s. `NearInterp.TOL = 0` (`mom25d.nearinterp`) turns it off.
- **H-matrix and FFT solvers: faster sweeps** (decision 61). The preconditioner is kept between neighbouring frequencies while that saves time (`HOperator.REUSE = 1` turns it off); S changes by
  less than 1e-8. FFT, N 18 130: 26 -> 22 s per frequency, 53 -> 37 s with three jobs at once. H-matrix, N 3125: 6.0 -> 4.7 s, with two jobs at once 20 -> 5.5 s (small products now run on one BLAS thread).
- **Fixed: "GMRES did not converge (6 iterations ...)"** at single frequencies of a well-conditioned model (decision 61).
- **Results change: full-wave vias with thick copper** (decision 60). Models with `add_thickness` kept the old quasi-static vias (with a warning); now they get the same
  default vias as thin copper, in every solver. Two lines in one stitched pour, 35 um copper, 5-25 GHz: coupling within 1.7 dB of Palace; before it was 14-34 dB too high from 10 GHz up.
  The old result: `Solver(vias="quasi-static")`.
- **Results change: better shapes for the field in an antipad** (decision 59), every via with `antipad=`. The shapes used before converged slowly at the rim of the hole, which left too
  little inductance where a line meets its via, most of all for thin vias. |S11| (linear) before -> now (Palace), 20 GHz: caged via through 2 planes 0.233 -> 0.252 (0.253), with a
  0.1 mm via 0.323 -> 0.357 (0.370), 5 planes 0.078 -> 0.091 (0.094). Little change through a single plane and for 10 planes. Worse for a tight 0.8 mm opening: 0.015 -> 0.007 (0.029).
  8 rings and 20 shapes per opening (before 4 and 16). **Faster:** equal openings share their ring spectra, 1.3 / 1.7 / 2.4 times for 2 / 5 / 10 planes.
  The old result: `mom25d.mesh.FRILL_UNEVEN = (2, 2, 2)` and `FRILL_RINGS = 4` before meshing.
- **Results change: the field in an antipad may vary round the via** (decision 58). Before, a line running over the opening to its via saw solid plane, so
  the match came out too good and the delay too short, for short vias too. Every via with `antipad=` changes. Caged via through 2 planes, 10 GHz: S11 -41 -> -17.6 dB
  (Palace -16.3 dB). S21 phase against Palace, 2 / 5 / 10 planes, 10-30 GHz: 4-18 deg off -> within 1 deg with `split_barrels(4)` (default vias: 10 planes 3-4 deg ahead). |S11| is still up to about 0.07 (linear) off.
  16 more unknowns per opening. The old result: `mom25d.mesh.FRILL_UNEVEN = None` before meshing.
- **New: warning for overlapping and duplicate vias** (decision 57) when meshing, with their numbers and positions. The solver takes them as separate barrels: on a
  shunt via (0.3 mm) a second one 0.2 mm away changed |S21| from 0.117 to 0.335 (linear, 20 GHz), and one at the same position gave a singular matrix or
  a non-passive result. Before the mesher fix below, "tri" meshes with an edge cell mostly stopped with "overlapping triangles" for overlapping barrels. Results do not change.
- **Fixed: `kind="tri"` meshes with copper pieces that touch in points** (decision 56), e.g. a via pad that just touches the pour. The clearance they shut in was
  filled with triangles: with an edge cell the mesher stopped with "overlapping triangles near ..."; **without `edge_cell` the clearance became copper
  without an error**. Of random layouts made to provoke it about 2.5 % stopped with an error; now none of 7800.
- **Fixed: copper left out or a clearance filled without an error** in about 1 of 1000 of these layouts (a fault of the geometry library in offsetting shapes,
  now detected and worked around), and crashes of the triangulator where a clearance just touches a copper edge.
- New checks after meshing: "triangles outside the copper" and "copper left out". Meshes that were right before are unchanged, except for single nodes where
  copper touches in a point, and small differences (about 1 % in the number of triangles) with `size=`.
- **Results change: the voltage of gap ports, lumped parts and S-parameter blocks is spread over the gap by default** (decision 55), like the lumped port of
  a 3-D solver, instead of across a cut in the middle of the bridge (which adds capacitance). Against Palace, 5-30 GHz: 200 ohm in a 0.5 mm gap, rms S11 error
  0.10 -> 0.03 (linear); line end gaps of 0.1-0.5 mm 0.07-0.11 -> 0.04. A 0.1 mm gap on 0.127 mm laminate is about equal. The old result: `source="delta"` in
  `add_gap_port`, `add_lumped` and `add_sparams` (new there). Where no stretch of the bridge is free of other copper the cut is still used, with a warning.
- **Fixed: `add_gap_port(source="sheet")` with a bridge wider than its pads** gave wrong results (a 50 ohm part looked almost like a short: S21 0.996
  instead of 0.667 at 1 GHz). Only the stretch between the pads takes part now. Bridges as wide as their pads or narrower are unchanged.
- Board projects (`mom25d.rfpcb`): results now record the source of their gap ports; reference lines and sections solved with different ones are refused
  when de-embedding. After updating, delete the older `.npz` files of a project and rerun them together.
- **New: gap ports with the voltage spread over the gap** `add_gap_port(..., source="sheet")` (decision 54), like the lumped port of a 3-D solver. The delta
  gap (the default then, see above) adds about 20 fF per port on a 0.5 x 0.2 mm bridge. Two GCPW lines, 5-30 GHz: rms difference of S11 and S21 to openEMS and Palace
  0.12-0.15 -> 0.05-0.07 (linear; the two differ by 0.03-0.05 from each other). Coupling between the lines changes little.
- **Results change: full-wave vias are now the default** (decision 53), each barrel as 4 filaments, in every solver. Coupling between lines through stitched
  ground came out 15-30 dB too high before; now within about 2 dB of openEMS and Palace. Plain lines hardly change (eps_eff 0.2-0.4 % on a fenced GCPW).
  Vias that pass a plane without connecting to it, and via ports, stay one filament. Models with a shielding box or thick metal keep the old vias and
  give a warning. Slightly more unknowns. The old result: `Solver(vias="quasi-static")`. `vias="full"` still takes the barrels as the mesh has them.
- Fixed: `vias="full"` without `antipad=` for a via that passes a plane gave a far too large mismatch (|S11| 0.66 instead of 0.22 at 15 GHz).
- H-matrix solver with full-wave vias: fewer iterations at low frequency (0.5 GHz: 33 -> 8).
- **Full-wave vias in the FFT and H-matrix solvers** (decision 52): `Solver(vias="full")`, with `Mesh.split_barrels(4)`, works with every method and
  large models no longer have to use the default vias. Costs little: N 20 914 with 992 via pieces 28-45 s per frequency and 5.3 GB (default vias 24-33 s,
  4.7 GB). S equal to the dense solver to 4e-5 (up to N 12 529). `"auto"` now chooses the method for them as for other models (before: always dense).
  Results with `vias="full"` change by up to 2e-4 at 30 GHz (finer integration of the via field). The default changed later, see above.
- **FFT solver: uneven meshes** (decision 51). The grid no longer follows the longest cell edge, so boards with large cells in open copper need far
  less memory and time: N 20 170 with 8 mm cells ran out of memory at 30 GB, now 4.6 GB and 31-51 s per frequency (H-matrix 14.5 GB, 138-297 s);
  N 12 028 11.6 -> 2.7 GB. `"auto"` now takes the FFT for these as well. S changes by up to about 2e-4.
- **Faster set-up, all methods**: the 1/R integrals over triangles are compiled when numba is installed (4-8x faster; same numbers).
- **Fixed: the FFT solver stopped with an AssertionError on boards with copper on two levels** separated by a plane, or farther apart than about
  three times the longest cell edge. Since `"auto"` takes the FFT for large models, such boards above 7000 unknowns failed. No wrong results.
- **`Solver(method="auto")`, the default, now takes the FFT solver for large models** (decision 50): above 7000 unknowns or when a dense Z does not
  fit in memory, where it took the H-matrix. Up to 14x faster per frequency and usually less memory; S differs by up to about 2e-4.
  The H-matrix stays without numba and where too many couplings are near. Boxes: dense as before.
  To keep the old choice: `method="hmatrix"`.
- **New: adaptive frequency sweep** `sweep(freqs, adaptive=True)` (decision 46), any solver method: solves a few of the frequencies, fits a rational
  function through S and stops when it predicts new points to 1e-3 (or `adaptive=<error>`). Notch filter 12 of 191 points, coupled
  resonator 20 of 281, 4-port board 22 of 118, 60 mm line 56 of 157. `result.solved`, `result.error`; checkpoint and currents (at solved points) work.
- **New: differential and common-mode ports** for coupled feed pairs, `Solver(mesh, stack, pairs=[("1", "3"), ("2", "4")])` (decision 49): Z0 and gamma of
  both modes, mode S-parameters in `result.S`, `result.mixed_mode()`, single-ended S as before in `renormalize()` and Touchstone files.
  Until now closely coupled feeds gave wrong S without a warning other than the fit residual.
- **New: port data smooth over frequency** `sweep(freqs, smooth_ports=True)` (decision 47; always on in adaptive sweeps). Removes spikes
  in S where nearly all power is reflected: resonator at 6.4 GHz, |S11| 1.020 -> 0.997. An ordinary sweep is unchanged.
- **H-matrix and FFT solvers: all ports solved together** (block GMRES, decision 48). Board with N 28 100 and 8 ports at 3 / 10 / 30 GHz: solve
  23 / 25 / 71 s -> 17 / 11 / 26 s, iterations 13-17 / 13-17 / 44 -> 9-12 / 9-10 / 21. Same results.
- **Port voltages about 3x faster** on large models, all methods (distance-dependent integration): S changes by up to 2.5e-5 at 0.1 GHz,
  5e-6 at 30 GHz.
- Fixed: a checkpoint of a sweep with lumped `values=` was never recognised by a later process.
- **FFT solver: thick metal** (`Layout.add_thickness` with `Solver(method="pfft")`, decision 45). Thick microstrip, S against dense: 3e-5 at
  0.1 GHz, 1e-6 at 8 GHz.

- **New (opt-in): FFT solver for large sparse layouts** (`pfft.py`, `Solver(method="pfft")`, decision 43). Far couplings on a regular
  grid by FFT, near ones exact. Generated board (N 28 100, 8 ports) at 3 / 10 / 30 GHz: 114 / 89 / 178 s and 6.8 GB, the H-matrix
  838 / 382 / 833 s and 17.9 GB; S equal to 7e-5. Needs numba; no box.
- **H-matrix solver: new preconditioner** (decision 43), hundreds of GMRES iterations at low frequency become about ten. Two GCPW lines
  (N 7613) at 3 GHz: 179 -> 7-9; at 30 GHz 12 -> 22. The operator is unchanged.
- **Fix: via-to-trace coupling integrated in both directions** (decision 44), dense and H-matrix. A via loop kept a small false charge,
  amplified at low frequency. **Results of models with vias change slightly**: |dS| 3e-4 at 9 GHz, 1.4e-3 at 1 GHz, 1.5e-2 at 0.1 GHz
  on a two-level via transition.

- **Fix: ports on a line below its reference plane** (decision 42), e.g. on the bottom side of a board. The line voltage went
  to the plane below even when the line runs against the one above: Z0 fell from 52 to 38 ohm over 5-30 GHz and S21 of a plain
  line was up to 1.2 dB off. **Results change for ports on lines nearer the plane above them.**

- **New (opt-in): full-wave vias** (decision 41). `Solver(vias="full")`: vertical currents with the exact layered
  kernels (coupling to the traces, waves, barrel charge); `Mesh.split_barrels(4)`: four filaments per barrel, so the
  current may differ round it. Use both together. Shunt via under a through line, eps_r 3.66: the inductance
  falls with frequency and lies between two openEMS meshes at 3.75-12.75 GHz, where the default rises (16-35 % too high at
  12.75 GHz). No box or
  thick metal. Vias through antipads: all filaments of a barrel share its frill, and the barrel charge between planes is
  included. The default is unchanged.

- **Fix: vias with any dielectric loss** (decision 40; in every version since 0.1.0). With tan d > 0 in the layer next to
  a via's copper end, the sum of the currents of all vias ending on that copper level was forced to zero: a single
  grounding via, signal via or via port became an open circuit (shunt via at 5 GHz: S21 -0.02 dB instead of -30.8 dB).
  Many vias that carry current both ways (a stitched GCPW line with feed ports) are unaffected; gap ports on stitched pads
  moved by up to 9 dB in S11. **Results change for lossy models with vias: rerun those with single vias or internal ports.** It also
  explains why internal ports depended on tan d being exactly 0 (decision 35); `tand_floor` is no longer needed for that.

- **New: shielding box** (`box.py`, `Layout.add_box`, `Layout.add_box_port`, opt-in, decision 39): PEC side walls
  through the whole stack, copper connected to a wall where it reaches it, delta-gap ports at the walls. Dense solver
  only. The 3-D model page draws the box. Tests `test_box.py`; model `Models/boxed_filter`.

- **New: `mom25d.sparcheck`** — checks of S-parameter data before a cascade or EM model: passivity, reciprocity,
  amplifier stability, sampling, bulk delay, per-term causality test, vector-fitted rational model (scikit-rf,
  optional extra `vf`) with model passivity, `--enforce` and `--spice`; JSON, Markdown and a dark-mode page.
  Docs `Engine/docs/sparcheck.md`; tests `test_sparcheck.py`.

- New: `add_aperture(..., size=)` graded opening meshes; graded meshes checked: max |dS| 0.003 vs uniform on a line section.

- **New: `mom25d.oscillation`** — oscillation risk screen for PCBs with RF gain stages: chains traced along the
  copper centre lines (ODB++) or given as points, signal level from line loss and part gains (tables, S2P,
  states, temperature coefficients), loop gain for line-line, via-radiation and plane-cavity couplings at every
  frequency / temperature corner; JSON, Markdown and a self-contained viewer (`templates/oscillation.html`).
  Docs `Engine/docs/oscillation.md`; tests `test_oscillation.py`.

- Fix: coincident vias in a closed plane-to-plane section (e.g. a DXF via on a GCPW feed's fence via) divided by
  zero in `via_impedance`'s TM_n sum; such pairs now count as one barrel (distance = drill radius).

## 0.2.0 — 2026-10-15

**Results change for existing `kind="tri"` models** (see the first item): re-mesh and expect more unknowns at the
same `max_cell` and slightly different S. Pin 0.1.0 to reproduce older numbers.

- **Fix: triangle meshes now honour `max_cell` in their interiors** (decision 37). The interior area bound was passed
  to Triangle in exponent notation, which it does not parse, so interiors were bounded only by the angle limit
  (pours and plane openings had 1-3 mm² triangles at max_cell 0.15-0.2 mm). Plane-opening fields under narrow lines
  were not resolved at all.
- **Fix: vias through a plane opening** (decision 36): a via that passes a plane inside one of its apertures is no
  longer treated as a via between solid plates (that added a fake radial-wave loss); one quasi-static piece over its
  span. `Mesh.via_open_crossings()`.
- **New: graded interior meshes** (decision 38): `layout.mesh(..., kind="tri", size=f)` with a cell-size field, e.g.
  `trimesh.graded_size(signal_copper, fine_cell, max_cell, slope)` — fine near the lines, coarse in the far pour.
  A 16-port board model: 59 836 -> 33 261 unknowns. Opt-in.
- **New: `leakage.py`** — power each via launches into closed plane pairs (per via, total, pattern, voltage map) and a
  self-contained map page; vias through openings are left out.
- **New: `mom25d.rfpcb`** — config-driven RF PCB cascade workflow (DXF -> circuit, de-embedded line sections, merged
  groups, complete H-matrix model, viewers, simulation-manager submission); docs `Engine/docs/rfpcb.md`.
- **New: `Solver(tand_floor=)`** opt-in floor for exactly lossless dielectrics with internal ports (decision 35);
  plane apertures drawn in `view3d`.
- **Docs: `LIMITATIONS.md` and `ASSUMPTIONS.md`** — what fails / what every result assumes; read before modelling.
- Tests: `test_regressions_mesh_planes.py` (area bound, graded mesh, gap ports over a plane opening; full-opening
  equivalence as an expected failure until fixed), `test_rfpcb.py`, cavity-leakage test in `test_planes.py`.

## 0.1.0 — 2026-10-13

First public version.
