# Changelog

## Unreleased

- **New: `mom25d.skeleton`**, a fast direct solver for chip passives (decision 56). `Structure` describes a chip (dielectrics with conductivity, metals
  of finite thickness as several sheets, via fields, ports between two metals or across a gap within one) and meshes it with quadrilaterals.
  `SkeletonSolver` solves it by recursive skeletonization with a third-order correction from the residual of the full matrix, and sweeps
  adaptively with an error estimate. It also takes a `Layout` with via ports. 32 parallel lines of thick metal over a meshed ground (22 161 unknowns) on
  6 cores: 2.0 s per frequency (dense 258 s), 26 s for a sweep of 200 frequencies; S within 0.004 of the dense solver at 100 GHz, closer on finer
  meshes. Vias are quasi-static, a warning tells when they are too long for that.
  Extra `chip` (numba, shapely). Docs `Engine/docs/skeleton.md`, benchmark `Engine/tools/skeleton_bench.py`, example `Models/onchip_inductor`; tests
  `test_skeleton.py`.
- **Fix: full-wave vias in stacks below 0.5 mm whose heights are no multiple of 1 pm** (10/3 um, for example). The spans of the via pieces were
  rounded to 1 pm and then looked for among the interfaces with a tolerance of 1e-9 of the height of the stack. Where that failed, the via lost its
  current in the layer: line of four sheets joined by vias, 9.5 um above ground, S wrong by 0.26 at 100 GHz. Test: `test_interfaces_at_any_height`.
- **New: `Stackup(bottom="air")`**, no ground plane below the stack (decision 55). The ground is then a meshed metal level like any other, as on a
  chip with its ground plane in a lower metal. All solver methods, full-wave vias and thick metal. What needs the level "gnd" (feed-line ports,
  vias to it, field maps, a shielding box) raises an error. Tests: `test_open_bottom.py`.
- `Layout.add_via_port`: the via may also end on a metal level (port between two metals), not only on the ground plane.
- **Fix: `LayeredGreens` stopped with "`y` must contain only finite values"** for two metal levels far apart in a stack with a thin layer
  (0.25-um layer, levels more than 11.8 um apart): exp(K dz) overflowed while the closed-form coefficient was read off.
- Leaner tables of thin stacks at low frequencies: 62 000 wavenumbers for a 14-um stack with a 0.5-um layer, before 755 000 at 10 GHz (30 s) and ten
  times as many at 1 GHz. Same kernels to 1e-9. Tests of both: `test_thin_layers.py`.
- **New: gap ports with the voltage spread over the gap** `add_gap_port(..., source="sheet")` (decision 54), like the lumped port of a 3-D solver. The delta
  gap (still the default) adds about 20 fF per port on a 0.5 x 0.2 mm bridge. Two GCPW lines, 5-30 GHz: rms difference of S11 and S21 to openEMS and Palace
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
