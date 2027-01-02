# Changelog

## Unreleased

- **Fixed, results change: `mom25d.skeleton`, stacked thin films** (decision 114). A metal with one film above and one below it got the outline of only the larger neighbour: capacitance 0.28 to 0.49 instead of 0.91 pF (30 x 20 um, 24 nm). Now +1 to +5 % of eps A / h in all tried cases; side walls and fringing field belong to that.
- **Fixed: `mom25d.skeleton`, scatter of thin-film capacitances** (decision 114). `solve` did not act on its own error estimate; at films the result could be off by up to 36 % with an estimate of 0.04 or more. It now tightens its tolerance as `sweep` always did. On meshes with wide edge cells (1 um) single films came out
  up to 9 % low, in `sweep` as well.
- **Fixed, results change: `mom25d.skeleton`, thin films of high permittivity** (decision 117). Capacitance of films of 24 to 100 nm with eps_r 9 to 25 in eps_r 4.1 oxide was +8 to +60 % or senseless (40 nm, eps_r 9: +16 %; 24 nm, eps_r 12: -33 %). Now +0.4 to +5 % of eps A / h on the default mesh and on cells of 3 um; cells of 1 um: +2 to +4 % up to eps_r 12, +3 to +15 % for eps_r 25 (decision 118: the medium rule reaches 16 cells where two metals face each other closer than an eighth of a cell).
- **Added: `add_port(..., pitch=)` of `mom25d.skeleton`, and smaller port barrels** (issue #15, decision 119). A port along a narrow strip with a close neighbour no longer stops with `ValueError`: the barrels shrink until the metal added at the line fits, or the distance of the barrels is given with `pitch` [m].
- **Fixed, results change: `mom25d.skeleton`, conductors narrower than 1.3 um** (issue #14, decision 120). They had one cell across whatever `edge`; now the edge cells start at a width of 0.6 um. Two lines 1 um wide 0.24 um apart: 84 pF/m between them before, 143 pF/m with `edge=0.08 um` (reference 141); narrow lines have about four times as many unknowns.
- **More robust: `mom25d.skeleton`, thin films on cells of 1 um** (decision 122). The image fit of the Green's function table drops its farthest image when the fit is ill-conditioned, so that rounding-size differences between numpy / scipy versions no longer change the capacitance of a 24 nm film of eps_r 12 by a factor of 2.5 (CI on Python 3.13). Results differ by at most 0.1 percentage points from before in the 72 film cases tried.
- **Fixed: `sweep(adaptive=...)` of a passive structure could return a gain** of about 0.1 % at the ends of the band (issue #6, decision 115).
- **More exact, results change: vias that short a line or the end of a stub** (decision 116) get `wall=True` by default, 60 to 140 more unknowns each. Two boards with shorted stubs against Palace, largest |dS| (linear): 0.051 -> 0.016 and 0.064 -> 0.030. `wall=False` gives the former model.
- Tests: comparisons of farad and henry no longer pass by an absolute tolerance (issue #12). That, and the tests of thin films with any mesh, plates of any shape and two films on one metal, come from pull request #16 by volkermuehlhaus-claude.

## 0.3.1 — 2027-01-01

Corrections to 0.3.0. **Solve again** models of these kinds; 0.3.0 gives wrong S for them, in most cases without a warning:

- thick copper (`add_thickness`) above a plane opening, below about 5 GHz;
- vias that pass a plane inside an `add_aperture` opening, and vias beside an opening below about 3 GHz;
- `antipad=` with layers of about 0.1 mm;
- feed ports at low frequency in models with a plane opening;
- `method="hmatrix"` at low frequency or with lines on both sides of a plane;
- copper loss with a plane above the line;
- `mom25d.skeleton`: thin films (issue #12), conductors of one metal less than about its thickness apart (issues #13, #14).

Models with other vias change slightly (decisions 105, 107).

In detail:

- **Vias through openings of any shape** (decisions 102, 103): a via that passes a plane inside an `add_aperture` opening, alone or with others in one oblong opening, now agrees with Palace as one with `antipad=` does. Pair of vias through two planes with a shared oblong opening, |S11| (linear) at
  10 / 20 / 30 GHz: differential 0.086 / 0.139 / 0.131 (Palace 0.086 / 0.138 / 0.127, 0.3.0: 0.758 / 0.291 / 0.015), common 0.345 / 0.562 / 0.636 (0.338 / 0.543 / 0.623, 0.3.0: 0.612 / 0.417 / 0.688). The barrel is left out of the opening's mesh by itself, coarse openings do. Needs `kind="tri"`.
- **Changed slightly: stitching vias near plane openings** (decision 103): the charge on their barrels now acts on the opening.
- **Fixed, results change: vias that pass a plane inside an `add_aperture` opening** (decision 102). They were not coupled to the opening and acted like a capacitor in series: 8 mm line between two such vias, |S21| (linear) at 0.01 / 1 / 10 GHz 0.000 / 0.005 / 0.54 instead of 1.000 / 0.992 / 0.94. No warning told.
  An opening over a whole model now gives the model without the plane.
- **Fixed, results change: vias that end on meshed copper beside an opening, below about 3 GHz** (decision 102), e.g. the fence of a line in a stitched pour over a slot in the next plane. S of a 5 mm line jumped with frequency (|S11| / f 0.012 to 0.071 per GHz between 0.1 and 1 GHz, now 0.040 throughout), |S21| up to 1.0004.
- **Fixed: signal vias with small pads** (decision 105). A via through a plane whose pad is hardly wider than drill + 2 edge cells: S depended on how the triangles happened to lie, up to 0.02 (linear) at 25 GHz with `antipad=`, 0.05 in a meshed opening. Now below 1e-3.
- **More exact, results change slightly: all other vias on triangle meshes** (decision 107). The inductance of a shunt via was up to 20 % off with coarse cells, depending on the angle of the line; now independent of it and within 8 %, with the same number of unknowns.
- **Fixed, results change: `antipad=` with thin layers or several antipads** (decision 109). Their field was cut off at 15 layer heights. With layers of 0.1 mm S was off by 0.04 to 0.05 (linear) at 10 to 30 GHz; now within 0.004 of meshed openings on a 3.4 mm board. Boards with many antipads are faster: 38 of them, 22 374 unknowns, 404 -> 90 s per frequency.
- **Fixed: H-matrix solver with lines on both sides of a plane** (decision 110): part of the couplings was missing, S off by up to 0.006 (linear) without a warning. `method="auto"` takes the FFT solver in most such models, which was right.
- **Fixed, results change: thick copper (`add_thickness`) above a plane opening, below about 5 GHz** (decision 112). False resonances: |S11| (linear) of a 35 um line over a 3 mm slot 0.54 instead of 0.02 at 0.6 GHz and 0.082 instead of 0.074 at 2 GHz. From 5 GHz up the change is below 0.007.
- **Fixed: feed ports at low frequency in models with a plane opening** (decision 111). |S21| (linear) of an 8 mm line at 0.01 GHz 0.78 instead of 0.99, |S11| at 0.1 GHz 0.079 instead of 0.016. Openings next to the feeds still need feeds of about half a wavelength.
- **New: `add_via(..., wall=True)`** for vias whose inductance counts, such as the short at the end of a stub (decision 108): inductance within about 1 %, 60 to 140 more unknowns per via.
- **Fixed, loss results change: planes above a line** (decision 106), `top="pec"`, inner planes and the cover of a shielding box: they had no copper loss. A line 0.3 mm above one and 0.1 mm below another plane: loss of the planes now within 9 % of a 2-D solver.
- **More exact: sweeps of the dense solver** (decision 104). Between the frequencies it fills, S of small models with vias was off by 1e-3 to 5e-3 (linear), in one of 25 random boards 0.02; now below 3e-4. Two more fills in wide bands, about the same time. `interp=None` had and has no such error.
- **Fixed: two Solvers on one mesh with plane openings**, the first or second with `vias="quasi-static"`: the next one with full-wave vias gave wrong S without a warning (S21 0.05 instead of 1).
- **Faster with plane openings, FFT and H-matrix solver** (decision 102): at low frequency 4-10 instead of 100-500 GMRES steps, and the preconditioner 5-7 times faster where the openings have thousands of unknowns. 8273 unknowns, 2475 in the opening, 82 vias: 202 -> 29 s at 0.1 GHz, 48 -> 27 s at 20 GHz.
- **Fixed: `method="hmatrix"` at low frequency** (decision 102): S off by 0.007 / 0.09 / 0.96 (linear) at 1 / 0.1 / 0.01 GHz on an 8 mm line, without a warning. Now 0.0001 / 0.013 / 0.18, with a warning where the model is smaller than 0.1 / k. The dense and the FFT solver had no such error.
- **Fixed: FFT solver with a plane opening that all vias pass through** stopped with "need at least one array to concatenate".
- **Faster below about 1 GHz** (decision 102): kernels of plane openings at 0.01 GHz in 0.4 instead of 55 s, those of one-layer boards in 0.2 instead of 5.5 s. Same values.
- **Fixed, results change: `mom25d.skeleton`, conductors of one thick metal close beside each other** (decision 113, issues #13 and #14). Barrels between the sheets joined conductors less than 0.5 um apart (1.3 S between two bars with 6 sheets), and the widened sheets of two conductors could overlap: 2 x 2 um bars 0.5 um apart
  406 to 720 pF/m instead of 208, now 162 to 196 depending on mesh and sheets. A warning where the gap is below half the thickness. Gaps wider than the thickness: no change worth mentioning.
- **Fixed, results change: `mom25d.skeleton`, two metals close above each other** (decision 101, issue #12). On the default mesh a capacitor with a thin film came out far too small (10 x 10 um, film 40 nm, lower plate 3 um larger: 0.33 of the plate formula instead of 1.06), crossing or
  overlapping lines too, without a warning. The outline of each metal is now a line in the mesh of the other one where they are closer than `cell` / 16 (0.5 um by default). Films of 0.04-0.4 um: C within 2.5 % on the default mesh. Structures without such metals: same mesh,
  but where a metal is nearer to another one than 3 times the spacing of its sheets, C falls by up to some per cent (it was too large there).

## 0.3.0 — 2026-12-31

**Results change against 0.2.0 for nearly every model**, most of all with vias, plane openings, copper loss (`sigma=`) or ports inside the layout. Solve again
what is compared with new results. Pin 0.2.0 to reproduce older numbers. Many entries below name a switch that gives the old result.

In short:

- **Vias**: full-wave by default, and coupling through stitched ground no longer 15-30 dB too high; a fault with lossy dielectrics that turned single vias into open circuits is fixed;
  vias through planes (antipads) agree much better with Palace (caged via, 1-10 planes, 10-30 GHz: |S11| within about 0.007, linear).
- **Lines**: Z0 1-2 % lower, within 0.5 % of exact static values; copper loss of strips now 2-15 % above a 2-D solver, before up to 100 %.
- **Speed**: an FFT solver for large layouts, now the default choice from 3000 unknowns; adaptive frequency sweeps; plane openings, antipads and boxes several times faster.
- **New**: `mom25d.skeleton` for chip passives, stacks without a ground plane, shielding box, copper and ports inside plane openings, differential ports, foil roughness and
  causal dispersion, `mom25d.oscillation`, `mom25d.sparcheck`.
- **Installation**: the `triangle` package is no longer needed (numba is, without it).

In detail, roughly newest first; an entry can be overtaken by one above it:

- **Sweeps with plane openings faster** (decision 100): the openings' blocks are filled at a few frequencies and combined for the others, with an error check at every frequency. From 8 frequencies on, and in adaptive sweeps, with every solver method. 6224 unknowns, 4311 of them in the opening: 8-12 GHz, 41 frequencies 9.8 -> 5.1 s per frequency; 1-20 GHz, 40 frequencies, with copper loss 12.0 -> 8.9 s.
  S changes by up to about 1e-4 (linear), mostly less than 2e-5. As before: `sweep(..., interp=None)`. Needs numba.
- **Fixed, results change slightly: models with plane openings and vias** (decision 100). Weak couplings from the copper to the openings were dropped by comparison with those of the vias, which are thousands of times larger. |dS| up to 7e-4 (linear) near a sharp resonance.
- **The `triangle` package is no longer needed** (decision 99). Without it, `kind="tri"` meshes and the 3D viewers use a built-in mesher (`mesher.py`, needs
  numba). With it installed, nothing changes. On the five sample boards the two meshers give S within 0.002 of each other. `MOM25D_MESHER=own` or
  `=triangle` chooses by hand.
- **Much faster with large plane openings** (decision 98; results unchanged). The openings' dense block is factorised on its own, on all threads, not as part of one sparse LU. One frequency, 7967 unknowns of which 6208 in the opening: 141 to 23 s and 5.6 to 3.3 GB at 10 GHz; 4911 / 3438: 18 to 10 s. The thinning of that block
  above 6000 unknowns, and the second try when GMRES stalled with it, are gone (`HOperator.PREC_AP_FULL` / `PREC_AP_DROP` / `PREC_AP_ITS` replaced by `PREC_AP_DENSE`).
- **Fixed: three example scripts stopped with `FileNotFoundError` in a fresh clone** (`gcpw_pour`, `plane_transition`, `via_transition`): they now create their `results` folder (issue #3).
- **Fixed: a mesh with vias saved (pickled) by an earlier version failed to solve** (`KeyError: 'top_share'`).
- **Fixed, results change with `sigma=`: copper loss of strips much lower** (decision 97). All current was on one face and the loss grew with finer edge cells: 0.3 mm microstrip on 0.1 mm, 18 um copper, R / Rs at 5 GHz 3682 / 4018 / 4435 1/m with
  edge cells of 0.04 / 0.02 / 0.01 mm (2-D: 2480), now 2670-2750 whatever the cells; other single strips 2-15 % above 2-D (before up to 100 %), stripline strips 6-14 %, grounded coplanar lines 0-12 %. Line Q, filter insertion loss and attenuation come out accordingly better. Ground planes, thick metal
  (`add_thickness`) and vias as before. `Solver.SHEET_LOSS = False` for the old values. Checkpoints of runs with `sigma` are not continued.
- **Fixed: FFT solver with large plane openings, crash (`'NoneType' object has no attribute 'tocoo'`)** when GMRES stalled and the preconditioner was to be rebuilt with all their couplings.
- **New: `mom25d.skeleton`**, a fast direct solver for chip passives (decision 90). `Structure` describes a chip (dielectrics with conductivity, metals
  of finite thickness as several sheets, via fields, ports between two metals or across a gap within one) and meshes it with quadrilaterals.
  `SkeletonSolver` solves it by recursive skeletonization with a third-order correction from the residual of the full matrix, and sweeps
  adaptively with an error estimate. It also takes a `Layout` with via ports. 32 parallel lines of thick metal over a meshed ground (22 161 unknowns) on
  6 cores: 2.0 s per frequency (dense 258 s), 26 s for a sweep of 200 frequencies; S within 0.004 of the dense solver at 100 GHz, closer on finer
  meshes. Vias are quasi-static, a warning tells when they are too long for that.
  Extra `chip` (numba, shapely). Docs `Engine/docs/skeleton.md`, benchmark `Engine/tools/skeleton_bench.py`, example `Models/onchip_inductor`; tests
  `test_skeleton.py`.
- **New: `Stackup(bottom="air")`**, no ground plane below the stack (decision 89). The ground is then a meshed metal level like any other, as on a
  chip with its ground plane in a lower metal. All solver methods, full-wave vias and thick metal. What needs the level "gnd" (feed-line ports,
  vias to it, field maps, a shielding box) raises an error. Tests: `test_open_bottom.py`.
- **New: via ports between two metal levels** (decision 88): `lay.add_via_port("P1", via)` for a via that ends on metal at both ends, `at=` chooses the end. On a chip the ground
  is often a plane in a lower metal.
- **Fix: `LayeredGreens` stopped with "`y` must contain only finite values"** for two metal levels far apart in a stack with a thin layer
  (0.25-um layer, levels more than 11.8 um apart): exp(K dz) overflowed while the closed-form coefficient was read off.
- Leaner tables of thin stacks at low frequencies: 62 000 wavenumbers for a 14-um stack with a 0.5-um layer, before 755 000 at 10 GHz (30 s) and ten
  times as many at 1 GHz. Same kernels to 1e-9. Tests of both: `test_thin_layers.py`.
- **New: copper inside a plane opening** (decision 91). An outer-layer ground pour can be a plane (`planes=`, with a thin air layer on it) with its clearances as openings; lines and pads left in them are not meshed at all. `lay.add_slot_port(name, a, b, plane)`
  and `lay.add_slot_lumped(name, a, b, plane, value)` put ports and R / L / C across the opening. 4 mm coplanar line: 1171 instead of 5685 unknowns, same S within 0.01 (linear) up to 11 GHz, Z0 within 0.5 % of a 2-D solver. Such lines have no feed ports yet.
- **New: slot ports de-embedded** (decision 94): `lay.add_slot_port(..., deembed=True)` at the end of a straight line takes off the strap's inductance and the open end's capacitance (0.17 nH, 13 fF for a 0.56 mm line), S refers to the end of the line.
  Stepped line against meshed copper with feed ports, largest |dS| (linear) at 3 / 10 / 20 GHz: 0.075 / 0.23 / 0.55 -> 0.003 / 0.001 / 0.014. Off by default.
- **Fixed, results change: several openings in one model did not see each other** (decision 95), neither openings given by separate `add_aperture` calls in one plane nor openings in two neighbouring planes: an opening under
  another one acted like solid copper. 0.3 mm coplanar line in a plane, next plane cleared under it: Z0 64.5 -> 75 ohm (2-D solver: 0.2 ohm below the line without that plane, 74.1). Two lines in openings of their own 0.24 mm apart: coupling up to
  9 dB too low. **Models with more than one opening should be run again.** One opening: unchanged.
- **New: Z0 and phase constant of the line from de-embedded slot ports**: `SweepResult.z0_line` and `gamma` (imaginary part; the attenuation is not determined) at ports with `deembed=`.
- **Fixed, results change with `sigma=`: the copper round plane openings has loss** (decision 96). Lines left in an opening were lossless whatever `sigma`: 0.56 mm coplanar line, 35 um copper, now 1.52 dB/m at 1 GHz (2-D solver 1.53 for the same Z0).
  Setup once per model: 3 s with 2083, 32 s with 7309 unknowns. Sections with meshed copper are as before.
- **Results change: the oscillation screen searches wider** (`mom25d.oscillation`): as far as the coupling formulas can still close a loop instead of 15 mm (lines) and 40 mm (vias), lines into upstream vias, signal vias beside the chain. A board can show more
  loops, and worse ones. New: `extra_victims` for other copper, a coverage section in the report, a red circle round the worst loop in the viewer. As before: `"auto_range": false, "victim_vias": false` (lines into vias still count). [Engine/docs/oscillation.md](Engine/docs/oscillation.md).
- **Fixed: iterative solvers with plane openings, "GMRES did not converge" or up to 40 times more iterations**, worst below 10 GHz. Only in `main` of 2026-12-29: weak couplings of the openings were left out of the preconditioner to save memory.
  Now only above 6000 unknowns in the openings, and they are put back where GMRES needs them (low frequencies). Results that were obtained are right: the solution is checked against the full operator.
- **Results change: neighbouring box-wall ports are de-embedded together** (decision 92). The coupling between their gaps stayed in S: odd-mode Z0 of two striplines 0.12 mm apart 1.0 % high whatever the mesh, now 0.3 %; |S| off by up to
  0.013 at 20 GHz, now 0.003 (linear). Ports more than 3 distances to the nearest plane apart: as before.
- **Closed boxes with feed ports faster** (decision 93): the port voltage is compiled there too. Notch filter in a box, N 2417, 301 points: 41 -> 22 s, S the same within 4e-6.
- Fixed: a normal `pip install` (not `-e`) left out `mom25d.rfpcb`.
- `sweep()` refuses ports that all have `z0_from="reciprocity"` before the first solve, not after it.
- **New: via ports at any solid plane** (decision 86), e.g. a top ground: `lay.add_via_port("OUT1", via)` for a via that ends on a plane declared with `add_plane`, `at=` if both ends are on planes. Before: the ground plane only.
- **New: the hole of a via port** (decision 87): `lay.add_via_port("OUT1", via, hole=0.3e-3)` puts the capacitance between the barrel and the hole's edge in the model. Against Palace up to 30 GHz (0.2 mm barrel, 0.30 / 0.24 mm hole) the largest |dS| falls from 0.20 / 0.28 to 0.05 / 0.07 (linear), 0.03 / 0.05 with a finer mesh. Without `hole=` nothing changes.
- **Results change: edge correction, line impedance 1-2 % lower** (decision 68), every model. The edges of the meshed copper and plane openings are moved outwards by 0.11 x their edge cell, which makes up for what the cells miss of
  the current and charge at an edge. Z0 against exact static values, with the next item: +1 to +7 % -> within 0.5 %, lines one cell wide included. Caged vias, |S11| (linear) minus Palace, 10-30 GHz, 1-10 planes: up to 0.023 -> up to 0.007.
  eps_eff rises by 0.1-0.35 %, so resonances come out about 0.1 % lower. Inner corners of bends, tees and steps move 3 times as far (decision 79): |S11| of a square bend on a coarse mesh, 30 GHz,
  0.016 -> 0.005 off the converged value. Same unknowns and run time. As before: `lay.mesh(..., edge_growth=0)`; use that when the copper carries an edge offset fitted on mom25d lines.
  **Scripts with an edge offset (`EDGE_DELTA`) fitted on lines solved with mom25d need `edge_growth=0`** or a new fit; offsets fitted in a 2-D solver (thick line against sheet) need nothing.
- **Results change: `mom25d.rfpcb` boards use the edge correction too** (decision 85): line Z0 about 1 % lower, closer to the thick line's (test board, 5 GHz: +1.5 -> +0.6 %). `"model": {"edge_growth": 0}` gives the old mesh. Stored `.npz` files of the old and the new mesh are not
  mixed: the error says which to delete and rerun.
- **`mom25d.rfpcb` defaults are now a round-number example stack** (35 um copper, 0.1 mm dielectrics, eps_r 3.0): `stack.edge_delta` 0.018 mm, `band` 26-30 GHz, `f0` 28 GHz and the arguments of `circuit.qs2d`. A `board.json` that leaves `edge_delta`, `band` or `f0` out gives other results or plots: set them.
- **Results change: port voltage of narrow lines** (decision 69): Z0 came out 3 % too high for a line one or two cells wide, 1 % for four cells, 0.1 % for wide lines, because the voltage was read near the middle of the cells.
- **Models with several vias through antipads: up to 10 times faster** (decision 70), same result. Two signal vias through two planes, N 2323: 88 -> 7 s per frequency.
- **Faster fill with several layers or antipads** (decision 72): compiled, threaded Bessel functions, same result. Caged via through three planes, N 1209: 4.2 -> 2.5 s per frequency. Needs numba, as the other compiled parts.
- **Large models twice as fast** (decision 73): the port voltage, 60 % of the time per frequency of the FFT solver, is computed 15-20 times faster, same result. N 22 846: 17.0 -> 7.2 s per frequency.
- **Medium models 2-5 times faster: `method="auto"` takes the FFT solver from 3000 unknowns**, before 7000 (decision 74), unless the mesh is very uneven or has plane openings. N 4474: 4.4 -> 1.1 s per frequency; S changes by up to 5e-5 from 1 GHz.
  `FreqInterp` and `memory_estimate()` work with the dense solver only: `Solver(method="dense")` as before.
- **Plane openings 2.5 times faster** (decision 75): slotted GCPW, N 4793, 23.0 -> 9.2 s per frequency; S changes by 2e-6.
- **Results change: full-wave vias in a shielding box** (decision 76), so far quasi-static with a warning. Coupling of two lines past a stitched pour in a closed box, 5-20 GHz: within 0.6 dB of Palace, quasi-static up to 6 dB off.
  As before: `vias="quasi-static"`.
- **Results change: box-wall ports de-embedded** (decision 77): the capacitance of the port's gap (50 fF for a 0.55 mm line on 0.254 mm of eps_r 3.66, more with finer cells) is taken off. |S11| of a matched line at 20 GHz: -12 -> below -46 dB.
  As before: `add_box_port(..., deembed=False)`.
- **Stitched boards below 0.3 GHz: 2-3 times faster** with the FFT solver (N 8405: 20 -> 8 s per frequency), same result.
- **New: foil roughness and causal dispersion** (decision 78): `Stackup(roughness=2e-6)` (Rz [m], or radius and area ratio of Huray's spheres) and `Dielectric(t, eps_r, tand, f_ref=10e9)` (wideband Debye). Off by default.
- **Many ports: up to 1.7 times faster** (12 ports, N 4596: 2.4 -> 1.35 s per frequency): the line fit handles all excitations of a port at once, same result.
- **Fixed: iterative solver gave up too early** ("GMRES stopped at residual 4e-06 ... accepted", or "did not converge") when the last step had already overshot its own target; it now goes on to 1e-6.
- **Results change below 1-2 GHz: ports at low frequency** (decision 82). S was wrong where the feed's fit window is only a few degrees long. Plain line, |S11| (linear) at 0.05 / 0.1 / 0.3 GHz: 0.155 / 0.078 / 0.025 -> below 0.001;
  50 ohm in series, |S21| at 50 MHz 0.661 -> 0.667; behind a short (shunt via) no usable result below 0.5 GHz before. Costs one more solve per solver object if no frequency of the sweep (about 5 GHz) can give the line data.
- **Closed shielding box with vias: sweeps 3-7 times faster** (decision 83), S within 2e-5: like boxes without vias, the matrix is filled at a few frequencies and interpolated. 49 frequencies, N 1515: 261 -> 54 s. `interp=None` fills every frequency.
- **Interpolated sweeps more accurate at their low end** (decision 84): |dS| up to 1e-3 -> below 1e-4 between the first two anchor frequencies, for one or two more matrix fills.
- **Fixed: FFT solver with vias outside the rectangle round all copper** (decision 81), for example stitching vias between two planes beside a line without a pour: S was off by up to 0.02 (linear) at 28 GHz. Dense and H-matrix were right.
- **New warning "feed not described by one line wave"** (decision 80): the misfit of a port's line wave is above 2.5 %, or S21 and S12 differ by more than 0.03 (linear), so its S-parameters are doubtful. The error "feed line too short or mesh too coarse" says which
  `max_cell` or feed length would do.
- **New warning "feeds side by side"** for parallel feeds closer than 8 line heights that are not given as `pairs=`: their coupling is not taken off, so crosstalk comes out 3-10 dB too high.
- **`add_thickness(..., t=)`** (decision 68): with the copper thickness given, the correction also covers the side walls (C was 1-8 % too low).
- **Results change: vias through antipads** (decision 67), every via with `antipad=` and the default `vias="auto"`. The barrel now has 8 filaments, so its current may vary round the via; the current enters the pad
  along the wall of the barrel, for which `kind="tri"` meshes get a ring of triangles there; the magnetic field of the via current is included at openings next to open or mixed layers; the ring functions are closer
  together near the plane's edge. Caged via, 30 GHz, |S11| (linear) minus Palace for 1 / 2 / 3 / 5 / 10 planes, normal mesh: 0.017 / 0.019 / 0.022 / 0.030 / 0.037 -> 0.006 / 0.007 / 0.009 / 0.014 / 0.011. At 10 and
  20 GHz on the normal mesh it is worse for many planes (10 planes, 20 GHz: 0.008 -> 0.023), where two errors used to cancel: with 0.12 mm cells 0.025 -> 0.013. S21 phase after 10 planes, 30 GHz: 2.9 -> 0.9 deg off.
  About 15 % more unknowns in these small models (190 per via with two pads). The old filaments: `Solver.OPENING_FILAMENTS = 1`.
- **Fixed: false resonance near 1 GHz of barrels split at an antipad** (decision 67), before only with `split_barrels()` called by hand: |S11| off by up to 0.02 within a few % of one frequency.
- **Fixed: vias vanished when a layer thickness was no whole number of picometres** (decision 66), for example 0.2 / 3 mm; from thicknesses that are computed, not from round values in um or mil. Full-wave vias
  (the default since decision 53) lost all or part of their current without a word: a shunt via in a 0.2 / 3 mm substrate gave |S21| 0.98 instead of 0.012 at 15 GHz. Only where the layers between two planes
  add up to less than about 0.5 mm. Results with round thicknesses do not change. A via piece that does not end on a layer interface now raises ValueError.
- **Closed shielding box: sweeps faster again** (decision 65): the matrix is filled at a few frequencies and interpolated between them with the box resonances taken out; the error is worked out beforehand and
  frequencies that need it are filled. Notch filter in a 28.8 x 22.4 mm box, 1-7 GHz, 301 points adaptive: N 757 14 -> 7 s, N 2417 82 -> 36 s; S changes by less than 1e-5. `sweep(..., interp=None)` fills every frequency. Not with vias, inner planes or a box open at the top.
- **Fixed: weak false resonances in a shielding box** (decision 65) at frequencies where a mode with m = 0 or n = 0 would resonate: S off by up to 3e-3 there and 3e-4 at 1 % distance; more than about 5 % away S changes by less than 1e-4.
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
