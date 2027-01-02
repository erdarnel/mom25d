# mom25d — limitations and what to avoid

Read before setting up a model. Each item: what does not work (or is not yet trustworthy), the symptom you would
see, what to do instead, and how to check. Evidence: the numbered decisions (Dn) in [CLAUDE.md](CLAUDE.md). What every
result assumes anyway (infinite layers, PEC ground, sheet copper, ...) is in [ASSUMPTIONS.md](ASSUMPTIONS.md).
**Add new failures here when you find them.**

## Before trusting any new kind of model

- Validate a new port type, ground arrangement or plane configuration on a **uniform straight line** first:
  |S11|² + |S21|² <= 1 at every frequency, S11 = S22 for a symmetric line, |S12 - S21| ~ 1e-6, and the
  **third-length test** (error box fitted on two lengths predicts a third; |dS| <~ 0.05 is good).
- Check mesh convergence once per structure type (halve `edge_cell`, change `max_cell`).
- Cross-check one representative window against openEMS / FEM when the result matters.

## Ports

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Gap and via ports with **tan d exactly 0** (D35): fixed 2026-12-23 (D40) | Before the fix S11 changed by several dB between tan d 0 and 1e-5; the lossy results were the wrong ones | Rerun lossy models with internal ports or single vias made with an older version |
| **Via ports without `hole=`** (D86, D87) | The capacitance between barrel and the hole's edge is missing from S. Against Palace (0.2 mm barrels through 0.30 / 0.24 mm holes): S21 phase 4-6 deg off at 10 GHz and 12-18 deg at 30 GHz, |dS| up to 0.20 / 0.28 (linear) | Give the hole's diameter: `add_via_port(..., hole=)`. Left then: |dS| up to 0.05 / 0.07, 3.5 / 4.5 deg at 30 GHz; with 0.08 mm cells, 0.02 mm at edges, 0.03 / 0.05 and 1.7 / 2.7 deg. The coax or via behind the plane is never in the model (join halves with `network.connect`), `hole=` does not work in a shielding box; the plane may be any solid one, a `top="pec"` cover has to be declared as a plane with a layer on it |
| Gap-port **parasitics** (bridge + slot) are in S (D35) | S11 -10..-18 dB on a matched line | De-embed with straight reference lines of the same port type (two lengths + a third to check). The default since 2026-12-25 (D55) compares with a 3-D solver's lumped port; older versions add about 20 fF. Never mix results of the two sources in one de-embedding |
| Gap ports compared with a finite-element solver (D55) | S11 0.03-0.05 off Palace (linear, 5-30 GHz), most on thin laminate: that was Palace's mesh. 0.1 mm gap, 0.24 mm line on 0.127 mm, tetrahedra of 0.08 / 0.04 / 0.027 mm at the slots: largest \|dS11\| 0.064 / 0.026 / 0.016, \|dS21\| 0.059 / 0.030 / 0.023 | Refine the other solver at the copper edges until its S stops moving before looking for an error here |
| **Truncated ground** at a gap port's ground terminal (narrow band, one-via fragments) (D35) | Narrow resonances in missing power, "port failures" | Ground band >= 2-3 mm, drop via-less islands; stitch the terminal |
| **Feeds short against the wavelength** at the low end of a sweep, coplanar line with a bend | Raw S not passive at the lowest frequencies (\|S11\| and \|S21\| above 0 dB), fine further up | Feeds of at least ~0.3 lambda_g at the lowest frequency, or start the sweep higher; check passivity at every point before fitting a circuit to S |
| Feed **fit window in a near field** (stub, resistor, bend within ~1 mm of the reference plane) (D28) | Non-reciprocal raw S (|S_ij - S_ji| large), odd Z0 | Longer feeds / larger `margin`; `Solver(z0_recip_min=)`; check raw reciprocity first |
| Line voltage invalid where the strip's return is the plane **above** (flipped boards, dummy grounds) (D28) | Before 2026-12-23: Z0 drifting with f, eps_eff biased 3-4 % | Fixed (D42): the voltage goes to the plane the line returns in. Older versions: `Solver(v_weight=0)` (window >~ lambda_g/2), `Port(z0_from="reciprocity")` |
| **Plane openings at a feed** (within a line height of the cuts used for the wave fit, in a plane next to the line's section): Z0 from the line voltage is wrong (D33), so the waves are fitted to the currents alone (D111) | Feed-only models: Z0 ~ half the expected value. Below a few GHz S off with feeds shorter than about half a wavelength: 8 mm line, 6 mm feeds, \|S21\| 0.78 (linear) at 0.01 GHz, \|S11\| 0.08 at 0.1 GHz. Openings further from the feeds do no harm (up to 0.3.0 they did) | Z0 from an internal port (reciprocity) or `Solver(z0=)`; gamma is fine |
| `Port(z0_from="reciprocity")` on **every** port | `ValueError: every port has z0_from='reciprocity': at least one needs 'voltage' ...` (since 2026-12-29 before the first solve, earlier after it) | Keep `z0_from="voltage"` on at least one port. With plane openings the line voltage gives a wrong Z0: fix the reference instead (`Solver(z0=50.0)`) and read the line's Z0 afterwards as the real Z0 that minimises \|S11\| of a straight line (renormalise S); gamma (eps_eff, loss) is not affected |
| Two pad ports closer than two pad depths | Overlapping pads (shorted ports) | One shared stitched pad for both (mom25d.rfpcb does it) |
| Feed **fit margin** 4 h measured to the z = 0 ground: with a dummy ground far below a bottom-referenced line (2026-11-24) | "feed line too short or mesh too coarse (0 sample cuts ...)" | `Port(margin=)` from the line's own reference plane; `Solver(v_weight=0)` |
| **Coupled feed lines** need `Solver(pairs=[...])` (D49): differential + common mode of two equal parallel feeds | Without it: large fit residual (6e-2), S wrong by 0.05-0.3, crosstalk 3-10 dB too high even for feeds 3-7 line heights apart (0.36 mm lines on 0.17 mm, 8 mm feeds, 15 GHz, \|S41\| (linear) without / with `pairs`: 0.25 / 0.11 for a gap of 0.2 mm, 0.085 / 0.039 for 0.8 mm, 0.049 / 0.023 for 1.2 mm), norm(S) up to 1.01, S not reciprocal. Since 2026-12-27 a warning "feeds side by side" below 8 line heights | `pairs`, then `renormalize(50)` for single-ended S; unequal lines or three and more coupled feeds: spread the feeds apart, or lead them away in different directions |
| Delta-gap feeds make a closed resonator; raw currents on unexcited feeds ring (D8) | Unphysical currents on feeds | Plot `matched_currents` / `wave_currents`; ignore feed sections beyond the gaps |

## Ground, truncation and section models

| Limitation | Symptom | Do instead / check |
|---|---|---|
| The modelled ground **ends** (band model): energy reaching its edge is lost / reflected | Missing power rising with f; coupling between ports that changes with band width | Band >= 3 mm; near high-gain parts check coupling **converges** as the ground grows (e.g. -26 dB at 3 mm became -40 dB at 5-8 mm) |
| A part's **grounded paddle split** between two section models | Each half resonates (lambda_g/2 patch), 10-25 % missing in narrow peaks | Model the lines on both sides of the part as one model; insert the part's S2P after de-embedding |
| Cutting ground by **boxes** at port planes | Unstitched fingers or a section's own ground removed at bends | Nearest-RF ownership (Voronoi) of the ground |
| Part bodies (packages, lids, resistor bodies) are **not modelled** | Coupling across a part (e.g. amplifier output -> input) without the package's shielding | Treat such coupling as indicative; cross-check with a 3-D solver |
| **No ground plane** (`Stackup(bottom="air")`, D89): no feed-line ports, no vias to "gnd", no planes or cover, no field maps, no shielding box | `ValueError` / `NotImplementedError` | Mesh the ground as a metal level; via or gap ports |

## Shielding box (`Layout.add_box`)

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Rectangular, and the walls run through **every** layer | A cover standing on L1 is not this: below L1 the real board goes on | Use it where the ground under the cover walls is stitched densely; other shapes need a 3-D solver |
| **Box-wall ports**: the gaps' capacitance is taken off, ports side by side together (D77, D92), from straight lines of the ports' widths | Other copper at the wall close to a port (a coplanar ground that reaches the wall) is not in those lines | Keep it about the substrate height away, or check with two lengths |
| **Box with an open top** (`top="air"`): walls of endless height | Another solver ends its box at a finite height with 377 ohm: weak couplings differ by several dB above the first waveguide cut-off of the box | Compare with `top="pec"` in both |
| **Coupling across a paddle grounded by a few vias** (amplifier footprint on a thin laminate, ports at the chip pins) with `vias="quasi-static"`, the default before D53 | Coupling between the ports 10 dB and more above Palace and openEMS, S not passive. Feed length, mesh, bridge width and port type make no difference | Rerun older results with the default vias (full-wave; since D60 and D76 also with thick metal and in a shielding box). After that the mesh decides: weak couplings (below about -50 dB) need finer cells round the paddle and `mesh.split_barrels(8)`; refine until they stop moving |
| **Vias in a box**: the published curve (arXiv:2605.18492 Fig. 10) is not reproduced | S21 at 1 GHz -35 dB, paper -57 dB | openEMS of the same geometry agrees with mom25d (S21 1.0 dB rms, 1.8 dB max, 1-4 GHz; `Models/boxed_filter/crosscheck`), not with the paper |
| Losses of the box: floor and cover (`ground_loss`, both with the stack's `sigma`), not the side walls | Q of box modes too high | — |
| Dense solver, no antipads / plane openings / thick metal | NotImplementedError | — |
| Fills reused between frequencies (D65, D83) only with a closed top and without inner planes, quasi-static vias or `f_ref` | Every frequency filled: slower, same result | `sweep(adaptive=1e-3)` |
| Fills reused, lossless box (D83) | Very sharp resonances sit up to 2e-5 of their frequency off: \|dS\| 5e-3 at one frequency on such a flank | Give the dielectrics their loss, or `interp=None` |

## Planes and openings

| Limitation | Symptom | Do instead / check |
|---|---|---|
| A **meshed sheet on the same level as a plane** (e.g. L1 pour as a plane with the line inside its opening) | Even feed ports fail with the sheet 2 um above the plane level (eps_eff 0.7-17); at 10 um eps_eff +16 % | Do not mesh it: leave the line / pads as holes of the aperture region (copper islands) and use slot ports / slot lumped components (D91); or keep the pour as meshed copper |
| Lines in a plane opening (D91) have **no feed (wave) ports** and no components with more than two terminals | — | Slot ports with `deembed=True` (D94) at the ends of straight lines, Z0 and eps_eff of the line in `z0_line`, `eeff`; its attenuation is not given; S2P parts via `SweepResult.connect` on slot ports |
| `add_slot_port(deembed=True)` (D94) needs a **straight line end**: even cross-section for the opening's width behind the end, a row of vias on each side | Refused with the reason before the first solve. Meshed copper on other levels near the port and couplings to a neighbouring port stay in S | `deembed=<length [m]>` for a shorter stretch; else reference lines of two lengths |
| Models **without any meshed copper**, only plane openings and vias (D91) | `method="hmatrix"`, `"pfft"` and `kind="grid"` raise | Dense solver (`"auto"` takes it; the openings' block is dense anyway), `kind="tri"` |
| **Copper loss round openings** (D96): first order, current of a sheet without thickness, `t` only in the edge's cut-off | Resistance of a line in an opening 3-9 % below a 2-D solver up to 10 GHz, 12-14 % at 20 GHz, before the wider gap field of thick copper (Z0 47 instead of 43 ohm with 35 um) | Attenuation from a 2-D solver where a few % count |
| **Copper loss of planes with openings beside meshed copper** (D96) | That section's planes have the loss of solid sheets, the opening included | — |
| **Several openings, results before 2026-12-30** (D95) | Openings in separate `add_aperture` calls or in neighbouring planes did not couple: a cleared second plane acted as solid (Z0 64.5 instead of 75 ohm) | Run such models again |
| Openings of one plane with **different cell sizes** must not touch | `ValueError: ... overlap or share an edge` | One opening, `size=` for graded cells |
| **Leaving out a plane that has a slot under the line** (GCPW, next plane cleared under the line and its gaps, the one below taken as the reference) | Z0 and eps_eff of a straight line several % too high against a 2-D solver | Model the slotted plane as a zero-thickness plane at its top face with the slot as an opening (`add_plane`, `add_aperture`, fence vias `connect=("L2",)`): within about 1 % on the same line, for more unknowns |
| Openings must have their **own fine mesh** (D33, D37) | eps_eff / Z0 off by 0.1-3 ohm with coarse cells | `add_aperture(max_cell=, edge_cell=)` with several cells across the slot (meshes before 2026-10-15 ignored max_cell inside openings) |
| **Thick planes** (two faces sharing one M) disabled (D33) | Z0 4 ohm low for an 18 um foil | Zero-thickness planes |
| Planes are infinite: **no cavity / board-edge resonances** (D18) | Agrees with an absorbing-boundary reference, not a real board | Cavity model or openEMS for board-level resonances |

## Vias

| Limitation | Symptom | Do instead / check |
|---|---|---|
| **Via passing a plane** (`antipad=` or no hole given, D53, D58, D59, D67, D68): \|S11\| is good to about 0.04 (linear) with `kind="tri"`, 0.06 with a grid mesh | One plane, 0.3 mm via, 9.5 / 15 GHz, \|S11\| (linear), triangles against openEMS: 0.4 mm hole 0.23, 0.38 / 0.26, 0.38; 0.7 mm 0.12, 0.23 / 0.15, 0.22; 1.2 mm 0.05, 0.05 / 0.02, 0.05; grid at 15 GHz 0.43 / 0.28 / 0.10. S21 phase 1-2 deg ahead of openEMS, but the via alone is within 1 deg of Palace | Give the hole (`antipad=`), mesh with triangles; check critical transitions in openEMS or Palace |
| A **signal via through meshed plane openings** (`add_aperture`, D102, D103) on a **grid mesh**, with a barrel that touches the rim, or split by hand (`split_barrels`) | One filament, without the charge its barrel has at the height of the opening: caged via through two planes, 20 / 30 GHz, \|S11\| 0.305 / 0.354 (linear), Palace 0.253 / 0.276. Triangles: 0.252 / 0.282. **Before D102 much worse**, and at low frequency an open circuit | `kind="tri"`, `vias="auto"`; `add_via(antipad=)` for round holes |
| **\|S11\| of a caged via is up to about 0.007 (linear) off** (D41, D58, D59, D67, D68) | 1 to 10 planes, 0.17 mm layers of eps_r 3.4, 0.3 mm via, 1.2 mm openings, six cage vias at 0.9 mm, \|S11\| (linear) minus Palace, 10 / 20 / 30 GHz: 0.005 / 0.004 / 0.005 (1 plane), 0.005 / 0.004 / 0.002 (5), 0.007 / 0.004 / 0.001 (10) with cells of 0.25 mm. S21 phase within 0.4 deg. Before D68 up to 0.023, from the impedance of the lines. Scripts: `Engine/tests/data/ref_caged_via_openems.py`, `ref_caged_via_palace.py` | Use `kind="tri"` (it resolves the wall of the barrel). A match better than about -35 dB is not to be relied on: 3-D solver window. Checked on this geometry only |
| **Ports on a line below its reference plane** (e.g. the bottom side of a board): fixed 2026-12-23 (D42) | Before: Z0 52 -> 38 ohm over 5-30 GHz, S21 up to +1.2 dB on a plain line, sum of S^2 up to 1.10 behind a via | Rerun models with ports on such lines; `z0_from="reciprocity"` is no longer needed for them |
| **Inductance of ordinary vias** (4 filaments, D107): the current enters the copper in four quarters, not at the wall | 1-8 % too much or too little; most in lines much wider than the via. Finer cells do not help | `add_via(..., wall=True)` (D108); vias that short a line or a stub have it by default (D116), check with `via.resolved` after meshing |
| **Overlapping or duplicate vias** are taken as separate barrels (D57) | \|S21\| of a shunt via up to 3x off, singular matrix, non-passive S; since 2026-12-25 a warning "vias overlap" | Keep one of each pair or move them apart |
| A via must attach to the cells **on both sides** if centred on a grid line (D15) | S11 != S22 by ~10 deg on a symmetric layout | `kind="tri"` or off-grid via centres |
| **Antipads are experimental** (D22) | Plate coupling errors with one frill ring | Use >= the default rings; validate |
| Without an inner plane in the stack, vias that end on an inner foil go to the ground plane | Wrong return path | Add the plane |

## Meshing

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Before 2026-10-15 `kind="tri"` meshes ignored `max_cell` in interiors (D37) | Old models: coarse pours; plane openings unresolved | Re-mesh old models; at the same `max_cell` N now grows (~45 % on a line section): choose `max_cell` for pours on purpose |
| Grid mesh staircases oblique copper | +0.9 mm electrical length on an 8.5 mm 45 deg line | `kind="tri"` |
| Before 2026-12-25 `kind="tri"` could fill a clearance between copper pieces that touch in points, or drop a piece (D56) | "overlapping triangles near ..."; without `edge_cell` no error: copper area too large or too small | Re-mesh old models that have via pads just touching other copper and compare `mesh.area.sum()` |
| **No edge cells and lines one or two cells wide** (D68, D69) | Z0 off by up to 1.5 %, eps_eff 1-2 % high (0.6 mm line, 0.3 mm cells) | Give `edge_cell`; at least four cells across a line |
| **Edge correction on top of edge offsets fitted on mom25d lines** (D68, D85, since 2026-12-27) | Z0 1-3 % too low | `mesh(edge_growth=0)`, or fit again; for thick copper no offset at all but `add_thickness(t=)`. Offsets fitted in a 2-D solver (thick line against sheet) need nothing: keep the correction |
| eps_eff 0.1-0.35 % high with the edge correction (D68) | Resonances about 0.1 % low (0.2 % with 0.1 mm edge cells) | Halve `edge_cell`; or `edge_growth=0` for resonance frequencies |
| CAD slivers / near-duplicate points | Tiny angles, hanging nodes | Clean the DXF (close polylines, delete zero-length lines); copper snaps to 0.05 edge_cell |
| Wide pours cost many unknowns since the mesh fix (D37) | Large N from smooth pour interiors | `mesh(size=trimesh.graded_size(...))` (D38): fine near the lines, coarse far away; validated max |dS| 0.003 vs uniform on a line section |

## Size, memory and run time

- Adaptive sweep (D46): a resonance much narrower than the spacing of the solved points, and not visible at any of them, can be missed: use the default
  error 1e-3 or smaller, or give more `start` points. Compared with solving every point: 1-7e-3 in |S|, largest at the band
  edges, because the ports' line data are fitted to fewer points (`error` covers the interpolation only). Long lines need about two points per
  cycle of the round-trip phase.
- Dense solve memory ~48 N² bytes (three complex N x N matrices): ~22 k unknowns in 30 GB.
- H-matrix at low frequency (D102): S off where the model is small against the wavelength. Line between via ports, \|dS\| (linear) to the dense solver at 0.01 / 0.1 / 1 GHz: 8 mm 0.18 / 0.013 / 1e-4, 40 mm 0.038 / 0.001 / 7e-5 (until 0.3.0 0.96 / 0.09 / 0.007 and
  0.98 / 0.13 / 0.005, without a warning). Use `method="pfft"` or `"dense"`.
- H-matrix: memory, not speed, is the gain near N ~ 1e4; measured N = 30 554 (16 ports): 19 GB peak, ~49 min per
  frequency, the per-port GMRES solves dominate (before the new preconditioner of D43, which needs ~10 iterations at low frequency).
- FFT solver (`method="pfft"`, D43; `"auto"` takes it above 3000 unknowns, D74): needs numba; no shielding box. |dS| up to 5e-4 at 0.05-0.1 GHz, <= 1e-4 from 1 GHz (since D82; before, short feeds made S at 0.1 GHz uncertain by far more). Tested to
  N 58 000; plane apertures: N 14 373, 6 662 of them in the opening, |dS| <= 2.4e-4. The opening's own block is stored and
  factorised in full (2 x 16 B x its unknowns squared); one frequency with 7 967 unknowns, 6 208 of them in the opening: 23 s and 3.3 GB (D98).
  Sweeps of 8 or more frequencies keep some of the openings' fills, in at most 30 % of the free memory (D100).
- FFT solver: memory follows the near pairs of triangles, measured 2.0-4.7 GB for 1.3-3.6 million (N 8 000 - 23 000, uneven meshes, D51).
  `mom25d.pfft.near_share(mesh)` gives their share of all pairs; `"auto"` takes the H-matrix above 15 %.
- `Solver(method="auto")` may pick the FFT or the H-matrix; `memory_estimate()` then returns None (use `method="dense"` to get it).
- `FreqInterp` stores dense matrices and is off for H-matrix and aperture models.
- Dense solves above N ~ 32.8 k (2 N² >= 2^31): scipy's standard wheels have an LP64 LAPACK (32-bit indices), whose
  LU overwrote memory: the process died with an access violation (0xC0000005) and no traceback, at N = 44 431 and
  51 734 on a Windows station (2026-11-25). The solver now uses numpy's LAPACK above that size when it is ILP64
  (numpy >= 2 wheels, scipy-openblas64) and otherwise raises MemoryError. Check: `np.show_config()` lists
  USE64BITINT for numpy's LAPACK.
- That ILP64 path copies Z once more: 4 x 16 N² bytes, not 3 (51 734 unknowns: 171 GB). Two station runs sized at
  3 x 16 N² hit their job memory caps (2026-11-26) and died with an access violation, not a MemoryError, because the
  failed allocation was in C code. `memory_estimate()` now counts 4 there; size remote memory caps from it plus ~5 %.
  The solve prints a 'dense solve: N ..., numpy ILP64' line just before it starts. On Windows the free-memory check
  read a fixed 8 GB (no /proc/meminfo); it now asks GlobalMemoryStatusEx.
- Whole boards (1e7-1e8 unknowns): do not solve whole — cut into windows, cascade (scaling notes in CLAUDE.md).

## Fast solver for chip passives (`mom25d.skeleton`, D90)

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Only via ports and the ports of `Structure`; no feed-line or gap ports, lumped elements, antipads, openings, `add_thickness`, shielding box | `NotImplementedError` | `Solver` |
| Vias are quasi-static, as with `Solver(vias="quasi-static")` (D53) | Coupling through stitched ground too high once the vias are longer than about 0.1 rad; a warning says so. Two lines in a stitched pour (coupling below -40 dB): within 1.5 dB of full-wave vias up to 0.02 rad, 4-8 dB off at 0.04 rad, 15-17 dB at 0.1 rad | On a chip usually small (two coupled lines, 300 um long and 9.5 um above ground: S changes by 0.004 at 100 GHz, 0.011 at 200 GHz); `chip.solve_dense(mesh, freqs, vias="full")`; boards: `Solver` |
| Vias between two planes or under a metal cover: the wave they launch between the two is missing | S up to 0.34 off at 60 GHz for a 0.6-mm line between planes 0.2 mm apart, 0.007 at 20 GHz; a warning gives the missing ohms | `Solver` has it with every via model; a lid 0.3 mm above a chip does not matter |
| `SkeletonResult.error` is an estimate of the solver and interpolation error, not a bound, and says nothing about the mesh | At narrow resonances the true error can be 30 times larger, in tests still about the requested `accuracy` or below; a very narrow, weakly coupled resonance can be missed | Solve a few extra frequencies with `solve`; halve the cells once per kind of structure |
| Thick metal as sheets | C of two lines at a gap below the metal thickness too small (D113): 2 x 2 um bars 0.5 um apart -22 % on the default mesh, 1 um wide lines 0.24 um apart -16 % (D120; was -40 %); a warning below half the thickness | `sheets=4`, `edge` below a third of the gap, several cells across (`cell`): -6 to -9 %; 1 um lines 0.24 um apart +1 % with `edge=0.08*um` on 2 sheets, -7 % on 4; compare with a 3-D solver once |
| Two metals that overlap on a few micrometres at a distance between `cell` / 16 (0.5 um) and about 1 um; `solve_dense` with any thin film | C a few per cent too small (3 % for 10 x 10 um at 0.8 um); `solve_dense` 2-8 % too large at 40 nm | Smaller cells; trust `SkeletonSolver` there, not `solve_dense`. Films below `cell` / 16 are right since D101, also several on top of each other (D114) |
| **`solve_dense` with a film thinner than about 400 nm and eps_r 7-12** | C 22-83 % below eps A / h in the random structures tried (plates 10-30 um), without a warning; above 400 nm and in eps_r 4.1 it agrees with `SkeletonSolver` to 0.4 % | Use `SkeletonSolver` for thin films, or cells of at most 8 times the film thickness in `solve_dense`. Cause: the smooth remainder of the Green's function has structure on the scale of the film, which the triangle quadrature does not resolve; with no permittivity contrast (eps_r 4.1 in 4.1) it is within 0.1 % at any cell. It does not depend on `near_factor`. eps_r 9, 8 x 8 um plates against `SkeletonSolver`: 30 nm -86 % (cell 3 um), -15 % (0.4 um); 100 nm -34 % (3 um), -1.1 % (0.75 um); 400 nm +0.6 % |
| **Films of 24-100 nm with eps_r 25 or more in a much lower permittivity** (D114, D117, D118) | C too large without a warning, the estimate does not see it. In eps_r 4.1 oxide, 30 x 20 um: eps_r 25 +2..+5 % on the default mesh and edge 1 um / cell 3 um, +3 (100 nm) / +11 (40 nm) / +15 % (24 nm) on cells of 1 um; eps_r up to 12: +0.4..+5 % on all meshes | Compare with eps A / h; for eps_r 25 and more use cells of 3 um and more at the film |
| Planes hundreds of micrometres wide without `ground=True` | Few, very long cells inside the metal, a warning | `ground=True`, or a smaller window |
| Two metals must not touch or overlap in height; a port needs a free way between its two metals | `ValueError` | Draw touching parts as one metal; port between two conductors at the same height: one metal and `minus_line` |
| Triangles are paired to quadrilaterals | On coarse board meshes up to 0.03 in S away from `Solver` on the same mesh | Finer cells; both converge to the same result (0.006 at 10 GHz with 0.2-mm cells) |

## Losses and materials

- Roughness (D78) is one factor for both faces of a foil and all levels; via walls are smooth. Dispersion is the wideband Debye model only (no tables).
- With losses, alpha is fitted freely: de-embedding noise can bias |S21| by 0.2-0.5 % (longer feeds help).
- Ground-plane loss model valid for k1 h << 1 (D13).
- **Stripline**, loss results before 2026-12-31 (D106): the plane above a line (`top="pec"` or an inner plane) was lossless and the floor's loss did not know of it: line and floor
  together 6 % below to 14 % above a 2-D solver with both planes. Now the planes come out 2-9 % and the strip 6-15 % above it. `SkeletonSolver` still has the floor's loss only.
- **Copper loss of strips** (D97): R of a single strip 2-15 % above a 2-D solver (W / h 1 to 10, foils 10-35 um on 0.1-0.25 mm), the most for thick copper on
  a narrow line; coupled lines (0.15 mm, gaps 0.05-0.3 mm, 0.1 mm substrate, 18 um) 0-10 % above, odd and even mode; stripline strips (18-35 um) 6-14 % above, grounded coplanar line with its pours 0-12 % above. `SkeletonSolver`
  on a `Layout` keeps the earlier one-face impedance, so its loss differs from `Solver`'s.
- **Loss results before 2026-12-30** (D97): strip loss 50-100 % too high with flat copper and fine edge cells. Run again; `Solver.SHEET_LOSS = False` gives the old values.
- Copper loss near DC: the loss matrix is right, but S holds a series resistance of a fraction of an ohm only to some 40 %.

## Not modelled at all

Board edges; enclosures other than a rectangular box; part bodies; soldermask conformity on thick copper (a cover layer only); coupled ports other than symmetric pairs; magnetic materials; nonlinear or active devices (only as S-parameter
blocks); thermal effects.
