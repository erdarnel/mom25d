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
| Gap-port **parasitics** (bridge + slot) are in S (D35) | S11 -10..-18 dB on a matched line | De-embed with straight reference lines of the same port type (two lengths + a third to check). To compare with a 3-D solver's lumped ports use `add_gap_port(..., source="sheet")` (D54) |
| **Truncated ground** at a gap port's ground terminal (narrow band, one-via fragments) (D35) | Narrow resonances in missing power, "port failures" | Ground band >= 2-3 mm, drop via-less islands; stitch the terminal |
| Feed **fit window in a near field** (stub, resistor, bend within ~1 mm of the reference plane) (D28) | Non-reciprocal raw S (|S_ij - S_ji| large), odd Z0 | Longer feeds / larger `margin`; `Solver(z0_recip_min=)`; check raw reciprocity first |
| Line voltage invalid where the strip's return is the plane **above** (flipped boards, dummy grounds) (D28) | Before 2026-12-23: Z0 drifting with f, eps_eff biased 3-4 % | Fixed (D42): the voltage goes to the plane the line returns in. Older versions: `Solver(v_weight=0)` (window >~ lambda_g/2), `Port(z0_from="reciprocity")` |
| **Feed-only** models with plane apertures: Z0 from the line voltage is wrong (D33) | Z0 ~ half the expected value | Z0 from an internal port (reciprocity) or `Solver(z0=)`; gamma is fine |
| Two pad ports closer than two pad depths | Overlapping pads (shorted ports) | One shared stitched pad for both (mom25d.rfpcb does it) |
| Feed **fit margin** 4 h measured to the z = 0 ground: with a dummy ground far below a bottom-referenced line (2026-11-24) | "feed line too short or mesh too coarse (0 sample cuts ...)" | `Port(margin=)` from the line's own reference plane; `Solver(v_weight=0)` |
| **Coupled feed lines** need `Solver(pairs=[...])` (D49): differential + common mode of two equal parallel feeds | Without it: large fit residual (6e-2), S wrong by 0.05-0.3, crosstalk by up to 26 dB for 0.15 mm between 0.5 mm lines | `pairs`; unequal lines or three and more coupled feeds: spread the feeds apart |
| Delta-gap feeds make a closed resonator; raw currents on unexcited feeds ring (D8) | Unphysical currents on feeds | Plot `matched_currents` / `wave_currents`; ignore feed sections beyond the gaps |

## Ground, truncation and section models

| Limitation | Symptom | Do instead / check |
|---|---|---|
| The modelled ground **ends** (band model): energy reaching its edge is lost / reflected | Missing power rising with f; coupling between ports that changes with band width | Band >= 3 mm; near high-gain parts check coupling **converges** as the ground grows (e.g. -26 dB at 3 mm became -40 dB at 5-8 mm) |
| A part's **grounded paddle split** between two section models | Each half resonates (lambda_g/2 patch), 10-25 % missing in narrow peaks | Model the lines on both sides of the part as one model; insert the part's S2P after de-embedding |
| Cutting ground by **boxes** at port planes | Unstitched fingers or a section's own ground removed at bends | Nearest-RF ownership (Voronoi) of the ground |
| Part bodies (packages, lids, resistor bodies) are **not modelled** | Coupling across a part (e.g. amplifier output -> input) without the package's shielding | Treat such coupling as indicative; cross-check with a 3-D solver |
| **No ground plane** (`Stackup(bottom="air")`, D55): no feed-line ports, no vias to "gnd", no planes or cover, no field maps, no shielding box | `ValueError` / `NotImplementedError` | Mesh the ground as a metal level; via or gap ports |

## Shielding box (`Layout.add_box`)

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Rectangular, and the walls run through **every** layer | A cover standing on L1 is not this: below L1 the real board goes on | Use it where the ground under the cover walls is stitched densely; other shapes need a 3-D solver |
| Box-wall ports include the gap's shunt capacitance, which grows slowly as the mesh is refined | A matched line looks 10 % too long electrically | De-embed with two line lengths, or use feed ports inside the box |
| **Vias in a box or with thick metal** stay quasi-static: one uniform current per via, not coupled to the traces (D41, D53; the solver warns) | Coupling between lines through stitched ground 15-30 dB too high, power sum above 1; shunt via (0.3 mm, 0.254 mm of eps_r 3.66): inductance 16-35 % above openEMS at 12.75 GHz, 11-19 % below it in air | Leave out the box or the metal thickness where the coupling matters: then full-wave vias are the default |
| **Vias in a box**: the published curve (arXiv:2605.18492 Fig. 10) is not reproduced | S21 at 1 GHz -35 dB, paper -57 dB | openEMS of the same geometry agrees with mom25d (S21 1.0 dB rms, 1.8 dB max, 1-4 GHz; `Models/boxed_filter/crosscheck`), not with the paper |
| Side walls, cover and floor losses: only the floor's (`ground_loss`) | Q of box modes too high | — |
| Dense solver, no FreqInterp, no antipads / plane openings / thick metal | NotImplementedError | — |

## Planes and openings

| Limitation | Symptom | Do instead / check |
|---|---|---|
| A **meshed sheet on the same level as a plane** (e.g. L1 pour as a plane with the line inside its opening) | Even feed ports fail with the sheet 2 um above the plane level (eps_eff 0.7-17); at 10 um eps_eff +16 % | Keep the pour as meshed copper; put planes only on their own levels |
| **Large plane openings** (an opening over a whole model) (D37 open point) | Does not reproduce the same model without the plane (|dS| ~1, S21 phase far off) | Openings along a line validated up to 4.5 mm wide (passive, S11 = S22, third-length \|dS\| 0.04-0.07; 1.3 mm: 0.007-0.06); an opening over a whole model fails. Test the size you need on a straight line first |
| Openings must have their **own fine mesh** (D33, D37) | eps_eff / Z0 off by 0.1-3 ohm with coarse cells | `add_aperture(max_cell=, edge_cell=)` with several cells across the slot (meshes before 2026-10-15 ignored max_cell inside openings) |
| **Thick planes** (two faces sharing one M) disabled (D33) | Z0 4 ohm low for an 18 um foil | Zero-thickness planes |
| Planes are infinite: **no cavity / board-edge resonances** (D18) | Agrees with an absorbing-boundary reference, not a real board | Cavity model or openEMS for board-level resonances |

## Vias

| Limitation | Symptom | Do instead / check |
|---|---|---|
| **Via passing a plane** (`antipad=` or no hole given; one filament, D53): the match is only roughly right | One plane, 0.7 mm hole, 0.3 mm via, 15 GHz: \|S11\| 0.27-0.32 (linear), openEMS 0.22; S21 phase 1-3 deg early (openEMS and Palace agree within 0.3 deg) | Give the hole (`antipad=`); check critical transitions in openEMS or Palace |
| A **signal via through a stack of plane openings** (D36: one quasi-static piece over its whole span, image in the plane below, coupled only to other open segments) does not see the coax return of a ground-via cage around it | 2026-10-16, 12-layer board: 1.9 mm L1-L12 via through 1.2 mm openings in ten planes, six-via cage at 0.9 mm, dummy PEC 2 mm below L12: S21 -3.9 to -8.8 dB, S11 -2.6 to -0.9 dB at 17-22 GHz (passive, reciprocal, S11 = S22), i.e. ~1 nH of series inductance where a ~54 ohm coax is expected | First try `add_via(antipad=)` with the cage vias connected to the planes: since D40 a 10-plane test via passes and with `split_barrels(4)` and `vias="full"` it agrees with openEMS up to 20 GHz (next row for the limit above that). The numbers here predate D40. Else split the model at the outer planes (top / bottom models joined by via ports) and model the caged via as a coax section or in a 3-D solver; validated only for short pad vias over one opening (D36) |
| **OPEN: match of a long caged via at the top of the band** (D41, 2026-12-23; cause not known) | Ten planes, 1.87 mm of eps_r 3.4, 0.3 mm via, 1.2 mm openings, six cage vias at 0.9 mm, `split_barrels(4)` + `vias="full"`: S11 -18 / -17 dB at 25 / 30 GHz, openEMS (two meshes) -13 to -11 / -8.4 to -7.5 dB, Palace (FEM, round vias, two meshes and box sizes) -12.5 to -12.3 / -8.9 to -8.5 dB: two independent solvers agree, mom25d is wrong. S21 phase ahead of Palace by about 0.6 deg/GHz at every frequency (5 deg at 10 GHz, 12 at 20, 20 at 30): the via's delay is too short. S11 at 20 GHz -21 dB, Palace -20 dB. Scripts: `Engine/tests/data/ref_caged_via_openems.py`, `ref_caged_via_palace.py`. Shorted version: within 7 deg of openEMS to 30 GHz, five planes within 3 deg | Trust the match only while the via is shorter than about 0.23 guided wavelengths (length x f x sqrt(eps_r) / c; here 20 GHz); longer: 3-D solver window. Checked on this one geometry only. The phase error is there below the limit too. First suspects: the two ends, where line, pad and opening meet |
| **Ports on a line below its reference plane** (e.g. the bottom side of a board): fixed 2026-12-23 (D42) | Before: Z0 52 -> 38 ohm over 5-30 GHz, S21 up to +1.2 dB on a plain line, sum of S^2 up to 1.10 behind a via | Rerun models with ports on such lines; `z0_from="reciprocity"` is no longer needed for them |
| A via must attach to the cells **on both sides** if centred on a grid line (D15) | S11 != S22 by ~10 deg on a symmetric layout | `kind="tri"` or off-grid via centres |
| **Antipads are experimental** (D22) | Plate coupling errors with one frill ring | Use >= the default rings; validate |
| Without an inner plane in the stack, vias that end on an inner foil go to the ground plane | Wrong return path | Add the plane |

## Meshing

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Before 2026-10-15 `kind="tri"` meshes ignored `max_cell` in interiors (D37) | Old models: coarse pours; plane openings unresolved | Re-mesh old models; at the same `max_cell` N now grows (~45 % on a line section): choose `max_cell` for pours on purpose |
| Grid mesh staircases oblique copper | +0.9 mm electrical length on an 8.5 mm 45 deg line | `kind="tri"` |
| CAD slivers / near-duplicate points | Tiny angles, hanging nodes | Clean the DXF (close polylines, delete zero-length lines); copper snaps to 0.05 edge_cell |
| Wide pours cost many unknowns since the mesh fix (D37) | Large N from smooth pour interiors | `mesh(size=trimesh.graded_size(...))` (D38): fine near the lines, coarse far away; validated max |dS| 0.003 vs uniform on a line section |

## Size, memory and run time

- Adaptive sweep (D46): a resonance much narrower than the spacing of the solved points, and not visible at any of them, can be missed: use the default
  error 1e-3 or smaller, or give more `start` points. Compared with solving every point: 1-7e-3 in |S|, largest at the band
  edges, because the ports' line data are fitted to fewer points (`error` covers the interpolation only). Long lines need about two points per
  cycle of the round-trip phase.
- Dense solve memory ~48 N² bytes (three complex N x N matrices): ~22 k unknowns in 30 GB.
- H-matrix: memory, not speed, is the gain near N ~ 1e4; measured N = 30 554 (16 ports): 19 GB peak, ~49 min per
  frequency, the per-port GMRES solves dominate (before the new preconditioner of D43, which needs ~10 iterations at low frequency).
- FFT solver (`method="pfft"`, D43; `"auto"` takes it above 7000 unknowns, D50): needs numba; no shielding box. |dS| up to 3e-3 at 0.1 GHz (H-matrix
  5e-3), <= 1e-4 from 1 GHz. Tested to
  N 58 000; plane apertures: N 14 373, 6 662 of them in the opening, |dS| <= 2.4e-4 but hardly faster than the H-matrix (184-537 s per
  frequency: the opening's own block is stored in full).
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

## Fast solver for chip passives (`mom25d.skeleton`, D56)

| Limitation | Symptom | Do instead / check |
|---|---|---|
| Only via ports and the ports of `Structure`; no feed-line or gap ports, lumped elements, antipads, openings, `add_thickness`, shielding box | `NotImplementedError` | `Solver` |
| Vias are quasi-static, as with `Solver(vias="quasi-static")` (D53) | Coupling through stitched ground too high once the vias are longer than about 0.1 rad; a warning says so. Two lines in a stitched pour (coupling below -40 dB): within 1.5 dB of full-wave vias up to 0.02 rad, 4-8 dB off at 0.04 rad, 15-17 dB at 0.1 rad | On a chip usually small (two coupled lines, 300 um long and 9.5 um above ground: S changes by 0.004 at 100 GHz, 0.011 at 200 GHz); `chip.solve_dense(mesh, freqs, vias="full")`; boards: `Solver` |
| `SkeletonResult.error` is an estimate of the solver and interpolation error, not a bound, and says nothing about the mesh | At narrow resonances the true error can be 30 times larger, in tests still about the requested `accuracy` or below; a very narrow, weakly coupled resonance can be missed | Solve a few extra frequencies with `solve`; halve the cells once per kind of structure |
| Thick metal as sheets | C of two lines at a gap below the metal thickness several per cent off | More sheets and a narrower edge cell; compare with a 3-D solver once |
| Capacitor with a thin film whose larger plate extends only little beyond the smaller one; two conductors that overlap on a few micrometres at a distance below 1 um | C too small, e.g. by 18 % for 10 x 10 um with a film of 40 nm and a margin of 0.6 um on the default mesh | Mesh with `edge=0.3*um, cell=1.5*um, largest=2*um` (3 %) |
| Planes hundreds of micrometres wide without `ground=True` | Few, very long cells inside the metal, a warning | `ground=True`, or a smaller window |
| Two metals must not touch or overlap in height; a port needs a free way between its two metals | `ValueError` | Draw touching parts as one metal; port between two conductors at the same height: one metal and `minus_line` |
| Triangles are paired to quadrilaterals | On coarse board meshes up to 0.03 in S away from `Solver` on the same mesh | Finer cells; both converge to the same result (0.006 at 10 GHz with 0.2-mm cells) |

## Losses and materials

- No conductor roughness model; no frequency-dispersive eps / tan d.
- With losses, alpha is fitted freely: de-embedding noise can bias |S21| by 0.2-0.5 % (longer feeds help).
- Ground-plane loss model valid for k1 h << 1 (D13).

## Not modelled at all

Board edges; enclosures other than a rectangular box; part bodies; soldermask conformity on thick copper (a cover layer only); copper
roughness; coupled ports other than symmetric pairs; magnetic materials; nonlinear or active devices (only as S-parameter
blocks); thermal effects.
