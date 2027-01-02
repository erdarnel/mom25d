# mom25d — notes for continuing work

2.5D method of moments (MPIE + RWG) for planar circuits: conductors on any
interface of a multilayer stack over a ground plane (air or PEC top, solid
inner PEC planes), with vias between layers and planes. Pure Python/numpy/scipy. See README.md
for the formulation, API and validation table; this file records *why* things
are the way they are and the traps already hit.

**Before any model: read [LIMITATIONS.md](LIMITATIONS.md) and [ASSUMPTIONS.md](ASSUMPTIONS.md); add new failures to LIMITATIONS.md.**

## Folder layout (since 2026-10-04)

```
Engine/                  the solver: everything not specific to one model
  mom25d/                Python package
  tests/ (+ data/)       validation suite, openEMS reference scripts + data
  tools/                 generic CLIs: odb_import.py, odb_3d_view.py (+ template)
  docs/                  ODB++ spec (odb_spec_user.pdf)
  pyproject.toml
Models/<model>/
  geometry/              <model>.py: layout(), substrate() / stackup(), constants
                         (or the CAD input, e.g. an ODB++ .tgz)
  analysis/              scripts: mesh settings, sweeps, plots, page templates
  results/               what analysis writes (.png, .sNp, .html, .json)
Models/CLAUDE.md         notes for running and post-processing models
```

- Analysis scripts put `../geometry` and `Engine/` on `sys.path` themselves:
  `python Models/<model>/analysis/<script>.py` works from any directory
  without installing (an installed mom25d is shadowed by Engine/).
- Mesh settings stay in the analysis scripts (the notch's S-parameter and
  current-map runs use different meshes of the same geometry).
- Engine tests do not import Models (they build their own small layouts);
  only `test_sample_design_stack` reads the ODB++ sample from
  `Models/odb_rigidflex_sample/geometry/` (skipped if absent).
- A proprietary board gets its own `Models/<board>/`, which must stay out
  of any shared copy / version control (board exports and anything derived).

## Setup on a new workstation

```bash
cd mom25d/Engine
python3 -m venv .venv && .venv/bin/pip install -e '.[odb,tri,fast,dxf]' pytest   # numpy, scipy, matplotlib, shapely, triangle, numba, ezdxf
.venv/bin/python -m pytest -q        # 112 tests (2026-10-12: 13.5 min with other jobs running); must all pass before/after changes
cd ..
MPLBACKEND=Agg Engine/.venv/bin/python Models/notch_filter/analysis/vs_openems.py       # ~1 min
MPLBACKEND=Agg Engine/.venv/bin/python Models/notch_filter/analysis/current_density.py  # ~20 s, N=2417
MPLBACKEND=Agg Engine/.venv/bin/python Models/stepped_impedance_lpf/analysis/sweep.py   # ~8 min, N=3173
```

- shapely (>= 2) is only needed for ODB++ import (`Engine/mom25d/odb.py`,
  `Engine/tests/test_odb.py` skips without it). Core solver: numpy/scipy/matplotlib.
- `Engine/tools/odb_import.py` needs a board export (an extracted ODB++
  tree); pass its path. Its `cache/` directory is regenerable (so is the
  sample's unpacked tree + cache in `Models/odb_rigidflex_sample/geometry/`). Board exports, their outputs and anything derived from them
  stay out of the repo (proprietary).

- Do NOT rely on a distro scipy: on the original machine (Ubuntu 22.04 / WSL)
  system scipy 1.8 was binary-incompatible with numpy 2.2. Always use the venv.
- `Engine/mom25d/__init__.py` sets `OPENBLAS_NUM_THREADS=4` if unset. With OpenBLAS's
  default thread count (22 cores, WSL) dense LU was ~80x slower. If LU looks
  slow on a new box, benchmark thread counts first.
- `.venv/`, `*.egg-info`, `__pycache__`, `.pytest_cache` are machine-local;
  don't copy them. Everything else (incl. `Engine/tests/data/`) is needed.
- **Venv for the Google Drive copy** (on a drvfs mount):
  `~/venvs/mom25d` (Linux side, python 3.10, numba/shapely/triangle/plotly/
  pytest). A venv cannot live on the Drive mount (drvfs: no symlinks), and
  `pip install -e Engine` fails there too (setuptools cannot write its
  egg-info on drvfs: "Operation not permitted"). So the deps are installed
  directly and `site-packages/mom25d_drive.pth` holds the path of `Engine/`
  (= what an editable install does). Use:
  `cd Engine && ~/venvs/mom25d/bin/python -m pytest -q -p no:cacheprovider`;
  `~/venvs/mom25d/bin/python Models/<model>/analysis/<script>.py`.
  `~/mom25d` (+ its .venv) is the old flat-layout clone, stale since 2026-10-03.
  - 2026-10-05: `~/venvs/mom25d` was missing on the WSL box and was
    recreated (python 3.10, plain `pip install numpy scipy matplotlib shapely
    triangle numba threadpoolctl ezdxf pytest plotly`) WITHOUT the .pth:
    run the tests from `Engine/` (`python -m pytest` puts the cwd first);
    model folders outside this tree find the engine via the `MOM25D_PATH`
    environment variable (= this folder), set by the user's scripts / shell.
    Before changing the engine: back up `Engine/` (no version control yet;
    archives in `~/mom25d_backups/`).

## Layout of the code

Bare module names are in `Engine/mom25d/`.

| file | role |
|---|---|
| `greens.py` | single-slab Sommerfeld Green's functions gA, gV, gW; tabulated + cubic spline (used whenever the model is one layer) |
| `layered.py` | `Stackup`/`Dielectric`, `LayeredGreens`: TL-form kernels for every pair of metal levels; `SectionedGreens` / `make_greens` for stacks with inner planes |
| `integrals.py` | Dunavant 7/3-pt rules; closed-form ∫1/R and ∫(r'-r)/R incl. out-of-plane observers d (Wilton 1984) |
| `mesh.py` | `Layout` (rectangles, shapely polygons, `Port`s, `Via`s, `Pour`s), tensor-grid triangulation, RWG edges, port cuts, via attachment, `Mesh.quality()` |
| `edgefix.py` | edge correction (decision 68): `grow_edges` moves the copper-edge nodes outwards by `EDGE_GROWTH` x edge cell |
| `trimesh.py` | unstructured mesh (`kind="tri"`): structured port feeds + constrained Delaunay (Triangle) with `min_angle` |
| `freqinterp.py` | `FreqInterp`: Z filled at anchor frequencies, W = jw Z e^{+jk_e R} Lagrange-interpolated in between (`sweep(..., interp=)`) |
| `antipad.py` | `FrillModel`: via-through-plane antipads, ring-expanded aperture field, C / C_ff blocks |
| `bessel.py` | compiled J_n and the integral of J_0 for large arrays (decision 72) |
| `radial.py` | `Radial`, `radii`, `hankel_sum`: sums over the path at many distances, for the antipads (decision 109) |
| `uneven.py` | `UnevenField`: the part of an antipad's field that varies round the via (cos / sin m phi), decision 58 |
| `lumped.py` | component values (R, L, C, series, parallel, text, Touchstone, series_from_s2p) |
| `_fast.py` | optional numba kernels for the fill (`group_vals`, `scatter`, `far_entries`, scipy-identical spline lookup); used when numba imports and `MOM25D_NUMBA` != 0 |
| `hmatrix.py` | `HOperator`: cluster tree, ACA far blocks, exact sparse near field, dense via/antipad parts, GMRES with near-field LU (`Solver(method="hmatrix")`) |
| `network.py` | `innerconnect` / `connect` / `renormalize`, `Network` (+ Touchstone writer); `SweepResult.connect(model, pairs)` |
| `solver.py` | `assemble` (Z matrix incl. via rows/cols), `via_inductance`, `via_impedance` (per-section via A-term), `PortModel`, `fit_waves`, `Solver.sweep`, `SweepResult` |
| `analytic.py` | Hammerstad-Jensen / Kirschning-Jansen / open-end formulas (reference + initial β guess) |
| `dxf.py` | DXF import (ezdxf): closed polylines with bulges + circles per layer in metres, keyhole-slit cleanup, `outline` (closes seams between touching outline pieces), `split_by_vias` (signal vs stitched ground copper), `header_units` (report only) |
| `Engine/tests/test_dxf.py` | synthetic DXF (header cm, data mm): bulge arc area, keyhole -> interior ring, signal/ground split, outline seam (~3 s) |
| `box.py` | shielding box: `BoxTable` (smooth part of the periodic kernel), `BoxedGreens` (wraps the open kernels; via TEM and image terms, line voltage, calibration of wall ports), `add_box_terms` (fill, with `_fast.box_vals`) |
| `slotcal.py` | `LineEnd`, `SlotCalibration`: auxiliary lines cut from the layout round a slot port, series L and shunt C taken off (decision 94) |
| `sheetloss.py` | `SheetLoss`: copper loss of copper meshed as one sheet, both faces and edges (decision 97) |
| `apinterp.py` | `OpeningInterp`: blocks of plane openings from a few fills over frequency (decision 100) |
| `planeloss.py` | `PlaneLoss`: copper loss of the planes round openings, first order (decision 96) |
| `leakage.py` + `templates/leakage.html` | parallel-plate cavity leakage: `cavity_leakage` (per closed section: TEM power per via P_a = 1/2 Re(I_a* Z_TEM I), total, angular pattern, cavity voltage map), `leakage_case` / `leakage_view` (self-contained dark page: map + per-via table + polar + power budget). Lossless transition without stitching: cavity 93-97 % of 1-|S|^2 (rest = top radiation); resolution ~0.1 % P_inc per via (J0(ka) self term). Model: `Models/plane_transition/analysis/leakage_map.py` |
| `adaptive.py` | `adaptive`, `RationalFit`: adaptive frequency sweep (`sweep(adaptive=True)`, decision 46); tests `Engine/tests/test_adaptive.py` |
| `portfit.py` | line data of the ports smooth over frequency (`sweep(smooth_ports=True)`, decision 47) |
| `blockgmres.py` | block GMRES of the H-matrix / FFT solvers (decision 48) |
| `pfft.py` | `PFFTOperator`: far couplings by FFT, charges per triangle (`Solver(method="pfft")`, decision 43); tests `Engine/tests/test_pfft.py` |
| `rfpcb/` (+ `Engine/docs/rfpcb.md`, `tests/test_rfpcb.py`) | board workflow on top of the solver: `board.json` config, DXF reader (painting rule, PORTS / GAP_PORTS lines, outlines, drill spans), stack-up, line sections cut at the port lines with nearest-RF ground ownership, merged groups and a complete model, gap / pad / shared-pad / GCPW-feed ports, optional inner plane with DXF voids, quasi-static circuit cascade, N-port de-embedding + part insertion, H-matrix complete model (saves port waves), viewers, simulation-manager submission; CLI `python -m mom25d.rfpcb board.json check|circuit|sections|complete|submit` |
| `fields.py` | derived fields on display grids: `plane_currents` (image + via-driven + parallel-plate plane currents), `efield` (E on any height), `current_at_quad`, `Grid` |
| `view3d.py` + `templates/` | generic Plotly HTML viewers for any solved model: `model_view`, `current_view`, `field_view` (cut planes), `sparams_view` (N-port S pages from .sNp / arrays), `wave_cases` |
| `Engine/tests/test_fields.py` | kernels vs images / interface conditions, -Int E_z = line voltage, ground return current = -strip current, viewers write (~15 s) |
| `Engine/tests/test_thick.py` | thick metal: twin mesh / walls, thick microstrip vs 2D FD, H-matrix == dense, per-sheet loss (~30 s) |
| `Engine/tests/test_port_options.py` | struve nan repair, `Port(z0_from="reciprocity")`, `Solver(z0_recip_min=)`, current-only fit (`v_weight=0`) on an inverted strip over a dummy ground (~7 s) |
| `skeleton/` (+ `Engine/docs/skeleton.md`, `tests/test_skeleton.py`, `Engine/tools/skeleton_bench.py`) | fast direct solver for chips (decision 90): `structure.py` (chip -> mesh), `chipmesh.py` (`Mesh` with via currents centred on the via axis), `quadmesh.py` + `ladders.py` + `groundmesh.py` + `delaunay.py` (quadrilateral mesher), `cells.py`, `tables.py` (Green's functions, images), `tree.py` (plan), `kernels.py` + `linalg.py` + `nearpairs.py` (compiled loops), `correction.py` (residual, third order), `threads.py` (one BLAS thread per worker), `sweep.py` (adaptive sweep), `solver.py` (`SkeletonSolver`) |
| `odb.py` | ODB++ reader (features, symbols, surfaces, EDA nets, matrix, drill-layer vias), `find_ports`, `layout_from_copper`, `stitched_pour` |
| `Engine/tools/odb_import.py` | CLI: window + nets from ODB++ -> preview / sweep / .sNp (`--list-nets`, `--preview`) |
| `Models/*/geometry/*.py` | notch_filter, lpf (stepped-impedance, textbook sections), gcpw_pour, via_transition, plane_transition: `layout()` + `substrate()` / `stackup()` |
| `Models/notch_filter/analysis/current_density.py` | smooth (Gouraud) |J| maps + direction arrows, matched-port excitation |
| `Models/stepped_impedance_lpf/analysis/lpf_3d_view.py` | Plotly 3D HTML (true scale): trace + ground |J| in dB, checkboxes, freq select |
| `Models/stepped_impedance_lpf/analysis/ground_plane_current.py` | quasi-static ground return current J_gnd = -P_h * K of the LPF (2 freqs, ~1 min) |
| `Engine/tests/test_odb.py` | synthetic inch-unit ODB++ tree (incl. out-of-order surface hole) + solve |
| `Engine/tests/test_multilayer.py` | layered kernels vs slab / images, split substrate, stripline vs Cohn, via segments, top->inner transition vs openEMS (~45 s) |
| `Engine/tests/data/ref_multilayer_openems.py` | openEMS script for `transition_openems.txt` (~10 min) |
| `Engine/tests/test_open_bottom.py` | no ground plane (decision 89): stack upside down, distant ground plane, meshed plane vs solid one, H-matrix / FFT vs dense, thick rough copper with dispersion, what is refused (~30 s) |
| `Engine/tests/test_thin_layers.py` | stacks a few um thick: levels far apart beside a thin layer, number of wavenumbers at 1 GHz (~5 s) |
| `Engine/tests/test_planes.py` | inner PEC planes: sections vs separate stacks, parallel-plate via impedance, top -> via through L2 -> stripline with / without stitching (~40 s) |
| `Engine/tests/data/ref_plane_openems.py` | openEMS script for `plane_openems.txt` / `plane_stitch_openems.txt` (`SIM_DIR=` local tmp) |
| `Engine/tests/test_trimesh.py` | tri mesh: angle bound, port cuts, exact area, through line, notch vs openEMS, 45-degree line length, shunt via vs openEMS (~45 s) |
| `Engine/tests/test_gcpw.py` | GCPW ports: strip/via geometry, pour joins feed grounds, grouping, `port_grounds`, GCPW feeds vs openEMS (~50 s) |
| `Engine/tests/test_freqinterp.py` | Z interpolation: Lagrange window/weights, interpolated vs exact notch sweep (< 1e-3, exact at anchors), error report (~1.5 min) |
| `Engine/tests/test_edgefix.py` | edge correction and port voltage: node moves, Z0 against exact static values, thick bar (~40 s) |
| `Engine/tests/test_materials.py` | causal dispersion and foil roughness: formulas, loss and speed of a line, every part of the solver at one frequency (~15 s) |
| `Engine/tests/test_uneven.py` | uneven antipad field: radial transforms, two antipads vs the meshed openings of `aperture.py`, caged via through two planes vs Palace (~1 min) |
| `Engine/tests/test_antipad.py` | antipad frills: ring Hankel transforms, via split / unknowns, capacitance vs rings & hole size, trend vs openEMS (0.4 / 0.7 / 1.2 mm) (~2.5 min) |
| `Engine/tests/test_lumped.py` | lumped components: values / Touchstone, series & shunt R vs circuit, Woodbury == direct loading (2-port component), overrides, open gap, series C vs openEMS (~1 min) |
| `Engine/tests/test_hmatrix.py` | compressed solver: partition tiles Z exactly (random + grid points), matvec vs dense, S vs dense (GCPW + vias, + lumped C), auto method (~2.5 min) |
| `Engine/tests/test_fast.py` | compiled fill == numpy fill (dense GCPW + vias + loss, layered via transition, H-matrix matvec) to 1e-12 (~20 s) |
| `Engine/tests/test_network.py` | S-parameter blocks: interconnection vs ABCD cascade, renormalisation, `SweepResult.connect` + Touchstone round trip, attenuator `add_sparams` in a layout (~30 s) |
| `Engine/tests/test_vias.py` | via attachment, pour clearance/fence, shunt via vs openEMS (~35 s) |
| `Engine/tests/data/ref_vias_openems.py` | openEMS script for `via_shunt_openems.txt` / `gcpw_pour_openems.txt` (run in `~/opt/openEMS/venv`; ~5 + 10 min) |
| `Models/via_transition/analysis/transition_3d_view.py` | multilayer transition currents -> `transition_3d_data.json`; `transition_3d_template.html` (Plotly.js, `__DATA__` placeholder) -> `transition_3d_view.html` (~1.5 min) |
| `Models/plane_transition/analysis/plane_transition_3d_view.py` | 3D view of the inner-plane transition (L2 + antipad, stripline, stitching vias, antipad ring nodes): `plane_transition_3d_template.html` -> `plane_transition_3d_view.html`; artifact KbXzasNEzFdvmZ25po6K4v |
| `Engine/tools/odb_3d_view.py` | 3D view of any ODB++ board (copper layers at stackup heights from `ODB.stack`, outline, vias): `odb_3d_template.html` -> HTML. Board pages embed copper geometry: keep proprietary ones local. Sample (public ODB++ rigid-flex, 218k triangles, 7.8 MB, 27 s): artifact G8B625wjP7dNNdPFTWYMco |
| `Models/notch_filter/analysis/sparams_currents.py` | notch filter, port 2 terminated by matched / open / short .s1p blocks via `connect`: |J| maps from one solve (`sparams_currents.png`, ~30 s) |
| `Models/gcpw_pour/analysis/vs_openems.py` | via-stitched GND pour (GCPW) vs openEMS, ~5 min, N≈5000 |
| `Engine/tests/data/notch_openems.txt` | openEMS FDTD reference (MSL_NotchFilter tutorial: W=0.6, h=0.254, εr=3.66, stub 12 mm) |

Units are SI (metres, Hz); `mm`, `GHz` helpers exported. Time convention e^{jωt}.

## Hard-won decisions (don't undo without re-running the tests)

1. **Green's functions.** Asymptotic term c·e^{-jk̄r}/(4πr) is extracted with
   k̄ chosen so the spectral remainder decays ~k_ρ⁻⁵ (k_a² = (k0²+k1²)/2 for gA,
   k_v² = (εr k0²+k1²)/(εr+1), c_v = 2/(εr+1) for gV/gW). Path is lifted into
   the **first** quadrant (e^{jωt}), lift a = min(k0/2, 1/ρ_max) to keep
   J0(complex) growth benign. Integration is machine-precise; the only error
   source was interpolation: **linear interp gave 3e-4 errors, cubic spline
   gives 1e-7** — keep the spline.
2. **Line-voltage kernel gW~ = u0 tanh(u1 h)/(u1 D_TM)** (true −∫E_z dz, TM
   part, charge-driven). Using the scalar potential gV as "voltage" made Z0
   fall with frequency (gauge/A_z error ~(k1 h)², 3 % at 10 GHz). gW equals
   gV in the static limit (checked) and gives Z0 rising with f, as it should.
3. **Voltage sampling** is done half a cell on *both* sides of each cut and
   averaged: sampling on the cut gave a ±1.2 % even/odd ripple from the
   checkerboard triangle diagonals + piecewise-constant charge.
4. **Wave fit** (`fit_waves`): I = A e^{γs}+B e^{−γs}, V = Z0(A e^{γs}−B e^{−γs}),
   γ and Z0 shared by all excitations and all ports of equal width.
   - Fitting V together with I (weight `VOLTAGE_WEIGHT = 1`) is what makes β
     well conditioned when the fit window ≪ λ (I-only fit gave 2 % εeff error
     at 1 GHz).
   - **Lossless substrates: γ is constrained to jβ.** A free fit returned a
     spurious α≈0.28 Np/m at 10 GHz → |S21| = 1.0075 on a through line. With
     losses α is free, and that bias (≈0.2–0.5 % in |S21| near 10 GHz) remains
     — known open issue.
5. **Z0 normalisation between different-width ports** comes from reciprocity
   (`_reciprocal_z0`, TRL-style); the absolute level from the gW-based Z0.
   Using Hammerstad Z0 or gV-based Z0 violated unitarity by 1–2 %.
6. **Assembly speed.** numpy's batched `matmul` of complex × real (or
   non-contiguous complex) arrays falls into a pathological slow loop — it
   cost 45 of 70 s. Use `_cmatmul` (split real/imag) or `einsum`. Three
   interaction tiers (analytic+7pt < 3·size < 3pt < 10·size < centroid) change
   Z by <1e-6 relative. Z is symmetrised at the end (outer quadrature leaves
   ≤0.5 % asymmetry on adjacent pairs).
7. **Port defaults**: fit window margin = max(1.5 W, 4 h) from reference plane
   and gap; gap at W from the open end. Wide ports need longer feeds
   (error message reports the window).
8. The delta-gap feeds with open ends make the whole structure a closed
   resonator: raw delta-gap currents on unexcited feeds can ring. For field /
   current plots use `SweepResult.matched_currents(fi, port)` (needs
   `sweep(..., keep_currents=True)`); feed sections beyond the gaps are still
   unphysical.
9. **Plots:** the user wants smooth shading on 2D maps -- average triangle
   values to nodes (area-weighted) and use `tripcolor(..., shading="gouraud")`
   (see `Models/notch_filter/analysis/current_density.py`), not flat per-triangle colours.
10. **Polygons in `Layout`:** axis-aligned polygon edges become grid lines
   (merged into existing lines within `snap`, default max_cell/4); everything
   else is a staircase decided by cell-centre-inside tests. Port feed rects are
   added as rectangles so their edges are exact grid lines.
   **Trap (2026-10-10):** the default snap moves polygon edges by up to
   max_cell/4 (60 um at 0.25 mm cells). On a geometry-sensitive design (a
   broadside L1/L2 coupled-line bandpass filter, a few um matter) the grid
   then disagreed with the tri mesh by ~10 dB in worst return loss; with
   `snap=1e-6` the grid agrees with the tri mesh to |dS| ~ 0.1, the same as
   the tri mesh's own edge-cell refinement 0.03 -> 0.015 mm. Pass a small snap
   when edge positions matter.
11. **Geometry cache.** `AssemblyGeometry` (built once per `Solver`, reused
   by every `assemble` in a sweep) holds block order, near/mid/far masks and
   the closed-form near 1/R integrals. Z is bit-identical to the uncached path;
   fill at N=3173 went 17.4 -> 14.7 s/freq. Pairwise distances are NOT cached
   (~300 MB at N=3173, ~1 GB at N ~ 6000).
12. **Green's lookup stays on scipy CubicSpline.** A uniform-grid cubic
   Hermite table (numpy fancy indexing) was 1.7-1.9x *slower* at equal
   accuracy; beating it needs numba/C (done: decision 26 evaluates the
   same spline coefficients in compiled code).
13. **Ground-plane loss** (`Substrate.ground_loss`, default True): the
   ground's return current is J_gnd = -P_h * K (P_h = Poisson kernel of height
   h, image-doubled Biot-Savart, valid for k1 h << 1), and P_h * P_h = P_2h, so
   its dissipation is folded into the tabulated gA as + Zs/(jw mu0) P_2h(rho)
   (`GroundedSlabGreens(zs_ground=...)`), at no extra fill cost. Test:
   Z-term power == direct grid integral of |J_gnd|^2 (3e-6 rel). Effect on the
   50-ohm RO4003 line: conductor alpha +21 % at 2 GHz. Loss results with sigma
   (e.g. the ODB lost-power numbers below) were strip-only before this.
14. `fit_waves` (lossless) searches beta in 0.7-1.3 x the KJ estimate and now
   warns (RuntimeWarning) if the optimum lands on a bound.
15. **Vias** (top copper -> ground plane): one unknown per via (index
   n_basis + k, current flowing DOWN). Top side = half-RWG draining the
   triangles **inside the hole** (fallback: all cells touching the centre)
   with uniform charge; couples via gV like RWG charges. Vertical part:
   quasi-static partial L of via+image (2h wire, half the flux), no mutual
   L to horizontal currents (PEEC, Lorenz gauge). Traps hit:
   - Attaching to the whole pad (pad = W) stopped the strip current at the
     pad edge -> missing ~W/2 of line L each side -> via L_eff 0.019 vs
     openEMS 0.030 nH. Hole attachment: 0.029 nH, mesh-converged.
   - The via's top charge is not neutral, so the constant Im gV(0) gave a
     spurious ~0.09 ohm radiation resistance (lossless power 0.99 @10 GHz,
     0.97 @14 GHz). It is subtracted from the via-via block only (RWG
     charges are neutral, so cross terms are unaffected) -> 0.998.
   - Retarding the via A-term with homogeneous k1 made it worse (0.964):
     the thin slab radiates far less than a homogeneous dielectric. Keep it
     quasi-static (`via_inductance(..., k=0)`).
   - A via centred on a grid line must attach to the cells on both sides,
     or S11 != S22 by ~10 deg (a symmetric layout became asymmetric).
16. **Multilayer** (`layered.py`, all features take `layer=`):
   - Kernels: gA~ = V^h, gV~ = (V^e + k0^2 V^h)/kr^2 (normalised TL voltages,
     TE admittance u, TM eps/u), gW~ = sum_k dV^e_k/u_k^2. The +k0^2 sign was
     checked against the slab's closed form (a hand derivation had it wrong).
   - Leading term c e^{-jkR}/(4 pi R), R = sqrt(rho^2+dz^2): same level ->
     the slab's two-media c, k; cross level -> c from 2u e^{u dz} g~ at
     kr = 15/t_min, normalised with u (not kr) so air layers give exactly 1;
     gW with the source BELOW the observer has c = 0 (finite at rho = 0,
     only a tiny kr^-3 tail).
   - Single-layer models still go through GroundedSlabGreens (Solver.single)
     -> bit-identical S; the layered path on a split slab agrees to 3e-8.
   - Mesh: one shared tensor grid, separate nodes per layer (RWGs never
     join layers), tri_layer / layer_names. Assembly blocks are single-layer;
     near/mid/far use 3D centroid distance.
   - Vias are split into segments (Mesh.assign_levels, called by Solver with
     the stack order): connected = top, bottom, and in-between layers with
     copper at the hole. Segment inductance: Grover parallel filaments
     [z0,z1] + image [-z1,-z0]; equals the old 2h-wire/2 for z0 = 0. The Im
     gV(0) fix generalises to sum s_a s_b Im gV_ab(0) over end charges.
   - Ports on covered layers: beta search 0.7-1.8 x KJ (KJ with h = level
     height and eps averaged below underestimates eps_eff).
   - Fit windows: a 1.1 mm line with 6 mm feeds had a 0.8 mm window ->
     ~1-2 % eps_eff jitter (same on one layer). Use ~12 mm feeds.
17. **Pours** (`Layout.add_pour`) are resolved lazily at mesh time:
   region minus (all rects/polys/feeds/via pads).buffer(clearance, mitre);
   fence vias on pour.buffer(-(pad+drill)/2) rings at `via_pitch`. Pad
   circles are copper (`contains`) but add no grid lines. The pour shares
   the tensor grid -> unknowns grow fast; clip pours to a band.
18. **Inner PEC planes** (`Stackup(planes={"L2": k})`, `Layout.add_plane`):
   - A solid plane splits the stack into sections that do not couple. Each
     section is its own Stackup (`section_stack`: ground = plane below,
     cover = plane above) -> reuses the tested TL code; cross-section pairs
     are `_ZeroPair` and skipped in assembly. gW, `level_h`, `eps_below`
     and port margins / beta guesses are section-local (voltage to the
     plane below). Each section's ground loss is the plane below it.
   - Vias: segments are split only at layers they attach to (copper or
     `connect=` planes), so a via through an antipad is one unknown whose
     vertical current runs through several sections; segments ending on
     planes have no charge (`top_tris`/`bottom_tris` None, both for plane
     -> gnd stitching vias). Antipads are otherwise not modelled.
   - `via_impedance`: per section piece. Air top: unchanged quasi-static
     image L (bit-identical). PEC both sides (planes or a top="pec" cover):
     the image series DIVERGES (stacked collinear images = infinite wire,
     the radial parallel-plate line), so use modes: TEM w mu l_a l_b/(4d)
     H0(2)(k rho) + TM_n jw mu/(pi d) K0(q_n rho) c_n c_n. k from the
     series-averaged eps. Checked: full height = closed form, partial
     pieces = image series (differences between radii, 1e-4).
   - Checked that a lossless stripline gV has Im gV = 0 (no TEM pole in the
     charge kernel), so the radial-wave loss comes only from the TEM term
     -- no double counting with the Im gV(0) fix.
   - Planes are infinite: Re Z (TEM) = power escaping to infinity. Real
     boards have cavity resonances at the board edges; openEMS references
     need PML on all sides of the plane region to compare.

19. **Triangular mesh** (`layout.mesh(..., kind="tri", min_angle=20)`):
   - Port feeds stay structured strips (`_Feed`): cuts at <= s_edge, lines
     at the copper edges and edge_cell inside; `Mesh.port_cuts` replaces
     xg/yg in `cut_positions`, so PortModel/fit_waves are unchanged.
   - Rest: Triangle `pq{angle}a{max_cell^2/2}Y`. `Y` (no Steiner points on
     the outer boundary) keeps feed/region nodes shared = conforming; so
     the boundary must be pre-divided (s_edge = min(max_cell, edge_cell /
     tan(min_angle))) and region boundary segments lying on a feed use
     exactly the feed's nodes. `_check_conforming` refuses free edges
     inside copper (hanging nodes) -- RWG would silently cut the current.
   - Edge-offset constraint lines (copper.buffer(-edge_cell)) must run up
     to the feed (their ends become feed lines); stopping them short gave
     11 deg triangles at every junction.
   - Traps hit on real ODB++ copper: near-duplicate arc points -> nm triangles
     that collapsed in the node merge (non-manifold edges); micron steps at
     trace joins -> 0.7 deg slivers (boundary can't be refined with Y);
     snapped vertices 0.12 um from an automatic feed line -> a whole row of
     0.05 deg slivers. Fixes: set_precision(simplify(snap), snap) with snap
     = 0.05 * min(edge_cell, s_edge); tol >= snap; feed lines / region
     vertices closer than 0.15 * that are merged / snapped to feed nodes.
   - Isotropic angle bound was costly on Manhattan layouts (N x1.4-4: the
     grid's edge cells have aspect ~10). Fix: anisotropic edge band
     (`max_aspect`, default 5). Two Triangle passes on the same PSLG: band
     ("pYYQ", no refinement, interior marked as holes) and interior
     ("pq..a..YYQ", band marked as holes); YY = no Steiner points on any
     segment, so both share the band/feed nodes. Hole points of pass 1 must
     avoid closed loops inside the interior (drill hexagons) -- one landed
     in a drill and the interior was meshed twice (overlap check catches).
     Drill rings are hexagons (12-point circles cost ~40 % extra N on the
     GCPW pour). N vs grid: notch 1256/757, LPF 3369/3173, GCPW 4419/5068;
     on oblique board copper the tri mesh needed ~half the grid's N.
   - **shapely.set_precision attaches a precision model**: every later
     op (difference, buffer) then runs on that grid -> cut vertices off
     the feed boundary, and buffer(-snap) of an oblique 0.56 x 4 mm strip
     returned EMPTY (the whole line vanished from the mesh). Always
     set_precision(g, snap) then set_precision(g, 0).
   - Oblique ports (`Port.direction` = angle / vector; `u`, `n`, `point`,
     `local`, `corners`): cut_edges / PortModel / _Feed use (s, t) feed
     coordinates; axis-aligned ports keep bit-identical behaviour. Grid
     mesh refuses oblique ports. Rotation test: 0/17/30/45/60 deg identical
     to 5e-4 in S.
   - **The w/2.5 staircase of the grid is wrong for 45-degree traces**:
     +0.9 mm electrical length on a 6 mm diagonal (w/4: +0.16), lossless
     |S21| 0.98. The tri mesh is converged (-0.07 mm = mitred bends). On a
     board window with 45-degree traces this was a 20-50 deg S21 phase
     error at 15-35 GHz -- use --mesh tri for non-Manhattan boards.

20. **GCPW ports** (`Port(ground=CoplanarGround(gap, width, via_pitch, ...))`):
   - Side ground strips (+ fence vias on their centre lines, from s =
     pitch/2) along the whole feed, added by `add_port`. They are flagged in
     `Layout.ground_rects/ground_polys` and their vias skipped in
     `resolved_pours`'s "signal": otherwise an `add_pour` ending at the
     reference plane clears G around them -> the pour and the feed grounds
     do not touch (disconnected return path at the ref plane).
   - Port cuts / voltages stay on the centre strip only (cut_edges uses
     |t| < W/2), so PortModel and fit_waves are unchanged; the mode is
     single as long as the grounds are via-stitched.
   - Port groups key now includes `ground.key(h)`: a GCPW and a microstrip
     port of the same width are different lines (eeff 2.72 vs 2.86 on the
     test line) and must not share gamma / Z0.
   - ODB: `port_grounds` measures (left, right) gap and width of the pour on
     the window edge in feed coordinates (left = +t = u rotated +90 deg).
     Fence pitch default = median nearest-neighbour spacing of the pour vias
     drill = their median.
   - Check: pour stopped at the ref planes + GCPW feeds == pour everywhere to
     0.01 deg / 2e-3 in S; microstrip feeds on the windowed pour extract the
     microstrip line (Z0 50.6 vs 47.8 ohm) and miss openEMS by 0.2-1 deg
     more.

21. **Frequency interpolation** (`FreqInterp`, `sweep(interp=)`):
   - Interpolate W = jw Z exp(+j k_e R_mn) (R = 3D distance of basis
     centres: edge midpoints, vias at mid-span), not Z: removes the 1/(jw)
     of the charge term and the far-pair phase. Benchmarks (max|dS|, notch
     1-9 GHz): cubic / 2 GHz 2.4e-4, quadratic / 2 GHz 1.1e-3; on a larger
     (37 mm) layout k_e = 0 was similar in max but 5x worse in median.
     Defaults: cubic, k_e = sqrt(eps_eff) k0, step 0.35 c / (k_ratio D).
   - **Precision trap:** at 1 GHz the Z of the notch mesh has condition
     ~1e5, so a 2e-8 relative change of Z gave 3e-3 in the currents and
     5e-5 in S. Two sources: float32 distance R made exp(jkR) complex64
     (round trip not exact) -> R must be float64; complex64 anchor storage
     (1.7e-8) -> complex128 unless memory forbids.
   - **Via-via block: no phase extraction.** It holds the large Im gV(0)
     correction (decision 15), identical for every via pair whatever their
     distance; exp(+jkR) on it made that block interpolate to 0.6 % (GCPW
     line) / 6.4 % (a pour with 141 vias) while the RWG block was at 1e-8.
     Fixed by R = 0 for via-via pairs (-> 7e-11). `report_error` prints the
     error per block: one Frobenius norm is dominated by the via entries.
   - Window = anchor interval holding f, centred (monotone in f): the
     earlier "nearest anchors" window flipped back and forth and refilled
     evicted anchors (7 fills for 5 anchors).
   - Cost per interpolated point ~6 s at N 8980 (4 complex matrices +
     phase, row blocks) + LU 15 s, vs fill 82 s. Gain is small at N ~ 2000
     (solve + combine ~ fill), large at N ~ 9000.
   - The sweep ETC counts the remaining anchor fills separately (they come
     in bursts; the plain average said 320 min after the first point).

22. **Antipads** (`add_via(antipad=)`, `antipad.py`, experimental, 2026-10-03):
   - Formulation: close the hole, put M = E x n on the aperture (+M above,
     -M below), axisymmetric E_r = -dU/dr with U on `FRILL_RINGS` (8)
     piecewise-linear rings (geometric nodes a..b, ring 0 = 1 for r < a).
     Via split at the plane (two segments, no charge there). Testing H
     continuity: circulation of H at the plate = conduction (via, ring 0
     only) + jw x induced plate charge inside the loop -> couplings to
     charges via Phi_j = Int sigma_1 w_j (sigma_1 = TM current into the
     plate short per unit source, normalised so the static half-space case
     gives -e^{-kh}), vertical via currents in closed sections via modal
     E_z^A, rings' capacitance Int eps0 k^2 y_in w~_i w~_j J0 k dk / 2 pi.
   - **Sign trap:** Z = -<f, E(J)>, so the frill enters the current rows as
     -C V; with +C the hole made |S11| drop to 0.06 and the S21 phase 18 deg
     off. Symmetric system [[Z, -C], [-C^T, -jw C_ff]].
   - **Quadrature trap:** the ring Hankel transforms must be exact on the
     real axis (closed form with Struve H0/H1); a 24-pt Gauss rule cannot
     follow J0(kr) up to k = 400/a and gave capacitances of 63 000 fF.
   - **One ring (coax log profile) is not enough** when b - a is not small
     next to the layer heights (b 0.35 > H 0.254): capacitance did not fall
     with hole size. 4 rings: 61.6 / 48.9 / 45.5 fF for 0.4 / 0.7 / 1.2 mm
     (8 rings within 2-4 %).
   - Zero-thickness plane: gap capacitance grows only like ln(1/gap) as
     b -> a, so a 2 um clearance does not short the via (|S21| 0.94 @9 GHz
     vs 0 with connect=). Plate thickness is not modelled.
   - vs openEMS, refined FDTD mesh (`fine20` files; stitched, 15 GHz):
     0.7 mm: S21 phase within 2.2 deg, |S21| 0.011, |S11| 0.28 vs 0.22.
     0.7 -> 0.4 mm: S21 -5.4 vs -6.5 deg, |S11| 0.37 vs 0.38 (the normal
     FDTD mesh gave -8.7 deg / 0.43: one cell across the 50 um gap, not
     converged; refinement moved openEMS 3.7 deg toward the model).
     0.7 -> 1.2 mm: +6.5 vs +4.1 deg, |S11| 0.17 vs 0.05 (openEMS converged
     here: normal 0.057). So large holes (b >> pad) overshoot: only the
     m = 0 aperture mode; a hole extending under a trace makes its L2
     return current detour -> cos/sin phi modes (magnetostatic coupling to
     horizontal currents) are the next step if large antipads matter.
     (Done: decision 58; +3.6 deg, |S11| 0.11.)
     Note: without the antipad model the 0.7 mm S21 phase is closer (0.9
     deg) but |S11| worse (0.33 vs 0.22).
   - Refined openEMS references (`ref_plane_openems.py plane_stitch <anti>
     1e-4 20` -> `*_fine20_openems.txt`, ~35 min each, 8.5 M cells):
     `fine` (third-rule spacing) 20 um + third-rule lines at drill / pad /
     antipad radii + 10 z cells per layer. A first attempt overlaid a
     uniform 20 um box on the existing lines: 3 um cells (3.6x smaller dt)
     and, with an exact z grid, a transition that did not conduct (|S11| =
     1, energy stuck at -6.9 dB) -- deleted.
   - Speed (2026-10-04): `FrillModel.blocks` 2.6 -> 0.3 s per frequency
     (one 0.7 mm antipad, 4 rings; C, F identical to 4.5e-16). The path has
     ~22k points (real-axis tail to 400/a for the ring self terms), only
     ~1200 of them complex: complex `jv` only there, real `j0` elsewhere
     (5x cheaper). `_charges` drops points where the level -> plate
     transfer |sig| ~ exp(-k dz) < 1e-16 max (~90 % of the tail). Ring
     transforms are computed once per (frill, side) and share J0 / J1 /
     Int J0 (Struve) values at the node radii between rings (28 -> 10
     Struve evaluations of the whole tail). Antipad tests 53 -> 19 s.

23. **Lumped components** (`Layout.add_lumped`, `add_component`, `lumped.py`):
   - Geometry: a bridge Port (a -> b, width) meshed as a structured feed
     strip (trimesh `ports` list + grid lines at 0, s_gap, length); the
     delta gap at its middle is an internal port; l = -sgn * edge_len
     (current a -> b), `Mesh.lumped_vectors`.
   - Loads: Z_L across a gap adds Z_L l l^T. Solve [E | L] with one LU,
     then x = Xe - Xi D (I + L^T Xi D)^-1 L^T Xe (Woodbury variant valid for
     D = 0; D may be a full N-port Z-matrix). Open gaps: D = 1e12 ohm.
     Checked == direct (Z + L D L^T) solve to 5e-11.
   - `sweep(values={name: value})` overrides; text values parsed by
     `lumped.parse` ('R 10 + L 0.5n', 'C 1p || R 1k').
   - ODB: `odb.components` parses comp_+_top/components (CMP, PRP VALUE /
     TYPE, TOP pins with net index into eda/data NET order, UNITS line);
     `component_value` reads '3.3Kohms', '100nF', '4R7', '22p' (bare
     numbers only for R -- '70' on an inductor is ambiguous);
     `place_components` bridges 2-pin parts whose pins are on the modelled
     copper inside the window (width 0.8 x narrower pad, measured across
     the bridge). On the public sample: 500 two-pin parts, 285 with a
     readable value (most others have an empty VALUE).
   - Validation: series R (grid & tri) and shunt R via a grounded pad vs
     the ideal circuit (< 1e-3 / 0.02); 1 pF vs openEMS LumpedElement 1.5-15
     GHz: |S21| 0.014, |S11| 0.017, 1.2 deg.

24. **Compressed solver** (`hmatrix.py`, `Solver(method=)`; auto above
   `Solver.HMATRIX_N` = 7000 unknowns or when 3 dense Z do not fit in 60 %
   of free memory; since decisions 50 and 74 only where the FFT solver does not suit):
   - Partition must be symmetric: split the cluster with the larger
     (diam, id) -- with ties broken by order, (a,b) and (b,a) split
     differently on regular grid meshes and far blocks applied with their
     transpose covered parts of Z twice (LPF |dS| 0.155). Test tiles Z.
   - Admissibility also needs distance >= ADM_SIZES (5) x the largest cell:
     on long thin grid cells a diameter-only test admitted pairs 2 cell
     lengths apart, where the 3-point rule is wrong (LPF |dS| 2.4e-3 ->
     1.3e-5). ACA tolerance and centroid vs 3-point did not matter.
   - Near blocks: per leaf, test triangles of its unknowns vs source
     triangles of all neighbour-leaf unknowns with the dense tiers
     (`AssemblyGeometry(blocks=False)` skips the O(N^2) dense setup);
     entries outside (leaf rows) x (neighbour cols) are dropped.
   - Far: blocks with a side <= 64 stored dense; ACA rank cap min/3.
   - **BLAS threads:** mom25d's OPENBLAS_NUM_THREADS only works if numpy is
     not imported yet; otherwise OpenBLAS ran on 22 threads and a 400 x 200
     complex matvec took 2.7 ms instead of 21 us (far matvec 666 -> 5 ms).
     `__init__` now also calls threadpoolctl.threadpool_limits (new
     dependency). This affected every earlier benchmark that imported
     numpy first.
   - Preconditioner: LU of near couplings within PREC_SIZES (6) cell sizes:
     full near LU 6.1 s / 107 its, 6 sizes 3.7 s / 187 its, 3 sizes 0.8 s /
     3103 its (GCPW N 4419, 3 GHz). Full near LU at N 10155 took 99 s.
   - N 10155 (GCPW 40 mm, 208 vias): |dS| 3.1e-6 vs dense; per frequency
     H 274 / 164 s vs dense ~120 s (fill 90 s + LU 20 s): equal-ish speed,
     36 / 20 % of dense storage at 3 / 9 GHz. GMRES 142 its at 3 GHz, 28
     at 9 GHz (low-frequency conditioning).
   - N 25397 (GCPW 120 mm, 528 vias; dense Z alone 10.3 GB): 519 s at 3
     GHz (far 214, near 61, vias 41, LU 17 s, GMRES 334 its), 230 s at 9
     GHz (27 its); 19 / 9.4 % of dense storage, ~7 GB peak. |S21| 0.9289 /
     0.8572 = (40 mm dense result)^3 0.929 / 0.858.

25. **S-parameter blocks**: (a) `SweepResult.connect(model, [(port, k)])`:
   network algebra after the sweep (renormalise to the block's z0,
   interpolate its S, join ports with the sub-network formula; == ABCD
   cascade to 1e-10). (b) `Layout.add_sparams(name, file, [(sig, ref)...],
   width, ground_pad=)`: gaps sig -> ref per block port + `add_component`
   (Touchstone Z-matrix as the Woodbury load); optional square pad + via to
   gnd at each reference point. 6 dB attenuator between two line halves:
   |S21| 0.498-0.501 (1-10 GHz), |S11| 0.01 -> 0.11 from the pads / gaps /
   vias. `Touchstone.s(f)` gives interpolated S (data in `.s_data`).
   Trap in the test: the block's signal points must lie on copper (first
   attempt put them in the empty gap: S21 = 2e-4).
   (c) Currents with connected blocks: `Network.currents(fi, port)` solves
   for the incident 50-ohm waves at all layout / block ports (drive the
   chosen port, block S at connected pairs), converts layout waves to the
   line-referenced current waves A = (I + V / zr) / 2 (I = A + B, V = zr
   (A - B), zr = res.z0) and superposes the stored excitation solutions
   (`SweepResult.wave_currents`). Open / short at P2: I / V at the
   reference plane ~0 (fit of the feed standing wave, < 2 %).

26. **Compiled fill** (`_fast.py`, numba optional, 2026-10-04):
   - One kernel per (test block, source group) does distance + spline +
     inner and outer quadrature + RWG coefficients, writing vals[p, i, s, j]
     (parallel over source triangles: each writes its own slice); a serial
     `scatter` adds them into Z (two triangles share an RWG, so a parallel
     scatter would race). It writes into the Z[:nb, :nb] view directly -- a
     contiguous copy would cost another 16 N^2 bytes.
   - The spline is evaluated like scipy PPoly (binary-search interval,
     sum c[3-k] dx^k, end intervals extrapolate) -> Z identical to the numpy
     path to 1e-19 (single layer) / 1.5e-16 (layered); test_fast checks 1e-12.
   - `far_entries` loops over the flat (row, col) index: ACA asks for one
     row / column at a time, a prange over rows ran on one thread. `_aca`
     now keeps U, V in preallocated arrays (rank updates as matvecs); its
     Python loops cost as much as the compiled evaluator before.
   - Threads: default 8 (`MOM25D_THREADS`); 22 on the WSL box was 2x slower
     than 4-16. Threading layer OpenMP first (the installed TBB is too old,
     numba warned on every run).
   - Speed (GCPW + via fence, 5 GHz): dense N 3117 10.4 -> 1.2 s, N 7137
     43.7 -> 5.8 s; H-matrix N 4469 28 -> 3.9 s, N 7137 50.8 -> 6.1 s.
     Test suite 8 -> 4 min. Now dominant: dense LU, layered Sommerfeld
     tabulation, `potential_integrals` in the geometry setup (once per
     sweep); antipad blocks fixed separately (decision 22, last bullet).

27. **scipy struve nan** (`antipad._struve`, 2026-10-05): scipy 1.15's
   `struve(0, x)` returns nan exactly at some zeros of H0 (x = 25.7653728:
   a 0.95 mm antipad at 16 GHz). One nan in the closed-form ring spectra made
   the whole frill block nan and the sweep crashed in CubicSpline ("y must
   contain only finite values"). Isolated nans are replaced by the mean of
   the values at x -+ 1e-4 (error ~1e-9); bit-identical otherwise.

28. **Ports with an invalid line voltage** (2026-10-05). The line voltage is
   -Int E_z from the plane BELOW the strip. Where the strip's return is the
   plane ABOVE it, that is not the line voltage (path through the region
   below, A-term ~ (k d)^2): Z0 drifted 48 -> 23 ohm over 15-40 GHz and the
   V-weighted fit biased eps_eff by 3-4 %. Case: a board with open-air
   microstrip on BOTH outer layers, modelled flipped with a dummy PEC
   ground 1-4 mm under the lower outer layer (mom25d needs PEC at the
   bottom; the top side stays exact). Options (defaults unchanged ->
   bit-identical S on the reference models):
   - `Solver(v_weight=0)`: currents-only wave fit. Fine when the fit window
     is >~ lambda_g / 2 (the inverted line then matches the exact one to
     0.1-0.8 % in eps_eff); poor when the window << lambda_g.
   - `Port(z0_from="reciprocity")`: no scalar-potential prior for that port
     group; Z0 = coupling-weighted mean of Z0_j SI_ji / SI_ij over the
     "voltage" ports j (`_reciprocal_z0`, which now runs the old fit on the
     voltage ports only, `_voltage_z0`).
   - `Solver(z0_recip_min=c)`: reciprocity rows only for min(|SI_ij|,
     |SI_ji|) >= c. Needed because couplings to a badly de-embedded port
     (fit window in the near field of a stub / resistor 1.1 mm from the
     reference plane) were non-reciprocal by up to 0.28 at the band edges
     and, at weight |SI|^2 >> prior 1e-4, pulled a 79-ohm line voltage Z0
     to 90-116 ohm. A port's raw non-reciprocity is the first thing to check
     when such terms look odd: |S_ij - S_ji| per pair vs frequency.
   - Dummy-ground side effects: |S21| of a lossless 12 mm line 0.9976 vs
     1.0019 exact at 30 GHz (power into the air parallel plate), eps_eff
     insensitive to the air height 1-4 mm.

29. **DXF import** (`dxf.py`, 2026-10-05): from an HFSS layout export. Its
   header said cm for mm coordinates (pass `scale`, never trust
   $INSUNITS); planes had keyhole holes (zero-width slit -> make_valid +
   buffer(0)); the substrate came as two polygons whose shared edge did not
   union (a MultiPolygon -> code taking the largest piece silently dropped a
   third of the board from the plots): `outline(seam=)`. Vias are CIRCLEs;
   copper containing a via centre is ground (`split_by_vias`).

30. **Thick metal, Sonnet-style** (`Layout.add_thickness(layer, twin)`,
   2026-10-05): the layer's copper is meshed twice -- the twin level is a
   metal level of the Stackup one copper thickness away (thin air /
   dielectric layer), same section, nothing in between -- and joined by
   one side-wall basis per boundary edge.
   - Mesh (`_thicken`): the twin copies the layer's triangles (new nodes,
     same coordinates and vertex order; `twin_tri`, `twin_layer`), so
     ports, lumped bridges and feeds need no change: `cut_edges` takes the
     edges of both sheets (never walls), i.e. delta gaps and port currents
     span the full thickness.
   - A wall is a "bent RWG" (`Mesh.wall`, last `n_walls` bases): T+ = the
     boundary triangle, T- = its twin, same local vertex; the free edge
     slot of each triangle holds it, so charges, horizontal half-currents,
     fill, near/far tiers and current plots are the ordinary RWG code. Its
     vertical current l x (uniform over the l x h strip) couples only to
     other walls (`wall_impedance`: Grover filaments, self at the strip's
     GMD 0.2235 l, first images in the section's PEC planes, pairs within
     `WALL_CUTOFF` = 40 h; sparse) -- the via convention (no H-V mutual L).
     Loss Zs h l.
   - Chose bent RWGs over via-type segments: they keep the horizontal
     half-current in the edge triangle and stay in the compressed RWG
     block (via unknowns are dense rows in the H-matrix).
   - H-matrix far entries of walls use per-half kernels
     (`HOperator._eval_halves`; two levels per basis). Dense == H-matrix to
     2e-6 in S on the test line.
   - Loss: each sheet is one face of the copper, a slab of t/2
     (`Solver._zs`: zs per RWG basis; DC: 1/(sigma t) in parallel). On a
     50-ohm microstrip, alpha 0.415 -> 0.330 Np/m at 5 GHz (35 um).
   - Accuracy: 1.1 mm line on 0.508 mm eps 3.55, 2D FD reference (quasi-
     static, 4 um grid): t = 36 um dZ0 -1.116 ohm, d eps_eff -0.0409 (HJ
     -1.10 / -0.041); t = 0.1 mm -2.42 / -0.089. Two sheets: 89-91 % at
     35 um, 84-88 % at 0.1 mm (edge cell 0.03-0.08 mm). The rest is the
     side-wall charge between the sheets -- more sheets would close it.
   - Walls on different levels at the same x-y position (an L1 and an L2
     strip edge on one grid line of a Manhattan mesh, both levels thick) gave
     d = 0 in the filament mutual (0 * inf = NaN, NaN port z0). Fixed
     2026-10-10 in `wall_impedance`: pair distance floored at 0.2235 x the
     shorter wall length (the strip GMD the self term already uses). Tri
     meshes unchanged (|dS| 6e-8); test `test_coincident_walls_two_levels`.
   - Cost: N roughly doubles (first DXF board model 7.3k -> 15.4k, 1121 walls). The
     thin sheet pair also slows GMRES: 300 -> 200 iterations at 15-16 GHz
     vs 80 thin (falling with f, low-frequency-type conditioning); a
     loop-star / Calderon preconditioner (roadmap 4) would help most.
   - Green's tables: the thin layer sets t_min, so `_build_path` / the rho
     table get ~3x longer; still negligible next to the fill.

31. **Derived fields and generic viewers** (`fields.py`, `view3d.py`,
   2026-10-05; first built per model for one board, then moved here).
   - Grids: charges / currents are deposited on a dx / 2 grid that covers
     the display grid AND the whole mesh (`_extended`); clipping points into
     the border cells instead gave a ground current 30x too large.
   - Plane return current: the static Poisson-kernel image (-P_h * K) loses
     exp(-beta h) of a travelling wave's return current (9 % on 0.5 mm at
     5 GHz; ~18 % at beta h = 0.2): magnetostatics leaves out the
     displacement current. Use the retarded image of a homogeneous medium,
     -T * K with T = exp(-h sqrt(k^2 - k1^2)) by FFT (`_image`): within 2-3 %
     of the strip current, ~2.6 deg phase (inhomogeneous medium).
   - Via-driven plane currents: open sections I/(2 pi rho) h/sqrt(rho^2+h^2);
     closed sections without copper the TEM radial wave -jkI/4 H1(2)(k rho).
     Checked on a caged via transition: the segment currents are nearly constant
     along it, the cage returns ~half.
   - E field: formulation-C scalar potential (gV~ = (V^e + k0^2 V^h)/kr^2)
     at any height -- TL voltages inside a layer from its two interface
     values (sinh form, overflow-safe exponentials), dV/dz analytic, open top
     V_N e^{-u0 s}; leading static term c/(4 pi R) extracted (c = 2/(eps_a +
     eps_b) of the source level). Checked vs images (eps 1, < 2e-3) and phi /
     D_z continuity at a dielectric interface. -jw A and antipad apertures
     left out (~(k1 h)^2). -Int E_z dz under a strip = line voltage (gW) to
     8 %. Single-slab models are re-tabulated in the layered form.
   - Viewer traps: Plotly gl3d mixes depth order as soon as a trace in the
     scene has opacity < 1 (even hidden ones): coloured surfaces must be
     opaque; only the geometry view keeps see-through planes. Remove the
     axis spike lines (`showspikes: false`). Equal x / y scale needs fixed
     axis ranges + aspectratio from them. Plane meshes with the same holes
     are shared (`pmeshes`): 10 refined copies made a 7 MB page.
   - Field viewer: 0 dB = 99.9th percentile of |E| (point-charge peaks next
     to the copper otherwise set the scale); heights `gap` = dx/4 away from
     metal levels / planes, none inside thick copper. One board block: 193 x 211 x
     66 points, ~35 s per case, ~3.7 MB per case in the page.

32. **Series .s2p beyond the data** (`lumped.series_from_s2p`, 2026-10-05):
   vendor data often stop below the sweep (Murata GRM0225C1HR20: 30 GHz,
   sweep to 40 GHz); `Touchstone.s` raises outside the band. Default
   now: a series R(f) = R0 + R1 f, L, C fitted at f >= f_max / 6 (X by
   least squares on the relative error with scaled columns w/1e9, 1e9/w --
   unscaled, lstsq returned C = 1e47 pF) continues Z outside; in band the
   data are used as before. `parse` accepts a .s2p path, so `add_lumped(...,
   "part.s2p")` works. GRM0225C1HR20: C 0.2001 pF, ESL 0.149 nH, SRF 29.2
   GHz, |X| fit error < 0.1 ohm, continuous at 30 GHz.

33. **Plane apertures** (`aperture.py`, `Layout.add_aperture`, 2026-10-07):
   openings (slots, keep-outs) in solid inner planes. Closed with PEC, +M above
   / -M below on an RWG mesh of the opening (rim edges excluded), H continuity
   tested -> [[Z, B], [B^T, Y]], B = [D_up^T; -D_dn^T] (reciprocity per
   section). Kernels in the TL form of layered.py: J -> H at the plane
   G = h_a Rot - h_s Q(phi) (S0 / S2 of (I^h +- I^e)/2, static e^{-k dz} part in
   closed form); M -> H: dual of formulation C (g_e~ = y^e, g_q~ = (y^h + k0^2
   y^e)/k^2), assembled by `assemble` with gA = g_e, gV = g_q, times -eps0/mu0.
   Vertical currents: open sections static Biot-Savart + images; full-span vias
   in closed sections TEM H = k I/(4j) H1(2)(k rho).
   - Near J-M pairs (dz ~ cell size): fine rules (sub-triangles <= dz) in a
     numba kernel (`_fast.aperture_near`): 220 s -> 25 s on the test line;
     finer rules (dz/4, level 4) changed nothing.
   - **The opening needs its own fine mesh** (default min(max_cell, 2.5
     edge_cell), edge_cell / 2): with the layout's 0.3 mm cells a 0.6 mm slot
     under a CPW gap was +0.16 in eps_eff, 3 ohm low; 0.1 / 0.02 mm converged
     (0.05 / 0.01 within 0.05 ohm).
   - D is sparse: metal further than CUT_DZ (25) dz from the opening and
     entries < 1e-7 max are dropped (25 dz moved eps_eff 0.009 on the test
     line; raise it for accuracy). H-matrix keeps it as a sparse block (Zab).
   - The line voltage (gW, w.r.t. the plane below) ignores M and is not
     proportional to the true voltage over an opening: fit residual 1e-2.
     With apertures the solver defaults to v_weight = 0 (current fit; feeds
     >~ lambda_g / 2) and Z0 must come from an internal port (reciprocity,
     automatic) or Solver(z0=).
   - Validation (tests/test_aperture.py, 2-D FD tests/data/aperture_fd2d.py):
     GCPW 0.30/0.25 on 0.076 mm over a plane on 2 mm of air (slot carries the
     field): solid / slot half-width 0.2 / 0.4: MoM 36.6 / 72.5 / 109.7 ohm vs
     FD 35.6 / 71.6 / 109.8 (MoM ~1 ohm above FD already for the solid plane:
     via rows vs wall). Over a 0.079 mm PPW (L2-L3, vias connected): slot
     half-widths 0.05-0.45 track FD within the same ~1 ohm offset, except the
     slot edge under the ground edge (0.4): Z0 0.6-0.9 ohm low / eps_eff +0.02-0.03
     relative to no plane, where FD says ~0. Static via coupling gave +0.009;
     the TEM (H1) coupling is the consistent one (via_impedance is TEM too),
     FD has no PPW dynamics -- unresolved, openEMS check open.
   - Thick planes (lo, hi): one M shared by both faces collapses the opening's
     interior (E_z across the foil lost): 18 um L2 -> Z0 4 ohm low (FD: thickness
     <= 0.3 ohm). Disabled (ALLOW_SHARED_THICK). Proper model: M per face, the
     interior section (closed PPW, foil thickness) coupling them, vertical wall
     currents on the rim (E_z = 0 at the plate edge); not done.

34. **Robust runs and tuning support** (2026-10-12, `solver.py`, `morph.py`, `view3d.py`; tests
    `Engine/tests/test_robustness.py`). Motivated by a 600-evaluation MoM tuning of a hairpin filter on the
    shared laptop:
    - `Solver.sweep(..., checkpoint=path)`: an .npz (key = frequencies, N, node sums, values) written atomically
      (tmp + os.replace) after every frequency; a restart with the same key resumes, skipping done points
      (keep_currents solves everything again). Two OOM kills had cost 40 min and a 30-min sweep.
    - `Solver.memory_estimate()` (3 x 16 N^2 dense + FreqInterp anchors) and `sweep(wait_memory=s)` /
      `$MOM25D_WAIT_MEMORY`: wait for MemAvailable, then MemoryError; default 0 = warn only. The "auto" method
      choice happens at Solver() time, but other jobs grow afterwards.
    - `sweep` prints `PROGRESS k/n` after each frequency (simulation-manager ETC).
    - `Layout.mesh(kind="tri", like=old_mesh)` -> `morph.morph_mesh`: same triangles, nodes moved with the copper
      (vias rigid, edge nodes keep their segment parameter, interior nodes IDW^2 of the piece's edge nodes);
      checks orientation, half the smallest angle, free edges on the new boundary, area within 1 %; else a fresh
      mesh (`mesh.morphed`). Removes re-meshing noise (~1 dB RL between neighbouring designs) from FD / LM steps.
      Needs corresponding layouts (same polygons/vertex counts, rects, ports, vias; no pours / lumped / apertures).
      `Mesh._raw` keeps the pre-thickening triangulation for it.
    - Viewers: `theme="auto"|"dark"|"light"` (default `$MOM25D_THEME`, else auto) pins the colour scheme.
    Not done (open): per-piece mesh density (coarse ground band, fine strips — needs a per-piece edge band in
    trimesh); adjoint sensitivities (dS/dp from one transposed solve, using the morph node velocities).

35. **Internal ports: lossless dielectrics, aperture display** (2026-10-14, `solver.py`, `mesh.py`,
    `view3d.py`; tests `test_internal_ports.py::test_tand_floor_with_internal_ports`,
    `test_aperture.py::test_view_planes_show_apertures`). From
    validating gap ports on a uniform GCPW line (50 ohm class, thin sheet over a 0.2 mm low-loss
    stack, 20-38 GHz) against GCPW feed ports:
    - **Internal ports depend on tan d being exactly 0.** With every dielectric exactly lossless, S11 of the gap-port line was
      -7.7 dB; tan d 1e-5 gave -15.1 dB and the real 0.004 gave -15.2 dB (continuous), and the lossless results
      were non-passive at some frequencies. Feed ports did not change. Copper loss alone (sigma, tan d 0) did not
      help, so it is the dielectric (real-axis poles of the layered kernels), not the conductor. Root cause not
      found: the Woodbury load and a direct (Z + L D L^T) solve gave identical S. NOT a universal fix: with tan d
      1e-5 `test_via_port` turned non-passive (row sums of |S|^2 up to 1.066, |S33| 1.03), so the internal-port
      result depends on the kernel path (exactly lossless or not) in both directions. `Solver(tand_floor=1e-5)`
      is therefore opt-in (default None: unchanged); `Solver.lossless` keeps the user's value for the feed fit.
      Validate internal ports on a uniform line for the stack in use. Cause found 2026-12-23: decision 40; the
      floor is no longer needed.
    - Bridges that only touch the copper edges are fine: a gap port whose bridge ends exactly on the line end /
      pad edge gave the same S as one reaching 40 um into the copper (tri: identical; grid: within 0.2 dB at
      20 GHz), so no overlap is needed (a suspicion during the investigation, checked and dropped).
    - **Ground terminal of a gap port.** On the uniform line a gap port to a separate pad stitched to the ground
      plane, or to the coplanar pour across a slot at the line end with a >= 2 mm ground band, was passive and
      symmetric (|S11|-|S22| < 0.02, missing power within ~1 % of feeds). A narrow (0.95 mm) truncated ground band
      left one-via ground fragments that resonate (a 1.6 mm, one-via piece: a quarter-wave stub at 29 GHz) and
      made results look like port failures. Gap ports still carry the bridge/slot parasitics (S11 -10..-18 dB on
      a matched line): de-embed with straight reference lines (two lengths, reciprocal error box per frequency).
    - **Gap ports with an aperture ground plane did not work**: a line in an opening of an inner plane, port
      bridged to a patch stitched to the plane by short vias, gave invalid S even on a uniform line (70-85 %
      missing power lossy). Not resolved; see open items.
    - `view3d`: plane apertures are now cut out of the displayed planes (`_tri_poly(cut=...)`); before, planes were
      drawn solid and traces over an aperture looked as if they ran over metal.

36. **Vias through a plane opening** (replaced by decision 102) (2026-10-15, `mesh.py` `Mesh.via_open_crossings`, `solver.py`
    `via_impedance(open_seg=)`). A via that passes a plane level without connecting, at a point inside one of that
    plane's apertures, used to be split per stack section like a via through solid copper: its piece between the
    two plates got the closed-section TEM radial-wave impedance, whose real part is power lost to an infinite
    plate pair -- although the via sits in the opening. With gap ports whose stitched pads (and pad vias) lie over
    an L2 opening this gave 20-45 % missing power and gain at the top of the band on a uniform line. Now such a
    segment is one piece over its whole span (quasi-static partial inductance, image in the plane below), coupled
    only to other such segments; the opening's magnetic currents carry the coupling to the plates around it.
    Ablation on the uniform-line check (L2 plane close under a GCPW sheet, 1.3 mm opening along the line and under
    the port pads, 25-33 GHz, with decision 37): without this fix 18-36 % missing, |S| > 1 at 33 GHz, 3rd-length
    prediction |dS| 0.06-0.40; with it 3-10 % missing, S11 = S22 within 0.003, |dS| 0.007-0.06 (same line without
    L2: 0.05-0.09; with the pad vias over solid L2: 0.05-0.06). `leakage.cavity_leakage` skips these segments
    (their TEM power would not be physical).
37. **Triangle area bound never applied** (2026-10-15, `trimesh._fixed`). The interior pass passed its area bound
    as `a{amax:.6e}` ("a1.125000e-08"); Triangle reads only digits and '.', so the bound was 1.125 m^2 and the
    rest of the string became other switches. Every `kind="tri"` mesh in SI units had unrefined interiors (only the
    edge band and min_angle shaped them): copper pours and plane openings got triangles of 1-3 mm^2 at
    max_cell 0.15-0.2 mm. Copper results were mostly fine (pour currents are smooth; edges were refined); aperture
    magnetic currents under the line were not resolved at all. Now `_fixed()` writes plain decimals and
    max_cell holds. Models get larger at the same max_cell (a line section 3 647 -> 5 317 unknowns at 0.2 mm):
    choose max_cell for the pours deliberately. Full test suite (114) passes.
    - Open (done: decision 102): an opening over a whole model (all copper + 1 mm) does NOT reproduce the same model without the plane
      (gap-port line 1.5 mm: S21 phase -26 deg vs -100 deg, |dS| up to 1.08), while a 1.3 mm opening along the
      line is consistent (eps_eff 2.52 vs 2.52 without the plane). Large openings close (< 0.1 mm) to dense sheet
      metal are not yet trustworthy; check the aperture size range before using one (CUT_DZ / DROP, the
      M-M closed-section kernel, mesh grading are the suspects).

38. **Graded interior meshes** (2026-10-15, `trimesh._refine_to_size`, `trimesh.graded_size`, `Layout.mesh(size=)`).
    After decision 37 the interior bound applies everywhere, so wide pours cost many unknowns where the current is
    smooth (a 16-port board model went 30 554 -> 59 836 at max_cell 0.2 mm). `size=` takes a cell-size field
    (points -> metres, capped by max_cell); the interior is refined with Triangle's 'r' and per-triangle area bounds
    (no Steiner points on segments, so edge-band nodes stay shared) until every triangle is below 0.5 size^2.
    `graded_size(fine, fine_cell, max_cell, slope)`: fine_cell at the geometry `fine` (e.g. the signal copper
    buffered 0.5 mm), growing by `slope` per metre. Board model: 59 836 -> 33 261 unknowns (fine 0.15, max 0.8,
    slope 0.3); a line section 5 317 -> 3 826. Opt-in (size=None: unchanged). Accuracy: the line section's 2-port S
    (25-33 GHz) differs from the uniform 0.2 mm mesh by max |dS| 0.003 (fine 0.15 / max 0.8) and 0.003 (0.2 / 1.2).
    `add_aperture(size=)` grades plane openings the same way.

39. **Shielding box** (2026-12-23, `box.py`, `Layout.add_box` / `add_box_port`). Idea from arXiv:2605.18492; our
    spectral gA~, gV~ equal its S-matrix coefficients Z^xx, Z^yy, Z^xy to 2e-15, so only the lateral part is new. A
    mirrored basis function enters with minus sign per reflection, for current and charge alike. D = F - g is computed
    with the filter W(k) = e^{-u} sum u^n / n! (6 terms) applied to both the mode sum and the Sommerfeld integral: no
    slowly converging sums. Traps:
    - The filtered kernel varies on 1 / (2 E sqrt 6) near rho = 0: a table step of h / 2 left 9e-5; it has its own step.
    - Reference image sums must stay inside the open table's rho_max (cubic extrapolation looked like an error in D_W).
    - Copper edges on a wall carry half RWGs (`Mesh.on_box`, T- = T+, sign +1 = current into the wall).
    - No Im gV(0) correction for via pairs in a box (decision 15): mode sums already give a purely reactive Z.
    - Box-wall ports: shunt gap capacitance, so check lines with two lengths.

40. **Im gV(0) with dielectric loss** (2026-12-23, `solver._radiation_constant`). The correction of decision 15 read
    Im gV at rho = 1e-6 h. With a complex eps the 1/R coefficient is complex there, so the "constant" was
    Im(c) / (4 pi 1e-6 h): ~1e6 ohm times a matrix of ones in the via block, i.e. sum of via currents per level = 0.
    Now taken from the same stack without loss at rho = 0 (one Sommerfeld sum; equal to the old value to 1e-14 for tan d 0).
    It explains the open finding of decision 35 (internal ports depend on tan d being exactly 0): via port and gap-port lines
    now give the same S for tan d 0, 1e-5 and (within the loss) 0.004. Why it stayed hidden: the via tests were lossless,
    and fenced lines have vias in both directions (pair of fenced GCPW lines, 20 / 29 GHz: <= 0.1 dB change).

41. **Full-wave vias and split barrels** (2026-12-23, `viawave.py`, `Mesh.split_barrels`; default since decision 53). Two separate errors
    of the default via, which partly cancel in a shunt via on eps_r 3.66 below ~5 GHz:
    - *No coupling of the vertical current to the traces* (gV used where the voltage kernel gW belongs): with a dielectric
      the inductance L = Z0 |S21| / 2w rises with frequency (20.6 / 23.5 / 25.9 um x mu0 at 3.75 / 8.25 / 12.75 GHz; openEMS
      falls, 21.0-23.6 / 20.1-22.6 / 19.1-21.6). Zero in air. Fixed by `vias="full"`.
    - *Uniform current round the barrel*: under a through line the real barrel also carries current down its near side and
      up its far side. Shown by a magnetostatic surface model (air, long strip): full barrel 22.2, uniform 14.9, uniform +
      cos + sin 22.7 um x mu0. The disc attachment hides part of it (19.2). Fixed by `split_barrels(4)` (air: 24.3-24.5 for
      n = 4, 6, 8).
    - Antipads: the filaments share the barrel's frill (one conductor: one voltage, only the total current continues), and
      the linear functions couple to it through k^2 i - s at the plate (`plate_current`, `frill_columns`). Without the
      latter the barrel's charge between two planes was missing. Caged via shorted at the lowest plane, phase of S11 at
      30 GHz: ten planes 98 -> 77 deg, openEMS 65-71; five planes -139 deg, openEMS -134 to -147. 1.10 power gain seen on the
      two-port version comes from ports on lines below their reference plane (a plain line there shows it), not the via.
    Neither alone is right: use both. The openEMS bracket is the PEC edge on a mesh line / a third of a cell inside.

42. **Line voltage to the plane the line returns in** (2026-12-23, `Stackup.return_above`, `flipped_section`). Port voltages
    went to the plane *below* the level always. For a line under a close plane (bottom side of a board, far dummy ground below)
    that voltage is dominated by the parallel-plate field of the gap below: Z0 52 -> 38 ohm, |S21| up to +1.2 dB on a plain
    line. Now the side with the larger static capacitance per area is taken; the voltage to the upper plane is the ordinary
    kernel of the section upside down. The distance to that plane also sets the fit margin, the beta estimate and the port
    groups. Same line on top and bottom: Z0 53.8 / 53.6 ohm, |S21| within 0.1 dB. Unchanged for lines nearer the plane
    below, midway between planes, or in a shielding box.
    - Open (LIMITATIONS): with this port the caged via of decision 41 has S11 -17 dB at 30 GHz, openEMS -8.4 to -7.5 dB, Palace -8.9 to -8.5 dB.

43. **FFT operator and charge-consistent preconditioner** (2026-12-23, `pfft.py`, `HOperator.PREC_CHARGE`).
    - Profile first (N 7613, 3 GHz): the FFT-type matvec was 2 % of the time, 179 GMRES iterations with an LU solve each the rest.
      Cause: the preconditioner kept matrix *entries* by distance. A loop current has no charge, but only as a sum over
      RWG pairs; dropping some of them leaves a false charge term ~ 1/omega. Now the charge part is truncated by
      *triangle pairs*, div^T K div (K from the near fill, no extra integrals): 5-9 iterations at 0.3-10 GHz.
    - Same trap in the operator: with (exact - grid) stored per RWG pair the FFT needed 479 iterations at 0.3 GHz and had
      |dS| 4e-2. So Z = j w mu A + div^T K div / (j w eps0) with K kept as a triangle operator (sparse + grid); vias act through
      their pad charges in div and need no dense rows.
    - Grid: Lagrange interpolation at the 3-point-rule points, ORDER^2 nodes, pitch 0.4 x longest triangle edge, exact within 7
      cells. The error shows up in the port fit (line voltage from exact kernels against potentials from the grid), ~ 1/f^2:
      two-level via model, 0.1 / 0.3 / 1 GHz: ORDER 4 4.2e-2 / 4.1e-3 / 3.7e-4, ORDER 6 3.0e-3 / 3.2e-4 / 2.8e-5, H-matrix 5.1e-3 /
      5.9e-4 / 6.3e-5. Hence ORDER = 6.
    - Sparse LU in symmetric mode (MMD_AT_PLUS_A, no pivoting) has 3x less fill than COLAMD and is ~5x faster; checked with one
      solve, else pivoted.
    - Generated board (four GCPW lines, 483 vias, N 28 100, 8 ports; CPU shared with other runs), both with the new preconditioner
      and equal iterations: FFT 114 / 89 / 178 s, 6.8 GB; H-matrix 838 / 382 / 833 s, 17.9 GB at 3 / 10 / 30 GHz; |dS| <= 7.1e-5.
      The old preconditioner had not finished 3 GHz after 44 min.
44. **Via coupling averaged over both directions** (2026-12-23). The RWG block is 0.5 (Z + Z^T), i.e. outer / inner quadrature
    averaged; the via rows used the pad as test only. The two differ by ~0.3 % at neighbouring triangles, so a loop through a
    via kept a false charge / omega. Found because FFT (consistent by construction) and dense differed. Averaged: |dS| FFT - dense at
    9 GHz 2.9e-4 -> 1.5e-6.

45. **Thick metal in the FFT operator** (2026-12-24). A side-wall basis (decision 30) has its halves on two levels, so each half is a grid
    source of its own (`Rw` maps bases to sources); charges were per triangle already. Twin triangles share their stencil, so the
    grid error of the two sheets cancels in their difference.
    - Trap: the walls' vertical coupling reaches 40 copper thicknesses, possibly farther than the near pairs. Every entry of `near`
      gets the grid value subtracted, so it is kept apart and added afterwards (test at t = 0.1 mm: reach 4 mm, near 1.6 mm).
    - Thick microstrip (N 2688, 35 um), |dS| against dense at 0.1 / 0.3 / 1 / 3 / 8 / 30 GHz: FFT 2.7e-5 / 2.0e-5 / 6.5e-6 / 1.1e-6 / 1.1e-6 /
      5.9e-4, H-matrix 1.4e-3 / 3.1e-4 / 7.7e-5 / 8.3e-6 / 6.1e-6 / 4.9e-4; 16 iterations at 30 GHz.

46. **Adaptive frequency sweep** (2026-12-24, `adaptive.py`, `sweep(adaptive=)`). Set-valued AAA fit of all S entries (common poles, S(-f) = S(f)*).
    Next point: where two successive fits differ most, once they agree the middle of the widest gap. Ends after two predictions in a row
    better than tol. Only requested frequencies are solved.
    - Fit tolerance 3e-5, close to the solver's noise, not 0.1 tol: at tol 1e-2 a resonance with Q ~ 100 between the points was fitted away in 2
      of 10 trials (|dS| 0.12). At tol 1e-3: 34 trials on four models (4-13 start points), worst rational-fit error 1.2e-3.
      Port data fitted to fewer points add their own difference: 1-7e-3 in |S|, largest at the band edges (against all points solved). That is
      inside the port fit's own uncertainty: on a stub line, single-frequency and smooth fits of the same solutions differ by 0.5-1.3e-2.
    - Printed bandpass filter, thick copper, N 5196, 18-40 GHz: 24 of 89 points, |dS| <= 3.0e-3 (median 4e-4) against dense at every point with
      smooth ports; 2.1 min (FFT) against 12.2 min (dense with interpolated Z). With coplanar ground and 202 vias (N 10 069): 27 of 281 points in
      5.9 min; 7 points solved dense on the same mesh with single-frequency port fits: |dS| <= 5.0e-3. Board of N 28 100, 8 ports, 1-30 GHz: 27 of
      117 points in 16.5 min, 6.8 GB.
    - It needs S to be smooth: with single-frequency port fits the 60 mm line took 141 of 157 points, with decision 47 56.
    - Delay costs points: about two per cycle of the round trip through the longest path (60 mm line, 1-40 GHz: 27 cycles, 55 points).
    - A restarted sweep replays the same path from the checkpoint.
47. **Port data over all frequencies** (2026-12-24, `portfit.py`, `sweep(smooth_ports=True)`). gamma and Z0 of a feed are fitted per frequency from
    V and I. Where the standing waves of all excitations are alike (nearly total reflection) that is ill-conditioned: resonator at 6.4 GHz
    eps_eff 3.16 and 2.65 at neighbouring points instead of 2.90, |S11| 1.02. gamma / k0 and ln Z0 are now 6-term functions of f
    (Chebyshev-like + f^-1/2), weighted with the Hessian of each frequency's residual plus a floor of 1e-3; Huber weights; S again from the
    currents with these lines. Changes elsewhere: 2e-4 to 1.7e-3 median. Off for ordinary sweeps (results would change).
    - Band edges are the weak spot: 4-port board, first point (1 GHz, 5 mm feeds) |dS| 7e-3, largest singular value 1.001.
48. **Block GMRES** (2026-12-24, `blockgmres.py`): all ports (up to `BLOCK` = 16) in one Krylov space, left preconditioned, restart until the true
    residual is below rtol. Fewer steps (30 GHz: 44 -> 21) and cheaper ones: 8 vectors cost 2x (near products, numba) to 4x (LU) one vector.
    - A wider preconditioner does not pay at 30 GHz (N 28 100): reach 1.5 / 2 / 2.5 / 3 / 4 cells: 25 / 21 / 22 / 19 / 17 steps, but 30.3 / 29.6 /
      31.9 / 33.5 / 37.2 s in total. Kept at 2. The solve is now about a third of a frequency point.
    - Port voltages (`line_voltage`) use closed form / 3-point / centroid integrals by distance (`LV_NEAR`, `LV_FAR` = 5, 15 triangle sizes)
      instead of closed form + 7 points everywhere: 8.6 -> 3.0 s, |dS| <= 2.5e-5 (0.1 GHz), 5e-6 at 30 GHz. With 3 / 10 sizes: 1e-3 at 0.1 GHz.
    - Time per frequency after all of this (thin copper, 8 threads, no Z interpolation), dense / H-matrix / FFT: N 3720 3.7 / 7.3 / 3.7 s; N 4949
      7.2 / 10.2 / 4.7 s; N 7613 16.5 / 16.0 / 6.0 s, |dS| <= 1e-4. The FFT beats the H-matrix at every size and dense from N ~ 4000 (small
      models with many frequencies: dense with interpolated Z stays faster). N 58 062, thick copper, 3 / 10 / 30 GHz: 228 / 185 / 287 s before,
      182 / 113 / 127 s now.

49. **Differential and common-mode ports** (2026-12-24, `Solver(pairs=[("1", "3"), ...])`, tests `test_pairs.py`). The two feeds of a symmetric coupled
    pair carry two modes with different gamma; a single-ended fit per feed mixes them (residual 6e-2). The port samples are combined into
    V = V1 - V2, I = (I1 - I2) / 2 and V = (V1 + V2) / 2, I = I1 + I2 (power is kept, so reciprocity fixes Z0 as before) and each mode is a port group
    of its own; everything after that (smooth ports, adaptive sweep, currents) is unchanged. `S`, `z0`, `gamma` are then those of the modes;
    `renormalize`, Touchstone files, `connect` and `wave_currents` stay single-ended, `mixed_mode()` gives mixed-mode S.
    - 0.5 mm lines 0.15 mm apart on 0.254 mm: Zdiff / Zcomm against a 2-D static solution +2.0 / +0.8 % (edge cell 0.05 mm), +0.7 / +0.3 % (0.015 mm;
      single line +1.1 / +0.4 %), eps_eff within 0.6 %; residual 5e-4 / 3e-3, mode conversion 3e-6.
    - Without `pairs` S (50 ohm) of that 8 mm line is wrong by 0.05 at 2 GHz to 0.31 at 20 GHz, near-end crosstalk by up to 26 dB.
50. **`method="auto"` takes the FFT** (2026-12-24, `Solver._auto_method`, `pfft.near_share`) where it took the H-matrix, except when more than
    `AUTO_NEAR` = 15 % of the triangle pairs lie within the FFT's near range (7 cells of 0.4 x the longest edge) or numba is missing.
    s per frequency (5 / 1 / 10 / 30 GHz, the first with set-up), peak memory, FFT against H-matrix, same iterations:
    - near share 1.9 %, N 21 170: 44 / 27 / 34 / 47 s, 5.0 GB; 160 / 367 / 191 / 121 s, 15.5 GB. 7.2 %, N 23 232: 133 / 68 / 74 / 87 s, 13.3 GB;
      254 / 272 / 116 / 122 s, 16.1 GB. 8.6 %, N 15 593: 53 / 33 / 41 / 60 s, 7.5 GB; 132 / 240 / 97 / 74 s, 9.5 GB.
    - 12.6 % (printed filter, coplanar ground), N 11 136: 28 / 17 / 16 / 17 s, 5.8 GB; 71 / 61 / 43 / 26 s, 6.5 GB.
    - 19.5 %, N 8871: 33 / 18 / 18 / 23 s, 5.5 GB; 44 / 44 / 27 / 34 s, 4.9 GB. 23.1 %, N 12 028: 79 / 51 / 55 / 191 s, 11.6 GB; 286 / 89 / 48 / 56 s,
      8.6 GB. 72 %, N 8380: 66 / 41 / 41 / 42 s, 12.8 GB; 49 / 36 / 34 / 29 s, 4.5 GB. 39 %, N 20 170: killed at 30 GB; 14.5 GB.
    - Plane opening, N 14 373 (6662 in the opening): 184 / 537 / 469 / 245 s; 202 / 525 / 2649 / 188 s. 66 iterations at 1 GHz.
    - |dS| <= 2.4e-4 in all but the 72 % case (1e-3 at 30 GHz).
    - All of these had one copper level. With two (plane between them, or far apart) the FFT stopped on an assertion, found the same day: scipy's K + K.T
      drops exact zeros, and the near pairs of K were chosen without the height. Fixed; `test_two_levels_apart`.
51. **FFT on uneven meshes** (2026-12-24, `pfft.py`, tests `test_uneven_mesh`, `test_even_mesh_keeps_longest_edge`). The grid pitch was 0.4 x the longest
    edge, so a few large triangles made everything near. Now `cell_size(mesh)` sets it: the cell between the longest and the median edge with the
    lowest estimated time (`T_PAIR` per near pair, `T_NODE` per grid node, fitted to 14 runs).
    - Triangles larger than the cell are cut into n x n for the projection, a stencil per point (`_spread`, boxes of different size in `_Sources`).
      The exact integrals still use the whole triangle. Near: centroid distance <= near range + what each triangle reaches beyond a cell (`_extent`).
    - One cluster tree per size class (`_root`), else one large triangle makes a cluster of small ones near to everything.
    - Grid values of the near pairs are computed from the larger source of each pair and mirrored.
    - `integrals.potential_integrals` compiled (`_fast`, same numbers to 1e-12): the set-up of N 12 028 took 20 s, now 5 s. Used by all methods.
    - s per frequency at 1 / 10 / 30 GHz, peak memory; before (D50) -> now, H-matrix in brackets. |dS| to the H-matrix <= 1.6e-4 in all.
      - N 20 170, edges 0.25 mm median / 8 mm longest: killed at 30 GB -> 31 / 39 / 51 s, 4.6 GB (138-297 s, 14.5 GB).
      - N 8380, 0.26 / 7.5 mm: 41 / 41 / 42 s, 12.8 GB -> 15 / 15 / 19 s, 2.0 GB (36 / 34 / 29 s, 4.5 GB).
      - N 12 028, 0.30 / 4.0 mm: 51 / 55 / 191 s, 11.6 GB -> 22 / 26 / 27 s, 2.7 GB (89 / 48 / 56 s, 8.6 GB).
      - N 8871, 0.30 / 2.5 mm: 18 / 18 / 23 s, 5.5 GB -> 13 / 15 / 20 s, 2.0 GB (44 / 27 / 34 s, 4.9 GB).
      - N 15 593, 0.40 / 2.2 mm: 33 / 41 / 60 s, 7.5 GB -> 25 / 29 / 41 s, 3.1 GB (240 / 97 / 74 s, 9.5 GB).
      - N 23 232, 0.26 / 1.9 mm: 68 / 74 / 87 s, 13.3 GB -> 25 / 37 / 50 s, 4.7 GB (272 / 116 / 122 s, 16.1 GB).
    - Low frequency, N 8380 against dense at 0.1 / 0.3 / 1 GHz: 4.5e-4 / 1.1e-4 / 3.1e-5 (H-matrix 8.5e-5 / 1.3e-5 / 3.4e-6).
    - Plane opening (N 14 373) and printed filter (N 11 136): |dS| to the H-matrix <= 2.3e-4 (as before) and 4.7e-5.
    - `near_share` is 1-4 % on all of these, so `"auto"` takes the FFT; `AUTO_NEAR` stays as a guard.
52. **Full-wave vias in the FFT and H-matrix solvers** (2026-12-24, `hmatrix.py`, `pfft.py`, `viawave.py`; test `test_compressed_solvers_match_dense`).
    Asked for by an amplifier footprint whose coupling was 15-27 dB too high with the default vias; those give the same wrong answer in every solver.
    - The linear current function of each segment is an unknown of the operator (after the pulses, `nl_via`); `solve` adds and removes it. The dense
      solver eliminates it: the Schur update is a full matrix.
    - FFT: a via function is one more kind of `charge`: a point source on grid planes of its own (one per section, span and local function), seen by the
      triangles through the D kernels; near pairs exact. Charge space = triangles + via functions, the rest of the operator is unchanged. Via-via
      kernels stay a dense block. The D kernels fall off like 1 / distance only, so a cut-off is not possible; stored in full they made N 20 914 3x slower.
    - The preconditioner needs the via fields on the triangles near each via (`_via_kept`), else GMRES breaks down on caged vias.
    - `local_fields`: 7-point rule up to 12 triangle sizes (one point beyond 4 gave |dS| 2e-4 at 30 GHz, in the dense solver too).
    - |dS| to dense: amplifier footprint (N 5668, 184 pieces) FFT 1e-6, H-matrix 2e-6; board with 122 vias in 4 filaments (N 9237) 6e-6 / 1.9e-5 / 2.9e-5 at
      5 / 1 / 30 GHz; N 12 529 (668 pieces) 6e-6 / 2.2e-5 / 3.8e-5, 18-25 s and 2.9 GB against 62-71 s and 7.2 GB dense.
    - s per frequency at 1 / 30 GHz and peak memory, full against default vias, same mesh: N 20 914 28 / 45 s, 5.3 GB against 24 / 33 s, 4.7 GB;
      N 23 895 (884 pieces) 31 / 53 s, 5.3 GB against 36 / 53 s, 4.7 GB.
53. **Full-wave vias are the default** (2026-12-24, `Solver(vias="auto")`, `_auto_vias`; tests at the end of `test_viawave.py`). Reason: two lines
    in one stitched pour, coupling 2-34 GHz: quasi-static vias typically 18-25 dB above openEMS and Palace from 5 to 29 GHz and not passive (power sum
    up to 1.03), full-wave within 0.5-2 dB on average where the coupling is above -62 dB.
    - Barrels become 4 filaments, in place on the caller's mesh (`mesh.auto_split`; `mesh.whole_vias` = vias as drawn, used by the viewers;
      `unsplit_barrels()` for a later quasi-static Solver on the same mesh). A split made by the user is kept.
    - One filament: vias that pass a plane without connecting to it (`split_barrels(which=)`), and via ports.
    - Box: quasi-static with a warning (thick metal too until decision 60).
    - No linear function in a segment that passes a plane without an `antipad=`: its charge sat against a hole of the barrel's own size
      (|S11| 0.66 / 0.54 with 1 / 4 filaments at 15 GHz, openEMS 0.22, S21 phase 11-22 deg off).
    - Transition through one plane with a 0.7 mm hole, 15 GHz (tri mesh 0.15 mm), S21 phase minus openEMS and |S11| (openEMS 0.22):
      quasi-static +3.3 deg / 0.23, full-wave 1 filament +2.6 / 0.27, 4 filaments +5.0 / 0.30; hole not given: +0.6 / 0.28, +1.2 / 0.30, +2.5 / 0.31.
      Palace (`ref_plane_palace.py`) is within 0.3 deg of openEMS. So the match of such a via is not better than before, |S11| up to 0.02-0.04 higher.
    - Preconditioner (H-matrix): the cut of the via fields now also at the pads, else loops through vias keep a charge. 4 filaments, 0.5 GHz: 33 -> 8
      iterations, 0.1 GHz 210 -> 80 (FFT 8).

54. **Gap ports with a spread source** (2026-12-24, `add_gap_port(source="sheet")`, `Mesh._sheet_vector`; opt-in then, default since decision 55). Port vector int_R f . u dS / L over the
    open part R of the bridge (bridge minus the other copper of the layer) instead of the edge lengths of the gap cut; same for a uniform current. Nothing
    else in the solver changes, so it works with every method and with S-parameter networks at the ports.
    - Reason: two GCPW lines with gap ports, S11 at 20 GHz -19.9 dB (4 mm long) against openEMS -11.9 and Palace -13.3. The line itself was right
      (eps_eff from two lengths within 0.3 % of Palace); taking 20 fF off each port closed most of the difference. With the sheet source -13.8 dB.
    - rms of |dS11, dS21| over 5-30 GHz to openEMS / Palace: 4 mm lines 0.126 / 0.121 -> 0.058 / 0.068, 8 mm lines 0.150 / 0.135 -> 0.052 / 0.048 (linear).
      Halving the edge cells changes it by less than 0.01.

55. **The spread source is the default** (2026-12-25, `source="auto"` of `add_gap_port`, `add_lumped`, `add_sparams`; `mesh._open_gap`). "auto" is "sheet",
    or "delta" with a warning where no stretch of the bridge is free of other copper over its whole width; "delta" gives the old results.
    - One GCPW line against Palace, rms |dS11| / |dS21| over 5-30 GHz (linear), delta -> sheet: end gap 0.1 mm 0.070 / 0.073 -> 0.035 / 0.025; 0.2 mm 0.086 /
      0.081 -> 0.041 / 0.033; 0.5 mm (5-25 GHz) 0.11 / 0.11 -> 0.038 / 0.037; 0.127 mm laminate, edge cell 0.02 mm: 0.1 mm 0.056 / 0.022 -> 0.051 / 0.032, 0.5 mm
      0.098 / 0.059 -> 0.062 / 0.055. Resistor in the line: 50 ohm, 0.2 mm 0.037 / 0.047 -> 0.033 / 0.030; 50 ohm, 0.5 mm 0.044 / 0.061 -> 0.031 / 0.038;
      200 ohm, 0.5 mm 0.101 / 0.122 -> 0.029 / 0.038 (a finer mesh does not help the delta gap: 0.118 / 0.132).
    - The driven region must be a full-width stretch of the bridge without other copper. Decision 54 took bridge minus copper: with a bridge wider than its
      pads the bare copper beside a pad was driven too, a voltage round a closed loop (50 ohm: S21 0.996 instead of 0.667 at 1 GHz).
    - `rfpcb` stores the source with every result and refuses error boxes from another one.
    - 2026-12-31: what was left was Palace's mesh (order 2, 0.08 mm at the slots). 0.1 mm gap on the 0.127 mm laminate, today's code with edge cells of 0.02 mm, |dS11| at 5 / 10 / 15 / 20 / 25 / 30 GHz: 0.035 0.052 0.044 0.012 0.029 0.064; tetrahedra of 0.04 mm 0.015 0.024 0.023 0.012 0.007 0.026;
      0.027 mm (294 k) 0.009 0.015 0.016 0.010 0.003 0.016. It falls in proportion to the cell, as the charge at copper edges makes any mesh without edge correction do.

56. **Mesher: faces of the segment graph, not holes of polygons** (2026-12-25, `trimesh._faces`, `_offset`, `_split_at_nodes`, `_check_conforming`). Triangle
    fills everything the segments enclose unless a hole point says otherwise. Hole points used to come from the interior rings of the copper polygons; a
    clearance shut in by several pieces that touch in points only (a via pad tangent to the pour, after the snap to 0.05 edge_cell) is a ring of none
    of them. Both passes filled it: "overlapping triangles"; without `edge_cell` there is one pass and the clearance became copper silently.
    - Now every face of the segments is given to the band, the interior or neither (by the area it shares with them when its inner point lies near
      an outline, since feed nodes can move vertices by up to 0.15 edge_cell) and gets a hole point in the passes it does not belong to.
    - Segments are split at vertices lying on them: a clearance touching the middle of a board edge gave crossings by rounding and a segmentation fault.
    - GEOS 3.13.1 `buffer(-d)` now and then drops a piece or fills a hole (about 1 of 1000 random layouts; no error). `_offset` tests points just beyond
      the offset outline and falls back to cutting the strip along every segment (round instead of mitred corners).
    - shapely's `point_on_surface` can lie on the outline, where Triangle ignores it: then the centre of the largest inscribed circle.
    - Checks: triangles outside the copper, copper pieces left out. Random layouts (`tests/test_trimesh.py::_random_layout`): 112 of 4404 stopped with an error or
      crashed and 5 were wrong silently before; now 0 of 7800. 180 000 triangles with 3000 vias: 5.6 -> 5.9 s.

57. **Overlapping vias warn, they do not stop** (2026-12-25, `Mesh.warn_overlapping_vias`): barrels closer than the sum of their radii that share height. Pairs that
    overlap in any stack (same two layers, or both to "gnd") are told when meshing, the others by the Solver, which knows the stack order; once per pair and mesh.
    Stacked vias are fine. Shunt via 0.3 mm in a 0.556 mm line on 0.254 mm, |S21| at 20 GHz (linear): one via 0.117; two at 0.05 / 0.1 / 0.2 mm 0.111 / 0.090 / 0.335;
    touching (0.3 mm) 0.065. Same position: singular matrix (full-wave), largest singular value of S 2.3 (quasi-static).
58. **Uneven field in antipads** (2026-12-25, `uneven.py`, `mesh.FRILL_UNEVEN = (2, 2, 2)`, tests `test_uneven.py`). `antipad.py` lets the field of an opening be
    axisymmetric only. A line that runs over the opening to the via comes in from one side; for the part of the field that varies round the via the opening then
    acted as solid copper: too little inductance under the line, match too good, S21 phase ahead. An effect of the ends, so it is there for short vias too.
    - 16 more unknowns per opening: cos / sin(m phi), m = 1, 2, two radial shapes of the type E = -grad(R c) and two of E = z x grad(Q c). All blocks spectral:
      P (TM) and X (TE) potentials per shape, input admittances per side, transfer admittances between the plates of a closed section, neighbouring openings, traces,
      vertical currents. They do not couple to the rings of the same axis. (3, 3, 3) changes S11 by up to 0.3 dB, S21 phase by 0.4 deg.
    - **Trap:** P and X of a "Q" shape fall slowly with distance and their trace fields cancel only over both triangles of an RWG: cut off by whole basis functions.
      No cut-off any more (decision 109). **Trap:** a distance table with equal steps gets too coarse with a longer cut-off.
    - Palace, S21 phase error (deg) at 10 / 20 / 30 GHz, before -> now: 2 planes +7 / +13 / +18 -> +0.4 / +0.1 / +0.4; 5 planes +5 / +9 / +16 -> +0.1 / -0.3 / -0.3;
      10 planes +4 / +9 / +17 -> -0.1 / -0.6 / +1.0. |S11| error now up to 0.07 (linear), cause not known. One plane (openEMS, 15 GHz): 1.2 mm hole S21 +4.5 -> -0.7 deg.
    - Time: 10-plane test via 47 -> 54 s per frequency (busy machine); most of it was and is the ring spectra (`_struve`), computed anew for every section.
    - The old result: `mom25d.mesh.FRILL_UNEVEN = None` before meshing.
59. **Shapes of the uneven field, ring spectra shared** (2026-12-26, `uneven.radial_q`, `mesh.FRILL_UNEVEN = (2, 1, 4)`, `FRILL_RINGS = 8`, `FrillModel.ring_spectra`). Rest of the |S11| error of decision 58.
    - Even / odd excitation of the test via: the capacitance is right, the series inductance 40 pH too small, the same for 2, 5 and 10 planes, so it sits at the two ends.
    - Cause: the "h" shapes Q = cos(j pi t). The field along the rim falls like sqrt(1 - t), the slope of a cosine like 1 - t: 2 / 5 / 18 cosines leave 39 / 30 / 26 pH. Two functions with
      Q' = t sqrt(1 - t) and t^2 sqrt(1 - t) added to 1 and cos(pi t): 25 pH. One "e" shape is enough. m = 3 adds up to 0.005 in |S11|, left out.
    - Check: `test_against_meshed_openings` (independent kernels), largest difference 0.145 / 0.074 / 0.045 with aperture cells of 0.1 / 0.07 / 0.05 mm.
    - **Compare like with like:** the mom25d board has a ground plane 2 mm below the bottom line; Palace needs it too (`--gnd=2`). Palace's port phase is off by 2.6-3.1 deg per 9 mm of feed at 20-30 GHz (straight-line gate).
    - **The numbers of decisions 41 and 58 for caged vias are with `split_barrels(4)` by hand;** `vias="auto"` keeps one filament there (decision 53), which gives the better |S11|. Four filaments: phase per plane within 1 %, |S11| worse;
      one filament: phase per plane 2-4 % low (capacitance), so 3-4 deg after 10 planes. Why four make the inductance too small is not known.
    - Time per frequency (4 threads): 2 / 5 / 10 planes 7.2 / 12.5 / 27.3 -> 5.6 / 7.2 / 11.4 s.

60. **Full-wave vias with thick metal** (2026-12-26; tests `test_thick_stitched_line_pair_vs_palace`, `test_via_between_thick_levels_vs_palace`, case "thick" of
    `test_compressed_solvers_match_dense`; references `ref_thick_pair_palace.py`, `ref_thick_plane_palace.py`). It was refused only because it had not been checked: the via kernels are
    taken at every metal level, twins included, and a side wall sees them through the charges of its two halves. No new kernel.
    - Stitched pair, 35 um, near / far end coupling minus Palace at 5 / 10 / 15 / 20 / 25 GHz: +0.3 -0.4 +1.5 -0.4 -1.6 / +0.6 +0.7 +1.0 +0.1 -0.2 dB; quasi-static vias 14 to 34 dB too high from
      10 GHz up. At 30 GHz +2.7 / +12.1 dB, next to a resonance of the pour, with thin copper as well (+1.9 / +13.1 dB).
    - Via through a 0.7 mm opening between two thick levels, S21 phase minus Palace at 15 / 20 / 30 GHz: 35 um -0.2 / -0.5 / -1.6 deg, 70 um +0.5 / +0.5 / +0.4 deg; |S11| within 0.05.
    - **Left out: the mutual inductance of the vertical wall current** with vias, traces and antipads. Tried with the exact kernels (a wall as a pulse of `SectionKernels`; its self term agrees with
      `wall_impedance` to 0.1 %): S21 phase -0.5 deg at 15 GHz, -1.9 deg at 30 GHz, couplings 0.0-0.8 dB, not closer to Palace (70 um, 30 GHz: +0.4 -> -2.8 deg). A wall - antipad term must not contain the field of the
      wall's end charges: they are RWG charges already (with them |S11| at 9.5 GHz 0.133 -> 0.084, Palace 0.132).
    - The linear function of a via piece inside the copper (between the two sheets) stays: without it the phase is 0.7-1.4 deg further ahead.
    - |dS| to dense, N 1943 / 4262: H-matrix 2.2e-4 at 0.1 GHz, <= 4e-5 above; FFT 1.1e-3 at 0.1 GHz, <= 9e-5 above. N 28 591 with 295 vias, FFT, 3 / 30 GHz: 161 / 98 s, 7.7 GB (quasi-static 65 / 65 s, 6.2 GB).

61. **Preconditioner kept between neighbouring frequencies; one BLAS thread for small blocks; no false stall in GMRES** (2026-12-26; `HOperator.REUSE`, tests
    `test_preconditioner_of_a_nearby_frequency`, `test_gmres_goes_on_when_only_the_preconditioned_residual_dropped`). H-matrix and FFT solvers.
    - Kept while the frequency is within a factor 1.2 of the one it was made at and while the extra iterations cost less than set-up and extra iterations per use so far; made anew if a block needs more than twice
      the iterations (+ 10) or misses rtol. The tolerance is the same: |dS| <= 5e-9 (4 sweeps up to 2-32 GHz). When it is dropped depends on run times, so the last digits can differ from run to run.
    - Iterations with that of f0 at f0 x 1.02 / 1.1 / 1.2 / 1.4 / 2: 8 / 10 / 12 / 13 / 19 instead of 6 (FFT, N 18 130, 1 GHz); 16 / 22 / 24 / 40 / 72 instead of 15-20 (H-matrix, N 3125, 20 GHz).
    - Thick-copper board, FFT, N 18 130, about 20 GHz: 26.0 -> 21.7 s per frequency, 4.7 -> 5.0 GB; three jobs at once 53 -> 37.5 s. No gain at N 3000 (set-up < 0.2 s).
    - **BLAS threads:** SuperLU and the far blocks (ACA) make thousands of small products. The threads of several jobs wait for each other: far blocks at N 3125 1.5 s alone, 17 s with two jobs; now 0.9 / 1.1 s.
      Per frequency 6.0 -> 4.7 s alone, 20.3 -> 5.5 s with two jobs. numba threads above the number of cores (4 jobs x 8 on 22) still cost as much: set MOM25D_THREADS.
    - **False stall:** `block_gmres` gave up if |r| had not halved in a cycle, the first one included. That one ends at |prec(r)| <= rtol |prec(b)|, where |r| was still 0.64 |b| (via through a 0.7 mm opening, H-matrix,
      14 GHz, neighbours fine): "GMRES did not converge (6 iterations ...)" though the matrix is well conditioned. Judged from the second cycle on now: 14 iterations.

62. **Near couplings of the FFT operator interpolated over frequency** (2026-12-26; `nearinterp.py`, tests `test_near_couplings_*` in `test_pfft.py`). Sweeps of 8 or more frequencies and adaptive sweeps.
    - near / omega (magnetic) and the charge integrals K, each a polynomial through stored fills (complex64). With omega^2 gA, as in FreqInterp, two more fills are needed. K keeps loops free of charge.
    - **Error known at every frequency:** the integrals are linear in the kernels, so the same polynomial is tried on 4 pi r gA and 4 pi r gV (the exact ones are there anyway) up to the reach of the near pairs. Above
      `TOL` = 1e-4 the frequency is filled and stored. |dS| against that error, 2-32 GHz, N 6754: 4 / 5 / 6 / 8 fills 3e-4 / 1e-4 / 6e-5 / 2e-5 at 2e-3 / 5e-4 / 9e-5 / 1e-5 (the last is the noise of the kernel tables).
    - |dS| <= 9e-5 against exact fills (thick copper 1-31 GHz; two levels 0.2-30.2 GHz 8e-6; N 18 130, 20-25 GHz 5e-5): below the operator's own error to dense.
    - Fills at the start: 3 for 20-25 GHz, up to 8 for 1-31 GHz. Stored ones are used again by later sweeps of the same Solver (other `values`).
    - N 18 130, 20-25 GHz, 11 frequencies, set-up included: 23.0 -> 18.5 s per frequency, 5.0 -> 5.3 GB; an interpolated frequency on its own 13.6 s.
    - Not for the H-matrix: its near matrix holds both parts together. Vias, grid kernels and the grid correction of the near pairs are still computed at every frequency (1.6 / 1.0 / 1.8 s of 13.6 s).

63. **A solved model is freed with its Solver** (2026-12-26; `backref.py`, `test_memory.py`). Solver -> operator / antipad / aperture model -> Solver was a cycle, kept until Python's garbage collection
    happened to run (it counts objects, not bytes). The parts now hold their Solver by `BackRef` (a weak reference). A part used on its own needs its Solver kept: else ReferenceError with that text.
    - Recursive inner functions are cycles too: they must not refer to `self` (`PFFTOperator._root`, `_split`).
    - Five FFT models of N 7 000 in one script: peak 2.87 -> 1.42 GB; in use after each 1.2-2.5 -> 0.67 GB.

64. **Port voltage in a shielding box from one compiled table component** (2026-12-26; `BoxTable.component`, `_fast.box_component`, test `test_box_table_component_equals_full_table`). `line_voltage_kernel`
    evaluated all three kernels of the box table with numpy and used gW only: 5.2 of 6.8 s per frequency at N 757. Now 0.3 s; the whole 301-point adaptive sweep 52 -> 14 s, S the same to 4e-13.

65. **Closed shielding box: matrix and port voltages between a few fills** (2026-12-26; `boxinterp.py`, tests `test_box_modes`, `test_box_sweep_*`, `test_box_adaptive_sweep_between_fills`). In a closed box the
    kernels are functions of x = w^2 whose only poles are the box resonances: times prod(1 - x / x_p) they are smooth, and a polynomial through a few fills does the rest. A (magnetic part / jw), K (charges) and the
    port-voltage kernel are interpolated apart; conductor loss is added exactly (constant matrices times Zs; the floor's takes one more fill), dielectric loss makes x_p complex.
    - **Error known before the first fill:** the same interpolation of the spectral kernels at the box's modes (closed form, < 0.5 s for a sweep). It picks the number of fills and poles; frequencies above `TOL` = 1e-4 are filled.
      |dS| came out at or below the kernel error down to about 1e-5; up to 8 times above it (2e-4) within 0.1 % of a resonance.
    - **One fill beside every resonance in the band** (`BESIDE`): with plain Chebyshev points the small errors of the fills are multiplied by 1 / prod(1 - x / x_p) (|dS| 1e-2 at 0.1 % from the resonance, 7e-5 with it).
    - Exact fills instead: box open at the top (branch point at k0), vias (their own TEM kernel), inner planes, fewer than 8 frequencies, not enough memory (`MEMORY`), `interp=None`.
    - **False resonances removed from the box table** (`BoxTable(odd=...)`, test `test_no_false_resonance`): modes with m = 0 or n = 0 cancel between the four mirror terms of gV and gW, but only to the accuracy of
      table and quadrature, which left a weak pole (|dS| 3e-3 at the TM20 frequency of a 20 x 12 mm box, 3e-4 at 1 %, < 1e-4 more than about 5 % away). They now take a value off the pole; the charge matrix of a fill and of the interpolation then agree to 3e-8.

66. **One absolute tolerance for via heights** (2026-12-26; `viawave.ZTOL` = 5e-12 m, tests `test_layers_of_any_thickness`, `test_shunt_via_in_a_substrate_of_any_thickness`). `section_pieces` rounds the ends of the
    via pieces to 1e-12 m, `SectionKernels` looked for them among the interfaces within 1e-9 of the section height (7e-14 m for 0.07 mm): with computed thicknesses nothing matched, and the piece had no current and no
    ring charge. Pieces that end off an interface now raise instead of losing their current.

67. **Vias through antipads: 8 filaments and exact ends** (2026-12-27; `Solver.OPENING_FILAMENTS`, `Mesh._attach`, `trimesh._wall_rings`, `FrillModel._vertical_layers`, `antipad.ring_nodes`; tests from `test_wall_current_enters_the_pad_by_sectors` on).
    - Main cause of the |S11| error at 30 GHz (decision 59, "why four make the inductance too small is not known"): the current that varies as cos phi round the barrel. It passes an opening with a factor 0.557 per plane (exact, multipole
      solution of the closed section), 0.529 with one filament, 0.558 with 8. Capacitance of a barrel between two planes: one filament -10.9 %, 4 +1.0 %, 8 +0.2 %.
    - 8 filaments alone make |S11| worse. They need (a) the current entering the pad in a band along the wall (0.87-1.13 radii), each filament in its own sector of 45 deg; (b) the magnetic part of the uniform current at the opening in open and
      mixed sections, which `_vertical` left out or took with a mean eps_r; (c) ring nodes closer together towards the plane's edge.
    - (a) needs a mesh that resolves the wall: with 0.25 mm cells and no ring 0.021 at 30 GHz, with the ring of 2 x 16 corners 0.006 (N 1267 -> 1441). Where the ring does not fit (small pad) it lies inside the wall; a grid mesh takes the cells
      in the band, or the cell under the filament.
    - |dS11| to Palace, 10 / 20 / 30 GHz. Cells 0.25 mm, before: 1 plane 0.006 0.010 0.017, 5: 0.006 0.001 0.030, 10: 0.013 0.008 0.037; now 0.007 0.009 0.006, 0.012 0.017 0.014, 0.021 0.023 0.011. Cells 0.12 mm, before: 10 planes
      0.019 0.025 0.023; now 0.015 0.013 0.007. So the good values at 10-20 GHz before came from errors that cancel.
    - Palace itself, 10 planes, order 2 (1.18 M unknowns) against order 3 on another mesh (2.01 M): |dS11| 0.0015 / 0.0045, dS21 0.15 / 0.45 deg at 10 / 30 GHz.
    - **False resonance near 1 GHz with split barrels at an antipad** (test `test_no_charge_left_in_loops_through_filaments`; found because H-matrix and dense differed by 6e-3 at 0.99 GHz only). The end charge of a filament was taken on the
      pad's triangles for the copper but at the filament itself for the openings (uneven field and linear functions), so a cos(m phi) loop through the barrel and the pad kept a charge: |S11| 0.003 to 0.030 between 0.975 and 0.99 GHz, 0.010
      around it. Now both on the triangles (`FrillModel.piece_current`, `UnevenField.ends`, `lin_ends`); the inductance of such a loop is constant to 1e-4 from 0.2 to 2 GHz. S changes by less than 0.001 from 10 GHz up.
    - Shapes (3, 1, 4) or (3, 3, 8) and 14 rings: 0.002 better at 10 GHz, not at 30 GHz; not worth 3 times the unknowns per opening.
    - Transition of `test_antipad.py` (0.7 mm opening, 15 GHz): S21 phase minus openEMS went from -0.2 to +1.3 deg on the grid and from +0.8 to +1.9 deg on triangles, but that is the lines: openEMS' own phase constant is not known there.
      Phase of the via alone (3 mm of line on each side taken off with the solver's own phase constant; Palace: transition less half of a straight top and a straight inner line of the same length) minus Palace at 3.5 / 9.5 / 11.5 / 15 GHz:
      before -0.10 / -0.62 / -0.68 / -0.97 deg, now +0.06 / -0.02 / +0.09 / +0.16 deg on triangles (grid -1.85 -> -0.45 deg at 15 GHz). With a finer mesh Palace moves by 0.5 deg at 15 GHz (0.7 mm: before -1.4, now -0.3 deg on triangles).
      Other openings, 15 GHz, triangles: 1.2 mm -1.13 -> +0.09 deg, 0.4 mm +0.44 -> +0.83 deg. Test `test_phase_of_one_via_vs_palace`. **Take the lines off before comparing phases below 2 deg.**
68. **Edge correction** (2026-12-27; `edgefix.py`, `Layout.mesh(edge_growth=0.11)`, `add_thickness(t=)`; tests `test_edgefix.py`). The nodes on copper edges and on edges of plane openings move outwards by 0.11 x the height of their edge
    cell (half of it for copper one cell wide), after meshing: same triangles, same N, same run time. `edge_growth=0`: as drawn, as before.
    - Why: charge and current go as 1 / sqrt(distance) at an edge. Cells with constant charge miss part of it: C too low and L too high by nearly the same factor, so eps_eff is right and Z0 too high, by 1 % (0.05 mm edge cells on a 0.6 mm
      line) to 4 % (0.05 mm on a 0.1 mm line). First order in the edge cell; to first order the same as copper too narrow by a fixed fraction of the cell. In 2-D with constant cells 0.117-0.14, whatever the cross-section.
    - Z0 at 2 GHz minus the exact static value (images), triangles, before -> with the port voltage of decision 69 -> and the edge correction: 0.6 mm line on 0.254 mm eps_r 3.66 +1.1 -> +1.0 -> 0.0 %; 0.3 on 0.1 mm +2.1 -> +2.0 -> -0.4 %;
      0.25 on 0.254 mm eps_r 9.8 +1.5 -> +1.5 -> -0.1 %; 0.1 on 0.254 mm, one cell across, +7.1 -> +4.1 -> +0.4 %, four cells +2.7 -> +1.7 -> -0.1 %; coupled pair, 0.15 mm gap, differential +2.0 -> +2.1 -> 0.0 %, common +0.8 -> +0.9 -> 0.0 %;
      0.08 mm gap, differential +2.8 -> +2.6 -> +0.2 %; GCPW of `test_gcpw.py` 47.7 -> 47.7 -> 47.0 ohm (exact 46.93). No edge cells: 0.15 mm cells +4.3 -> +2.9 -> -0.4 %, 0.3 mm +9.8 -> +5.4 -> -1.5 %.
    - Caged via of decision 67, |dS11| to Palace, cells 0.25 mm, 10 / 20 / 30 GHz: 1 plane 0.007 0.009 0.006 -> 0.005 0.004 0.005; 5: 0.012 0.017 0.014 -> 0.005 0.004 0.002; 10: 0.021 0.023 0.011 -> 0.007 0.004 0.001. S21 phase within 0.31 deg.
      So what decision 67 left at 10-20 GHz was the 53.9 ohm of the lines (exact 52.7), not the via; its advice to use 0.12 mm cells is no longer needed.
    - **Side effect: eps_eff rises by 0.1-0.35 %** (up to 0.4 % on a two-cell line), because a wider microstrip has a higher eps_eff; it was right to about 0.1 % before. Resonances move down by about 0.1 % (0.2 % with 0.1 mm edge cells). Notch filter
      in a box, 0.25 / 0.04 mm cells: 3.676 -> 3.673 GHz, 0.5 / 0.05 mm 3.673 -> 3.670 GHz, Sonnet extrapolated to zero cell 3.678; |S11| at 2.5 GHz 0.689 -> 0.694 (Sonnet 0.694). Factors that null Z0 lie between 0.10 and 0.13; 0.11 is the compromise.
    - Openings (`add_aperture`): slotted GCPW of `test_aperture.py`, copper as drawn: 73.6 / 74.1 / 74.4 ohm with opening edge cells of 0.04 / 0.02 / 0.01 mm; with the correction of the opening 74.8 / 74.7. Both corrected 72.7 (2-D FD 71.6 with
      a via wall instead of rows, about +1 ohm).
    - Thick metal: the side walls carry no charge, which is worth 0.10-0.12 x t per edge (exact bars against two sheets, w 0.15-0.4, h 0.1-0.25, t 0.018-0.07 mm, single and pairs; C 0.3-8 % low). `add_thickness(t=)` adds that; the layout does
      not know t by itself. 0.36 x 0.035 mm bar, exact 80.64 ohm: 83.22 -> 81.77 without t, 80.95 with it.
    - Not moved: feeds along their direction, copper on a box wall; at most a quarter of the gap to other copper. Tests that need the drawn area or put given fields on a mesh use `edge_growth=0`.
    - Copper with a fitted edge offset (`EDGE_DELTA` in scripts): see decision 85.
    - Transition of `test_planes.py`, stitched, 11.5 GHz: |S21| 0.970 -> 0.960 on the coarse grid (openEMS 0.979), 0.978 with 0.2 / 0.02 mm cells: errors that cancelled before.
69. **Port voltage: the mean over the cells across the line** (2026-12-27; `PortModel`, test `test_port_voltage_is_the_mean_over_the_cells`). It was sampled at 0.1 and 0.3 of the width from the middle. The solution keeps the mean
    potential of every triangle constant over the copper, not the potential itself, which is higher in the middle of a cell: Z0 too high by 3 % for one or two cells across (uniform strip: 1.587 against 1.5 in the logarithm), 1 % for four,
    0.1 % for wide lines. Now 3 Gauss points in every cell. Points between two cuts serve both: 684 instead of 592 points for the notch filter, same time per frequency. S renormalised to 50 ohm shifts with Z0; propagation constants do not change.
70. **Coupling between antipads: matrix products** (2026-12-27; `UnevenField._couple`, `_bessels`, test `test_coupling_of_two_antipads_vs_quadrature`). Each of the 400 pairs of shapes of two openings worked out its own 4 Bessel functions along
    the path; now the 5 orders are worked out once per distance and the sums over the path are matrix products. Same result to 1e-15. It had been 90 % of the time of every model with several signal vias near each other: two vias through
    two planes, N 2323, 10 and 30 GHz, whole run: 175 -> 15 s; the antipad blocks alone 82 -> 4 s per frequency. One via through several planes gains little (openings on one axis need no Bessel functions).
71. **Warning for coupled feeds without `pairs=`** (2026-12-27; `Solver.FEED_GAP`, test `test_warns_of_feeds_side_by_side`). Two vias side by side (pitch 0.7 mm, through two planes) had norm(S) 1.010 and a reciprocity error of 0.020 at 10 GHz:
    not the vias but the feeds. With `pairs` 0.9999 and 0.0006. The coupling along the feeds stays in S without `pairs`: |S41| twice too high for 8 mm feeds on both sides of 6 mm of line, even 7 line heights apart; at 12 heights the
    error is 0.011 at 15 GHz. What is left with `pairs` at 30 GHz (norm 1.004, reciprocity 0.006) is also there on straight lines: waves from the open ends and the gaps of the feeds.
72. **Compiled Bessel functions** (2026-12-27; `bessel.py`, tests `test_bessel.py`). scipy's `jv` runs on one thread and takes 150-400 ns per complex value (20-25 ns for real `j0`, `j1`); with several layers or vias through antipads that
    was half of the time per frequency, and the Struve functions in the ring spectra a sixth. Now Chebyshev series (coefficients from 40-digit arithmetic) in numba, threaded above 60 000 values: 25-40 ns complex, 8-17 ns real, the
    integral of J0 directly instead of through Struve functions. Error at most 3e-15 (scipy: 5e-15 at x ~ 8000). Caged via through 3 planes, N 1209: 4.2 -> 2.5 s per frequency; S moves by up to 4e-8 at 1 GHz, which is what rounding
    noise of 4e-16 in the old values gives too. Import `j0`, `j1`, `jv` from `.bessel`, not from scipy, for arrays along a path. Without numba, for small arrays, Re x < 0, |Im x| > 1.5 or order > 12 it calls scipy.
    - Threads must stay below the point where waking them costs more than the work: with 8 threads 3 000 values took 0.7-6 us each.
    - BLAS: with 16 threads the LU of N 1300 takes 1.2 s after a pause instead of 0.04 s, with 8 0.55 s, with 2 0.08 s. Keep `OPENBLAS_NUM_THREADS` at 4 (the default here) below N ~ 4000.
73. **Port voltage in one compiled pass** (2026-12-27; `_fast.line_volts`, `Solver.line_voltage`, test `test_line_voltage_compiled`). For every sample point the triangles' kernel integrals were put into a (triangles x points) matrix with numpy;
    after the faster fills of decisions 43-62 that was 60 % of the time per frequency of the FFT solver. Same rules (closed form / 3-point / centroid), same result to 5e-15, 15-20 times faster. N 22 846, 40 mm line with stubs:
    17.0 -> 7.2 s per frequency. Box models keep the numpy path (decision 64 made theirs quick already).
74. **`"auto"` takes the FFT from 3000 unknowns** (2026-12-27; `Solver.FFT_N`, `FFT_NEAR`), before 7000, if at most 6 % x N / 3000 of the triangle pairs are near; not with plane openings. s per frequency, dense / FFT: N 2731 1.5 / 0.8, 3298 2.3 / 0.9, 4474 4.4 / 1.1,
    6593 10.0 / 1.9; 12 ports, N 6132 9.7 / 3.2; stitched GCPW, N 4320 5.1 / 2.5 (near share 5 %); caged via, N 6059 10.4 / 4.6; thick GCPW with vias (near share): N 3340 (8.7 %) 3.5 / 3.2, 5330 (6.0 %) 9.2 / 5.4, 6040 (6.9 %) 10.4 / 5.5, 6926 (4.7 %) 13.4 / 5.3. |dS| <= 5e-5 from 1 GHz. Fine sweeps, where the dense solver interpolates Z, cost it still the LU: break-even about N 3000.
    - At 0.1 GHz |dS| 5e-5 to 7e-3 (4 mm caged via). Not from GMRES tolerance, grid order or near range; finer quadrature moves the dense result by 1e-3 too. |S11| is 0.08 there: 5-12 mm feeds are too short for that frequency.
    - Tried: LU in single precision with refinement. 25 % off a dense solve at N 4474, fails below about 0.3 GHz. Dropped. The dense LU now works on Z^T, which saves a copy of Z.
75. **Plane openings: quadrature by distance, far pairs compiled** (2026-12-27; `aperture._near_values`, `_fast.aperture_far`, test `test_coupling_compiled_equals_numpy`). Every pair of an opening and a metal triangle closer than 5 dz had both cut into
    parts of dz, up to 112 x 112 points. The kernel is only that narrow right under the metal: now the parts are at most hypot(dz, distance between the triangles). |dS| 2e-6 against the old rule, which is itself 5e-6 from one twice as fine.
    A 3-point rule for the smallest ratios gained 5 % and cost 4 times the error. The far pairs are summed without (points x points) matrices. Slotted GCPW, N 4793 with 1388 in the opening: 23.0 -> 9.2 s per frequency.
76. **Full-wave vias in a shielding box** (2026-12-27; `viawave.SectionKernels.images`, test `test_vias_in_a_box`). The D and K kernels are vertical-current / charge quantities, so every wall reflection changes their sign (as gV and gW in `box.py`): image pairs
    with the open kernel plus a `BoxTable` of all the others. Kernels against the sum over 81 lateral images: 3e-6. `vias="auto"` therefore no longer falls back to quasi-static in a box, and the warning is gone.
    Two 50 ohm lines, 2.8 mm apart, stitched pour between them, closed box 12 x 8 x 2.75 mm, against Palace (order 2, 96 k tets; 49 k tets within 0.35 dB), port capacitance fitted out, 5 / 10 / 15 / 20 GHz: near-end coupling
    -59.2 / -46.1 / -50.5 / -39.7 dB Palace, -59.5 / -46.4 / -50.6 / -40.2 full-wave, -58.8 / -45.9 / -56.6 / -36.6 quasi-static; far end within 0.3 dB (quasi-static 1.9 dB). Sweeps: decision 83.
    The sparse LU of the FFT / H-matrix preconditioner without pivoting is accepted at a residual of 1e-3 instead of 1e-6 (GMRES checks the solution): stitched boards below 0.3 GHz 20 -> 8 s per frequency, same iterations.
77. **Box-wall ports de-embedded** (2026-12-27; `box.port_capacitance`, `Solver._gap_capacitance`, `add_box_port(deembed=True)`, test `test_box_port_deembedding`). The delta gap at the wall has a shunt capacitance that is only a matter of the cell at
    the wall: 0.55 mm line on 0.254 mm of eps_r 3.66: 41 / 52 / 61 fF for cells of 0.15 / 0.06 / 0.03 mm, i.e. |S11| -12 dB at 20 GHz for a matched line. Two auxiliary lines (length L and 2 L, same stack, width, position, cell at the wall)
    give it by the double-delay method; T1 T2^-1 T1 = [[1, 0], [2Y, 1]] holds to 2e-3, C falls by 3 % up to 20 GHz, so one low frequency serves the sweep (0.5 s). L = 3 / k_c of the box's height or width: 1 % from the long limit.
    The matched line then has |S11| < -46 dB up to 20 GHz (tri mesh -58), its Z0 from one length alone 49.9-50.1 ohm for all cells (raw 47-120). Taken off in `_extract`, so S, waves and net currents agree.
    `Models/boxed_filter`: S21 minus FDTD, posts, rms 1.0 -> 0.36 dB, filter 0.83 -> 0.76 dB. In phase it now differs more, because the FDTD ports still have a gap of their own (complex |dS21| 0.03 -> 0.07).
    Not covered: coupling between two neighbouring wall ports' gaps; copper over the whole width of the box (no line to calibrate with, C = 0).
78. **Foil roughness and causal dielectric dispersion** (2026-12-27; `layered.Dielectric.eps`, `Stackup.at`, `Stackup.rough_factor`, `test_materials.py`). Both off by default: results do not change.
    - `Dielectric(t, eps_r, tand, f_ref)`: wideband Debye (Djordjevic-Sarkar, 10 kHz - 1 THz) through eps_r and tand at `f_ref`; eps_r falls by 2/pi tand per e-fold of frequency (tand 0.02, 4 -> 18 GHz: 1.9 %, line delay 1 %).
      Every frequency-dependent part takes `stack.at(freq)`, a stack with the constants of that frequency (a new part that reads `st.layers` or `via_sections` must do the same; `test_dispersion_reaches_every_part` caught one). `BoxInterp` fills every frequency then.
    - `Stackup(roughness=)`: Rz [m] (cannonball, 14 spheres of 0.06 Rz) or (radius, area ratio): causal Huray factor on the surface impedance of traces, thick metal and ground planes, not of the via walls. Line loss against smooth: 1.141 / 1.527 at 4 / 18 GHz
      for Rz 2 um, surface resistance ratio 1.154 / 1.542. Check the Rz definition of the foil's datasheet (matte side), and that a loss measurement is not already in tand.
    - Wall-port calibration (decision 77) is lossless copper, permittivities as given.
79. **Edge correction: inner corners 3 x, line ends no more than their width** (2026-12-27; `edgefix.CONCAVE`, `_run_lengths`, tests `test_inner_corners_and_line_ends`, `test_bend_on_a_coarse_mesh`). Found with random boards (new against main).
    - At inner corners (bends, tees, steps) the cells overestimate the inductance; decision 68 alone made short stubs worse, because it removed the edge error that partly cancelled this. The corner node now moves 3 x its mitre for a right angle,
      1 + 2 (1 - cos turn) x in general. The best factor was 2-5 by structure and mesh kind; 3 is a fit, not theory. 0.15 x 0.8 mm open stub on a 0.74 mm line (0.21 mm, eps_r 8.9), notch: converged 31.85 GHz;
      triangles, edge cells 0.1 mm: 31.91 uncorrected, 30.41 decision 68, 31.87 now; grid 31.77 / 31.27 / 31.62. 0.4 x 1.5 mm stub, 18.03 GHz: triangles 17.89 / 17.78 / 18.03.
      Square bend, 0.5 mm line, edge cells 0.1 mm, |S11| error at 10 / 20 / 30 GHz (linear), triangles: -0.005 -0.011 -0.016 uncorrected, -0.003 -0.007 -0.010 decision 68, 0.002 0.004 0.005 now. Step 0.3 / 1.0 mm, |dS11| at 30 GHz: 0.024 / 0.019 / 0.006.
      45 deg bend: small either way.
    - The end of a line one long cell wide moved by 0.11 x the cell length (0.33 mm cell on a 0.15 mm line: 37 um). The cell height is now capped at the length of the straight edge (17 um).
80. **sweep() warns when one wave does not describe a feed** (2026-12-27; `Solver._check_ports`, `FIT_WARN = 0.025`, tests `test_port_checks.py`). Misfit of current and voltage / Z0 on the feed relative to the waves on it, worst frequency per port, or
    |Sij - Sji| > 0.03 at 50 ohm (`RECIP_WARN`; not with S-parameter blocks in the model, an amplifier is not reciprocal), which a feed with one wave cannot give. Neither is enough alone: of 46 random boards two with a misfit of 0.013 and 0.020 had |Sij - Sji| 0.03 and 0.07, and Z0 can hide the error in |S|. `fit_residual` is no good for this: it is relative to the voltage alone, 0.2-0.5 behind a short at 0.3 GHz. Seen on lines between two planes in
    mixed dielectrics at 28 GHz (they leak into the plate mode, alpha about 95 Np/m). `S` itself is made reciprocal in magnitude by the choice of Z0, so look at the phase of S21 / S12 or at `renormalize(50)`. "Feed line too short" now names the
    `max_cell` or the feed length that would do.
81. **FFT solver: vias beside all copper** (2026-12-27; `PFFTOperator._grid_setup`, test `test_vias_beside_all_copper`). The grid covered the copper only. A full-wave via outside the rectangle round it (plane to ground, no pad, no pour) wrote its
    charge to nodes beyond the grid's edge, i.e. somewhere else on it: |dS| to the dense solver 0.0016 / 0.013 / 0.021 at 9 / 20 / 28 GHz on a line pair through one plane with two stitching vias 0.95 mm away; now 5e-4 at 28 GHz. In the code
    since decision 52. The grid and `rho_max` now include the vias. Found by solving 40 random boards with all three solvers (`dense`, `pfft`, `hmatrix`): do that after any change to one of them.
82. **Ports at low frequency** (2026-12-27; `Solver._steady_lines`, `_carry_line`, `LINE_WINDOW`, `_wave_residual(joint=)`, test `test_low_frequency`). S was wrong wherever the fit window of a feed is electrically short, below 1-2 GHz for the usual 5-7 mm feeds:
    - Cause 1: the wave amplitudes came from the currents alone. Over a window of a few degrees they hardly change, and the difference of the two waves is lost in the noise. Plain 0.55 mm line, |S11| at 0.05 / 0.1 / 0.3 / 1.2 GHz: 0.155 / 0.078 / 0.025 / 0.003, now
      0.0007 / 0.0007 / 0.0009 / 0.002; 50 ohm in series, |S21| 0.661 at 50 MHz, now 0.6668 (exact 0.6667). Now the voltages count too (weight 0.3) where the window is short. In longer windows still the currents alone: the voltage is off by 0.1-0.5 %.
    - Cause 2: behind a short or an open every standing wave looks alike, so gamma and Z0 cannot be told apart. Line with a shunt via, 0.3 GHz: Z0 154 instead of 51 ohm, mutual inductance 0.16 instead of 0.030 nH; at 50-100 MHz nan (lossless) or 0. Now the line data
      come from where the window is about 0.5 rad long: a frequency of the sweep, or one more solve (about 5 GHz), kept in `_line_refs`. L and C per metre as there, copper loss with the surface impedance, dielectric loss angle constant.
    - Windows of 0.12-0.25 rad blend from new to old; above 0.25 rad nothing changes. Inductance of the shorted line now flat to 0.1 GHz (3 % up at 0.1, 13-16 % at 0.05 GHz: 0.02 ohm).
    - The phase of Z0 (-1 deg at 50 MHz, R comparable to omega L) goes into the waves there, S refers to the real |Z0|. Check: feeds against a via port in the line, 0.05-1 GHz, |Sij - Sji| 0.007 -> below 1e-4, largest singular value 1.004 -> 1.0000.
    - Only |Z0| and the attenuation are carried down: the phase of Z0 of a leaking feed gave |S| 1.06 at 0.5 GHz. References need a misfit below 0.005.
    - The |dS| of up to 7e-3 between the dense and FFT solvers at 0.1 GHz (decision 74) was this.
83. **Closed box with full-wave vias: sweeps between a few fills too** (2026-12-27; `boxinterp._ViaRows`, `BoxInterp._via_kernels`, `VIA_TOL`, test `test_box_sweep_between_fills[vias]`). jw Z of the via rows has the same poles in x = w^2 as the rest. It is interpolated
    as a whole, with the weights of A and K, so that loops through vias keep no charge, and **before** the linear via functions are eliminated: that Schur step is not linear in Z. Wall loss is added exactly afterwards.
    - Planning: the via kernels are checked mode by mode like the others, and also against their change from static (`VIA_TOL` 1e-2), which is the inductance of a loop through vias at the low end. Kernels that are zero but for rounding must not count.
    - A box filled with one dielectric has modes with a vertical field only (TM_mn0): flat copper does not see them, vias do; `plan` adds their poles.
    - 49 frequencies, 2-26 GHz: N 627 69 -> 18 s, N 921 128 -> 19 s, N 1309 187 -> 39 s, N 1515 261 -> 54 s. |dS| <= 2e-5 against exact fills (lossless boxes: 1e-4, and 5e-3 on the flank of one resonance a few tens of MHz wide, which moves by 2e-5 of its frequency), <= 1e-5 from 50 MHz on.
    - Still filled at every frequency: open top (cuts, not only poles), inner planes / antipads, quasi-static vias, `f_ref`. There `sweep(adaptive=1e-3)` solves 13-16 of 49 points, |dS| up to 2e-4.
84. **Interpolated sweeps: anchors closer together at the low end** (2026-12-27; `FreqInterp.setup`, test `test_interpolated_sweep_from_low_frequency`). The phase factor exp(j k R) keeps the charges of a current loop from cancelling exactly in the interpolated matrix; between the first two
    anchors omega is small and that shows. One more anchor at 0.3 of the first step, two (0.12, 0.4) if the sweep starts below a tenth of a step, none if it starts above one step. |dS| to exact fills, 100 ohm in a 6 mm line, start at 0.05 / 0.5 / 2 GHz: 9.5e-4 / 4.9e-4 / 1.1e-4 -> 6e-5 / 4e-5 / 2e-5. One or two more fills (6 -> 7-8).
85. **Fitted edge offsets and the edge correction** (2026-12-27; `rfpcb` option `model.edge_growth`, test `test_layouts`). A thin sheet standing in for thick copper gets its edges pushed out by a fitted offset. What the offset holds depends on the fit:
    - 2-D solver, thick line against sheet (`rfpcb.circuit.qs2d`; `stack.edge_delta` 0.018 mm for 35 um copper is one): the thickness only. The mesh's own error comes on top, so the edge correction stays on. GCPW on a thin laminate, thick plated copper,
      edge cells 0.04 mm, 5 GHz, Z0 against the thick line in 2-D: +0.7 % (`edge_growth=0`: +2.0 %).
    - Lines solved with mom25d as drawn (before decision 68): the mesh's share too. `edge_growth=0`, or a new fit. The port voltage changed as well (decision 69), so the line's Z0 is not what it was fitted to: a GCPW with two sheets and 0.10 mm edge cells
      now reads 2.5 % below the fitted value. Better: no offset and `add_thickness(t=)`: within 0.2 % of the 2-D solver.
    - `rfpcb` meshed with `edge_growth=0` in the first version of decision 68, on the wrong assumption that its offset was of the second kind. Results (.npz) keep their `edge_growth`; error boxes and sections with different ones are refused.
86. **Via ports at any solid plane** (2026-12-27; `Layout.add_via_port(name, via, at=)`, tests `test_via_port_at_a_top_plane`, `test_via_ports_in_both_grounds`, `test_via_port_ends`). The port could only sit where a via meets the ground plane. A via can end on any declared
    plane, so the port vector now takes the segment that ends there: +1 at the lower end, -1 at the upper one (segment currents count down), i.e. always barrel -> plane. No new kernel. A via may have a port at both ends.
    - Top ground: a plane with a layer (air) on it, `Stackup([..., Dielectric(1e-3, 1.0)], planes={"TG": n})`. The cover of `top="pec"` has no name a via can end on.
    - Check: ports in the plane above against the same board upside down with its ports in the ground, 1-30 GHz, with and without a plane passed through antipads: |dS| < 1e-7. Dense, H-matrix and FFT solver agree within 3e-5.
    - Without `hole=` as before: the hole in the plane is not in the model, the barrel is one filament.
87. **The hole of a via port** (2026-12-27; `add_via_port(..., hole=diameter)`, tests `test_via_port_hole_*`, `test_board_halves_joined_at_their_port_holes`). The capacitance between barrel and hole edge was missing: against Palace S21 was 12 / 18 deg off at 30 GHz (0.2 mm barrel, 0.30 / 0.24 mm hole).
    - Model: an antipad frill (`antipad.py`) with one side (`sides` in `Mesh.frills`), one unknown V0, the voltage barrel -> plane, with a coax's TEM field ln(b/r) / ln(b/a) and no uneven fields; and a via segment of no length (`port` in `Mesh.via_segments`) that carries the port current out
      of the node. The port vector sits on that segment. Segments of no length get no linear via function (`viawave.py`). The barrel is split into 8 filaments, as at an antipad.
    - The hole free (8 rings, 1/r edge field not forced) gives nearly the same: its max |dS| to Palace differs by up to 0.007. TEM is kept: one unknown, and it is what a coax behind the plane forces.
    - A stack without inner planes is one section with its own kernels (`section_greens`); before, the frill code took "no metal here" and lost the coupling to the copper. A one-layer microstrip uses the layered kernels when a port has a hole.
    - Palace (order 2, annular lumped ports, 102 k / 113 k tets, within 0.008 of the first, coarser meshes; the hole 0.30 mm one had 37 k), max |dS| (linear) over 1-30 GHz and S21 phase at 30 GHz:
      hole 0.30 mm: none 0.195, 12.4 deg -> 0.053, 3.5 deg (0.12 / 0.04 mm cells) -> 0.031, 1.7 deg (0.08 / 0.02 mm); hole 0.24 mm: 0.276, 17.6 deg -> 0.067, 4.5 deg -> 0.046, 2.7 deg. Finer cells change nothing more, so 2-3 deg are left between the solvers.
    - Two board halves joined at their port holes (`network.connect`) against one model with the antipad: 0.17 -> 0.03 at 30 GHz (hole 0.3 mm), 0.06 (0.5 mm). Upside-down board within 1e-7; dense, H-matrix, FFT within 2e-4.
    - Not modelled: what is behind the plane. Not in a shielding box.
88. **Via ports between two metal levels** (2026-12-29; `Layout.add_via_port(name, via, at=)`, tests `test_via_port_between_metal_levels`, `test_via_port_at_thick_metal`). For a chip whose ground is a plane in a lower metal. `at` may now
    also be a metal level the via ends on (default without a plane at either end: the via's `bottom`). Same port vector as decision 86, on the segment that ends there; at the upper end the same gap with the voltage counted the other way (S to 1e-9).
    - Thick metal: with the twin sheet towards the via, the last segment runs between the two sheets of one conductor and a gap in it is shorted by the side walls. The port then takes the segment that ends on the twin.
    - No `hole=` there: the opening in a metal level is meshed copper, its capacitance is in the model anyway.
89. **Stacks without a ground plane** (2026-12-29, `Stackup(bottom="air")`, tests `test_open_bottom.py`). The transmission lines end in the admittance
    of air at z = 0 instead of a short (`LayeredGreens._tl`), the full-wave vias in i = -w / u0 (`SectionKernels._solve`).
    - No image below: `via_sections` returns -inf as the bottom of the section, `via_impedance` and `wall_impedance` leave the image out. New code that takes a height from `via_sections` must allow for it. `Stackup.at` and
      `section_stack` hand `bottom` on: every other place that builds a Stackup from a Stackup has to as well.
    - Strong checks, use them after changes: the stack upside down gives the same S (3e-10 at 1 GHz, 3e-11 at 60 GHz with full-wave vias; below 1e-6 with thick rough copper and causal dispersion), and a ground plane 5 mm below
      changes S by 1e-4 (60 GHz, 100 um between the levels). FFT and H-matrix against dense: 5e-6 / 1e-5 at 60 GHz, 3e-8 / 1.5e-4 at 1 GHz.
    - Refused: feed-line ports (their voltage is taken to a plane), vias and via-port holes to "gnd", planes, a cover, field maps, a shielding box.
90. **Fast direct solver for chips** (2026-12-24, `skeleton/`). Unknowns are branch currents, potentials and charges (complex symmetric matrix),
    eliminated over a binary tree in which every box keeps only the unknowns that the distant outside needs. What made it fast and accurate:
    - A loose tree (tol 3e-3) plus the residual of the full matrix. By symmetry the residual gives Y to third order in the error of the tree. A tight
      tree without it costs 5 times more for the same accuracy.
    - The selection must see the sheet impedance (`tree.SHEET_FREQ`). Without it the resistance of coils at low frequencies was off by up to 30 %
      while S hardly showed it.
    - Potentials of a conductor piece are carried as one common value plus differences. That keeps exact zeros and makes single precision sufficient
      down to 10 MHz.
    - The witness ring must be wide enough for the longest cells (narrow edge cells up to 30 um long).
    - A mesh without hanging nodes and slivers matters more than fewer unknowns: a block-structured mesher separated conductors at oblique edges
      without any message.
    - Conductors wider than `cell` need two cells between their edge cells: with one, a coil of 12 um wide metal had 27 % too much resistance at 9 GHz,
      because the eddy currents driven by the other turns had no room.
    - Barrels that join the sheets of a metal stand anywhere in the cells. Their current must enter with its centre on the axis (`ChipMesh`): spread
      evenly over the triangle that they hit it cost 3 % of the inductance of a line with four sheets, now 0.1 %.
    - An interface or a ground plane close to a metal is an image close to the source. With cells 20 times longer than that distance the quadrature
      missed its peak (C of a plate 1 um above ground 6 % off). Images closer than `cells.IMAGE_RANGE` of the cell length are therefore integrated in
      closed form (`GreenTable.split`). For all near pairs this would cost 3 times the time and memory.
    - Thin films between two metals: C is a small difference of large potentials. If the cells of the two metals do not coincide, the 7 points per
      target triangle are too few (C off by up to 76 %). `Cells._film_pairs` divides such triangles up to four times. The sheets of one metal have the
      same mesh, there the errors cancel.
    - The sweep needs control points: interpolants of the same data can agree with each other and all be wrong. A sweep that stopped at the first
      agreement missed weakly coupled resonances by up to 0.33 in S, now 0.011. It is not `adaptive.py` because it picks several frequencies at a time,
      which are solved in parallel, and fits the whole matrix (Loewner) instead of a common denominator.
    - Skeleton columns need a floor (`linalg.SHORTEST`), otherwise a long line with few unknowns per box loses digits in single precision (error up to
      0.13 without a warning, now below 1e-6).
    - Vias quasi-static (D53): `solve_dense(vias="full")` on two lines of `skeleton_bench.py` (300 um long, 9.5 um above ground) differs by
      0.001 / 0.004 / 0.011 at 20 / 100 / 200 GHz. A stitched pair of lines like the one of D53 shows from where on it matters. Its coupling is within
      1.5 dB of that with full-wave vias up to k h = 0.02, 4-8 dB off at 0.04, 15-17 dB at 0.1. `LONG_VIA` warns.
    - Traps: numba does not notice changes in functions imported from another file, so delete `skeleton/__pycache__` after editing `linalg.py`; a
      first call compiles for one to four minutes; the run that compiles is not bit-identical to later ones (1e-6 in Y), so tests must not compare
      box sizes.
    - **On the current solver** (2026-12-29): `Dielectric(f_ref=)`, `Stackup(roughness=)` and `add_via_port(at=)` reach it too (test `test_dispersion_roughness_and_port_ends`); before, dispersion was ignored, a rescaled
      board got `bottom` as its roughness, and a port at the upper end of a via had the wrong sign. A new field of `Stackup` has to be passed on in `_scaled_stack`. A port's `hole=` is refused (antipad frill).
    - Against the FFT and dense solvers of the same day, `skeleton_bench.py` lines, 8 threads of a laptop, 102 GHz, s per frequency skeleton / FFT / dense: 2 lines (N 1854) 0.04 / 3.2 / 1.8; 8 lines (N 6549) 0.32 / 19 / 17; 32 lines
      (N 24 411) 2.5 / 312 / -, 3.8 against 28.9 GB (that FFT run nearly filled the memory). Sweep of 200 frequencies, 8 lines: 4.1 s, FFT with `adaptive=1e-3` 321 s; largest |dS| 1e-4 at 1 GHz, 3e-3 at 100 GHz, 8e-3 at 200 GHz.
    - Not for boards although 3-4 times faster than the FFT there: line pair in a stitched pour, 20 / 60 mm, |dS| to full-wave vias 0.07 / 0.15 at 20 GHz.
91. **Copper in a plane opening ("metal in void")** (2026-10-17, on the current code 2026-12-29, `mesh.Layout.add_slot_port` /
    `add_slot_lumped`, `mesh.Mesh.slot_vector`, `solver.Solver.SLOT_SIGN`; tests `tests/test_metal_in_void.py`).
    An outer-layer pour can be a plane (`planes=`, with a thin air layer above it: planes must be inner
    interfaces) whose voids are apertures; the copper left inside a void (lines, pads) is a **hole of the aperture
    region and is not meshed**. Equivalence makes this exact: the closure of the whole level (plane, slots,
    islands) is PEC on both sides, M lives only in the slots, and an island's potential is the harmonic
    (circulating) M around it, which RWG with all rim edges excluded contains (E_int = V_int + F - 1 + holes).
    Putting the island's J on the closure instead is degenerate (a sheet on PEC radiates nothing): that is why the
    old route (a meshed sheet 2-10 um above the plane level) failed (LIMITATIONS.md).
    - **Slot port**: the dual of a gap port. A current I driven from point a to b along a straight path across
      the opening (a sheet current on the closure: H_up - H_dn = J_s x z) adds I c to the H-continuity rows,
      c_n = int_path f_n . (t x z) dl (exact on every triangle, the path may start / end on copper); port voltage V(b) - V(a) = -c . m. z_ref in parallel = the Woodbury load SLOT_SIGN / z_ref with
      SLOT_SIGN = -1 in the lumped columns; power waves of a Norton source (a / sqrt z = I_s / 2,
      -b / sqrt z = I_s / 2 - V / z). `width` spreads the current over parallel paths: a filament's inductance
      depends on the mesh (a 1 mohm slot load across a 0.2 mm end gap: +40 deg vs the line joined to the plane at
      11 GHz as a filament, +19 deg over 0.3 mm).
    - **Slot lumped** (R / L / C across a path): load SLOT_SIGN / Z(f). Vias from an island simply end on the
      plane level (`top=<plane>`): in each half problem they end on the PEC closure, the slot M carries the
      difference; a via from the island to the ground behaves like the line joined to the plane plus ~0.1 nH.
    - **Trap: the path integral must be exact.** Sampled at 4000 points, a loop of M round a node of the opening (E = -grad(phi)
      of a local phi, zero at the copper) kept a small voltage across it. Loops have no magnetic charge, only a tiny
      capacitance, so that acted as a capacitor in series with the port: X = -51 ohm at 1 GHz on the 4 mm test line, growing as
      1 / f and with finer meshes (eeff 2.88 at 1 GHz, 0.7 with half the cells). Now every triangle's stretch of the path
      is taken with the value in its middle (f is linear), slightly beside the drawn path so that it does not run along edges.
    - Validation (GCPW of test_gcpw.py with an infinite coplanar ground; 2-D FD Z0 46.55 ohm, eeff 2.693): eeff from lines of
      4 and 8 mm 2.715 / 2.716 / 2.724 at 1 / 3 / 11 GHz (cells 0.2 / 0.04 mm; 2.713 / 2.713 / 2.722 with half of that), Z0 from L
      and C per length 46.6-46.7 ohm; passive, reciprocal, S11 = S22. The edge correction (decision 68) works on the openings here too.
    - The same line as meshed copper with a 2 mm pour and gap ports, 1 / 3 / 11 GHz: |dS| (linear) 0.001 / 0.004 / 0.008 (4 mm), 0.001 /
      0.002 / 0.018 (8 mm); at 20-30 GHz up to 0.05, where the finite pour loses up to 4 % of the power and the infinite plane 1 %.
      Unknowns 5685 -> 1171 (4 mm) and 8015 -> 2083 (8 mm), time per frequency 4.8 -> 1.5 s and 7.0 -> 2.7 s (busy machine).
    - Dense, H-matrix and FFT solver agree within 3e-6 with a strip on a level above (1-25 GHz); that needs the openings' weak
      couplings in the preconditioner (`HOperator.PREC_AP_FULL`). At 0.1 GHz GMRES does not get below 1e-4: dense solver.
    - Not done: feed (wave) ports on island lines (slot ports with `deembed=True`, decision 94; Z0 from a 2-D solver), multi-terminal
      components on slot paths, FFT / H-matrix solver and grid mesh for models without any meshed copper (dense, `kind="tri"`), the slot field
      for `line_voltage`.
92. **Neighbouring box-wall ports calibrated together** (2026-12-29; `box.port_capacitances`, `NEIGHBOURS` = 3, test `test_neighbouring_box_ports_calibrated_together`). Decision 77 with n lines instead of one: T1 T2^-1 T1 = [[1, 0], [2 Y, 1]] with Y n x n, C symmetric.
    - Two 1.08 mm striplines between planes 1 mm apart (exact Z0 known), gap 0.12 / 0.3 / 0.6 / 1.0 / 1.5 mm: mutual 1.48 / 1.08 / 0.57 / 0.21 / 0.05 fF beside 52 fF. Odd-mode Z0 +1.01 / +0.58 / +0.28 / +0.12 / +0.05 % one by one,
      +0.29 / +0.11 / +0.05 / +0.04 / +0.03 % together; largest |dS| at 20 GHz 0.013 -> 0.003 at 0.12 mm.
    - Ports are grouped on one wall, across levels too, up to 3 distances to the nearest plane. The series inductance the method also gives is 0.0-0.3 pH: left out.
93. **Port voltage in a box compiled** (2026-12-29; `_fast.box_line_matrix`, `Solver.line_voltage(q=None)`, test `test_line_voltage_in_a_box_compiled`). Rules of decision 73 for the direct term and the three nearest images, the rest from the table at the same
    points; before, 7 points for every pair and numpy. `boxinterp` asks for the matrix itself instead of the voltages of a unit matrix of charges. Notch filter in a closed box, N 2417, 301 points: 41 -> 22 s; |dS| 3e-6.
    - Checked at the same time (closed box 9.6 x 9.4 x 5.25 mm, two stitched 4 mm GCPW lines, gap ports): couplings of -51 to -69 dB within 1.5 dB of Palace from 5 to 25 GHz. With an open top the box is an endless chimney here (Palace with a lossy chimney: within 1.3 dB, 3 dB at one null of -70 dB);
      Sonnet and an absorbing face end it at 5 mm. That alone moves the near end coupling by up to 6 dB.
94. **Slot ports at the end of a line de-embedded** (2026-12-29; `slotcal.py`, `add_slot_port(deembed=)`, `Solver._slot_port`; tests at the end of `test_metal_in_void.py`). The dual of decision 77, but here the series part is the large one.
    - T1 T2^-1 T1 = G rev(G) for lines of length L and 2 L with the port at both ends. For the 0.556 / 0.2 mm GCPW of decision 91, strap 0.3 mm: L 166 pH, C 13.3 fF, the same for cells of 0.2 / 0.04 and 0.12 / 0.025 mm and for L = 2, 3, 4 mm;
      132 pH for a 0.5 mm strap. L rises by 5 % to 20 GHz and 13 % to 30 GHz, C falls by 1 and 6 %: three frequencies, quadratic in f^2.
    - **G rev(G) leaves one number free:** G D with D = diag(r, 1 / r) gives the same product, i.e. the line's Z0 changes by r^2 (3 % at 20 GHz between the orders L - C and C - L). L at the port, C at the line keeps the plain line's Z0 at 46.9-47.2 ohm from 1 to 15 GHz
      (46.9-45.6 the other way round), and agrees with feed ports on a meshed pour (47.0-47.6).
    - Only the reactances are taken off: the real parts (0.07 ohm, 30-45 uS at 20 GHz) change with the length of the auxiliary lines, and taking them off gave |S| above 1 at 30 GHz.
    - Vias belong to it: without those beyond the end of the line L is 5 pH higher, with rows 0.4 mm further out 8 pH (26 at 20 GHz). So the opening and vias round the end are copied from the layout, the nearest row on each side continued.
      L is a whole number of pairs of via pitches: then the middles of both lines look alike.
    - Stepped line (7 mm, 2 mm of it 0.25 mm wide) against meshed copper with GCPW feeds (N 10 796, here 2205), |dS| at 1 / 3 / 5 / 10 / 15 / 20 / 25 / 30 GHz: 0.025 0.075 0.12 0.23 0.42 0.55 0.49 0.49 -> 0.0005 0.003 0.002 0.001 0.004 0.014 0.021 0.028.
      Longer feeds and a wider pour move the reference itself by 0.005 at 20 and 0.04 at 30 GHz.
    - Other shapes (0.3 mm line, 0.1 + 0.2 mm of eps_r 3, lines of 3 and 5 mm, |S11| (linear) at the line's own Z0, up to 10 / 20 / 30 GHz): plain 0.002 / 0.002 / 0.002, second plane cleared under the line 0.004 / 0.003 / 0.007,
      one gap twice as wide 0.001 / 0.003 / 0.008, strap of no width 0.005 / 0.005 / 0.010; eeff of the two lengths within 0.3 %. Openings of other planes are cut and continued like the port's own.
    - Time: two small dense models at three frequencies per kind of port, about 10 s here (N 733 and 1171), once per Solver as long as the highest frequency does not rise.
    - `z0_line` and `gamma` of the sweep result hold the line's Z0 and j beta from the same two lines (`slotcal.split`): 46.9 / 47.2 / 48.0 ohm at 1 / 10 / 20 GHz, the same with half the cells (feed ports on a meshed pour 47.3 / 47.4 / 48.4). The attenuation came out at -3 to +6 dB/m:
      what is left of the ports' own losses is larger than that of 2 mm of line. Set to 0.
95. **Openings that see each other** (2026-12-30; `aperture._facing_pair`, `_transfer_admittance`, `Mesh.joined`; tests at the end of `test_metal_in_void.py`). Every `add_aperture` had its own M-M block and nothing between the blocks, without a word in the docs. An opening
    next to another one in the same plane saw copper there; one in the next plane too, i.e. the second plane cleared under a line acted as solid. Found while looking at the copper loss of the openings.
    - One plane: regions with equal cells are merged before meshing, others joined into one mesh (`Mesh.joined`); if those touch, an error (the seam would be a wire).
    - Two planes of one closed section: minus the transfer admittances y^h, y^e (TL current at the shorted top for 1 V at the bottom) in the place of the input admittances, static part 4 eps / (4 pi R), 4 / (4 pi R) with R over the section height in closed form. All openings are one
      mesh with a layer per plane, assembled by `solver.assemble`.
    - 0.3 / 0.2 mm GCPW on 0.3 mm of eps_r 3, second plane 0.1 mm above the ground with a slot of half-width 0.2 / 0.4 / 0.6 mm, Z0: 71.5 / 75.0 / 75.0 ohm, without that plane 75.0 (2-D FD 70.3 / 73.9 / 74.1, without 74.1); before 64.5 at 0.4 mm (FD solid 63.7).
    - A via through meshed openings: decisions 102 and 103.
96. **Copper loss round openings** (2026-12-30; `planeloss.PlaneLoss`, added in `ApertureModel.blocks`; tests at the end of `test_metal_in_void.py`). A line left in an opening has its current on the closed plane, which was lossless: `sigma` changed nothing.
    - First order: Zs Int H_a . H_b over the plane faces of the sections next to openings, H magnetostatic with images (magnetic charge div M, vias). On faces with openings the foil counts half (two faces), at the rim Lewin's stopping distance t / 290.
    - 0.556 / 0.2 mm GCPW of decision 91, sigma 5.8e7, R / Rs straight from the fields in the middle of an 8 mm line (I from dV/dx): 1911 / 1952 / 1902 / 1772 1/m at 1 / 3 / 10 / 20 GHz with t = 35 um (2-D boundary elements 2011),
      2291 / 2342 / 2284 / 2137 with 5 um (2496). Ground plane alone 314-321 (301).
    - Attenuation from lines of 3 and 6 mm: 1.52 / 2.58 / 3.27 / 4.31 dB/m at 1 / 3 / 5 / 10 GHz. **Above 5 GHz two lengths are no measure of it:** the ports radiate and see each other, the lossless line comes out at 0.7 dB/m at 10 and -3.2 at 20 GHz.
    - 2-D reference for alpha: take R from it and the model's own Z0. With 35 um copper the 2-D line has 43 ohm, the sheet 47, i.e. 9 % in alpha.
    - Sign check: beyond a via at the end of a line the fields of opening and vias on the ground cancel (0.8 of 17 A/m left 3 mm away).
    - Sections with meshed copper are left out: `greens.py` gives their planes the loss of a solid sheet, and the product of the two fields is missing.
    - Integrals over triangles and vias in pieces of 512 points, then to the basis functions; points get sparser away from the openings (1 % in R): 172 s and 9 GB -> 32 s and 3 GB with 7309 unknowns.
97. **Copper loss of strips** (2026-12-30; `sheetloss.py`, `Solver.SHEET_LOSS`; tests `test_sheetloss.py`). The one-face impedance on the sheet current was 50-100 % high and did not converge (J^2 ~ 1 / distance at an edge).
    - loss = k_c / (2 sigma) [coth(k_c t / 2) J^2 + tanh(k_c t / 2) D^2]; D = J_bottom - J_top = kappa J. A geometry-only kappa instead of the operator D = Poisson(2 h) J: one number per triangle, sparse, same in every solver.
      kappa = Poisson kernel of the piece of copper (images in a section of two planes; max with meshed copper facing it) x <sqrt(1 + 0.3 h W / (d1 d2))> / local value. 1-D study, Int D^2 against D from J: within 5 % for W / h 0.3-30.
    - Edge cells: mean J^2 / (mean J)^2 = ln(1 + e / d0) / (4 (sqrt(1 + d0 / e) - sqrt(d0 / e))^2) for the current along the edge, d0 = t / 290.8 (Lewin), plus delta^2 / (pi t) for foils thinner than the skin depth.
    - Side walls: 1 / (1 + 1.5 t / W) (2-D boundary elements against the two-face sheet, t / W 0.007-0.2).
    - R / Rs of single strips (radiation taken off with a run at sigma 1e12), 5 / 20 GHz, 2-D in brackets: 0.3 on 0.1 mm, 18 um: 2670 / 2706 (2480); 0.6 on 0.254, 35 um: 1413 / 1445 (1253); 1.0 on 0.1, 18 um: 879 / 887 (836);
      0.1 on 0.1, 10 um: 7490 / 7610 (6959). Ground plane unchanged (within 6 %).
    - Coupled 0.15 mm lines on 0.1 mm, 18 um, gaps 0.05 / 0.1 / 0.3 mm, R / Rs per strip at 5 GHz, odd: 5710 / 5140 / 4823 (2-D 5700 / 4793 / 4408), even: 4640 / 4671 / 4766 (4645 / 4563 / 4501); one face: 60-80 % high.
    - Stripline (W, h1/h2, t; line + floor at 5 GHz against 2-D strip + both planes, R / Rs): 0.15 0.1/0.1 18 um 5899 / 5343, 0.3 0.2/0.2 3342 / 2995, 0.15 0.1/0.3 6047 / 5509, 0.15 0.3/0.1 5185 / 5509; one face 50-70 % high.
    - GCPW (W, G, H, t; strip + pours + ground): 0.556 0.2 0.254 35 um 2222 / 2011, 0.3 0.2 0.2 18 um 3769 / 3396, 0.2 0.1 0.1 5335 / 5011, 0.15 0.075 0.2 6962 / 6927; one face 50-64 % high.
    - `add_thickness` (two sheets) keeps its impedance; `SkeletonSolver` on a Layout keeps the one-face impedance.
98. **Preconditioner with large plane openings** (2026-12-30; `hmatrix._Bordered`, above `PREC_AP_DENSE` = 1000 opening unknowns). The openings' M-M block is dense, and one sparse LU of [[A, X^T], [X, D]] worked through it on one thread (10 s at 3438 unknowns, 41 s at 6208). Now sparse LU of A (the metal) and dense LU of D - X A^-1 X^T; the same inverse, so the same iterations.
    - 0.3 mm line over a 2 mm opening, FFT solver, one frequency, 8 threads, before -> after: N 4911 (3438 in the opening) 18.2 -> 9.7 s; N 7967 (6208) at 10 GHz 141 -> 23 s and 5.6 -> 3.3 GB, at 1 GHz 248 -> 46 s; S the same to 4 digits, 0.01-10 GHz.
    - Above 6000 the block had been thinned and GMRES then stalled for 300 steps before the second try: gone, with `PREC_AP_FULL`, `PREC_AP_DROP`, `PREC_AP_ITS`.
    - Single precision for the dense LU: GMRES did not converge at 0.1 GHz. Kept double.
    - Left: the openings' own fill (coupling to the metal, dense M-M block), about 40 % of the time (its kernels at 0.01 GHz: 60 s then, 0.4 s since decision 102).
99. **Built-in triangle mesher** (2026-12-30; `mesher.py`, `_refine.py`, tests `test_mesher.py`). Shewchuk's Triangle may not be shipped commercially and has no arm64 wheel. Used when `triangle` is not installed or `MOM25D_MESHER=own`;
    with Triangle installed the meshes are bit for bit as before.
    - Constrained Delaunay of `skeleton/delaunay.py`, then points added one at a time (Ungor's off-centres, worst triangle first), never on a segment (Triangle's `YY`): a point beyond a segment or in its diametral lens is dropped and the triangle stays. Crossing
      segments are divided first (`_noded`).
    - Tried and wrong, all seen on a via under a line (L up to 2.5 % off) or in the angles: the diametral circle instead of the lens (a third too coarse beside long segments); a centroid or mid-side point where the circumcentre
      is refused (angles down to 15 deg); graded bounds set once per round (children keep the large triangle's bound: now it goes down by 4 at a time).
    - 3000 random layouts of `_random_layout`: no failure that Triangle does not also have, triangles 1.003 x Triangle's, share below 15 deg 11.3 / 11.3 %, meshing 93 / 89 s. Sample models |dS| <= 0.0020 between the meshers,
      as much as 0.8 x the cells gives (<= 0.0027).
    - view3d with `dmax`: the outlines are divided first, since Triangle put points on them there.
    - numba does not notice changes in `skeleton/delaunay.py`: delete `__pycache__` after editing it.
100. **Opening blocks from a few fills over frequency** (2026-12-31; `apinterp.py`, tests `test_apinterp.py`). Later frequencies of a sweep spent about 70 % on them.
    - The integrals are linear in the kernels, so weights that make the kernels at f from those at stored frequencies make the blocks too. Least squares over 180 distances, not polynomials: between two planes the kernels go as
      Hankel functions, over many wavelengths. The kernels are computed at every frequency anyway, the residual is the error (`TOL` 1e-5; above it the frequency is filled and stored). Frequencies to fill: greedy, from the kernels alone.
      28 mm model: 7 fills for 8-12 GHz, 12 for 1-20 GHz.
    - Three sets of weights: g_e part, charge integrals by triangles (loops keep no charge), coupling to the metal. The first two as triangles in single precision.
    - Coupling at low frequency: a loop of magnetic current sees only what is left of h beyond its static part, ~ (k r)^2. Errors relative to h gave |dS| 0.3 at 20 MHz. So: scaled by (k r)^2 (at least `STATIC`), f^2 and 1 as rows of
      their own, double precision, and all frequencies filled below (k d)^2 = `LOW` (0.8 GHz for 0.2 mm, eps_r 3.5).
    - |dS| <= 2e-5 in tests with a sharp resonance (2-40 GHz), where 0.01 % of frequency is 8e-4. Feeds short against the wavelength magnify errors of the g_e part (0.02 in S at 1-2 GHz with 1e-4): its and the charges' errors count up to 10 x there, |dS| then <= 1.1e-4.
    - N 6224 (4311 in the opening), FFT solver, s per frequency: 8-12 GHz, 41 frequencies 9.8 -> 5.1 (7 fills); 1-20 GHz, 40 frequencies, copper loss 12.0 -> 8.9 (12 fills). What is left is GMRES, its preconditioner and the metal's near couplings.
    - Found with it: `DROP` was relative to the largest entry, those of the vias, 2000 x the metal's: |dS| up to 7e-4 at a resonance, in filled frequencies too. Now relative to each kind.


101. **Two metals across a thin film, chip solver** (2026-12-31; `groundmesh.film_plan`, `Structure._films`, `_widening`, `_setback`, `Cells._film_pairs`; tests `test_plate_capacitor`, `test_film_outline_in_the_mesh`). Three errors, found with a 2-D panel reference (C = area / film + perimeter x c_edge; c_edge 2.1-3.4 eps).
    - Mesh: a cell of the larger plate that lies partly below the smaller one has one charge density, so the film's charge cannot end at the outline: C 0.33 of the plate formula instead of 1.06 (10 x 10 um, 40 nm, margin 3 um). Crossing 8 and 10 um lines 0.2 um apart: |dS| to a fine mesh 0.39 at 100 GHz.
      The outline is now a mesh line (the ground plane's plan with an exact split), 0.0004-0.015. 419 random pairs of shapes and 300 ground planes: no fallback mesh.
    - Side wall: `SETBACK` x spacing (0.22 um for 1 um metal) on the sheet at the film adds area to the film: C +4 to +10 %. `_setback` is a fit to thick bars in 2-D; between 1 and 3 spacings it goes over to SETBACK. From 2-D the smaller value would be right at any distance with two sheets (now C 2-4 % high for a 4 x 1 um
      line at 1-4 um); left alone, it changes all chip results.
    - Quadrature: near pairs that do not touch need 2 divisions as well: -8.5 -> +0.7 % at 60 x 60 um. The potentials of the two planes differ by film / plate only.
102. **Vias through plane openings; low frequencies** (2026-12-31; `aperture._ViaKernel`, `ApertureModel._end_add`, `_graded_panels`, `HOperator._far_rules`; tests `test_via_through_opening.py`). Replaces decision 36.
    - A via that passed a plane inside an opening was left out of the coupling to it (it lies in no single section). Loops of magnetic current round it kept a charge: a capacitor in series. 8 mm line between two such vias, |S21| (linear) at 0.01 / 1 / 10 GHz
      0.000 / 0.005 / 0.54, without the plane 1.000 / 0.992 / 0.941, now 1.000 / 0.992 / 0.946. Largest singular value 1.0000 at all frequencies.
    - Each section now has its part of the via, impedance too (the single piece of decision 36 gave |S| up to 1.16 at 30 GHz once the coupling was there).
    - **The field of the current and that of its end charge have to cancel against the copper's to 1e-4** in a loop round the via: at 0.01 GHz the rest counts as 1 / (omega C) of a few fF. Three steps, what was left in the loops per ampere: images in a
      homogeneous section 0.64, layered field of the end charge 0.40, that charge on the pad's triangles with the quadrature of the copper's 0.000. So: filament k H1(2)(k rho) / 4j (equal above and below, its singularity cancels) less the field of the charge.
    - The same for every via that ends on meshed copper beside an opening, before with images in a homogeneous section: below about 3 GHz that was as wrong. 5 mm line in a stitched pour over a slot in the next plane, |S11| / f (1/GHz) at 0.03 / 0.1 / 0.3 / 1 / 3 / 10 GHz
      0.052 / 0.055 / 0.012 / 0.071 / 0.051 / 0.038 (|S21| 1.0004 at 1 GHz), now 0.0398 / 0.0399 / 0.0399 / 0.0398 / 0.0396 / 0.0365. **Check to use: |S11| and the phase of a short line go as f.**
    - Opening over a whole model equals the model without the plane now (open point of decision 37; `test_full_opening_matches_no_plane` was an expected failure).
    - Caged via through two planes of `test_uneven.py`, 20 / 30 GHz, Palace |S11| 0.253 / 0.276: `antipad=` 0.254 / 0.281, meshed openings 0.305 / 0.354 (S21 phase +1.4 / +2.7 deg), before 0.088 / 0.292 (+24 / +7 deg). Finer openings change nothing: one filament
      instead of 8 (decision 67) and no charge on the barrel at the opening's height.
    - **Low frequency, path:** the tail of the integration path had panels no wider than kmax_r. Now as wide as their distance from the last branch point (`_graded_panels`). Kernels of an opening at 0.01 GHz 55 -> 0.4 s (4.4 M -> 7400 nodes), one-layer kernels 5.5 -> 0.2 s; equal to 5e-13.
    - **Low frequency, H-matrix:** the charge part of the far blocks is compressed by basis functions, so what a block leaves of a loop's charge counts 1 / (k D)^2. |dS| to dense, 8 mm line, 0.01 / 0.1 / 0.3 / 1 GHz: 0.96 / 0.088 / 0.025 / 0.007, and nothing told. Below k D = 3 (`LOW`) now a tolerance
      ~ (k D)^2 and three points in all blocks: 0.18 / 0.013 / 8e-4 / 1.4e-4, and a warning below k D = 0.1. What is left: the rule changes from the near to the far blocks. A cure would be charges by triangles, as in the FFT solver (1.5e-8 there).
    - FFT solver: stopped if no via piece lies beside copper ("need at least one array to concatenate").
    - **Preconditioner with openings:** its couplings metal - opening were cut at 1e-3 of the row's largest entry, which left charge in the loops. Now at 1e-3 (k D)^2. FFT solver, N 2458 (1539 in the opening), 0.01 / 0.1 / 0.3 GHz: 434 / 125 / 20 -> 4 / 4 / 4 steps; N 8273 with 82 vias, 0.1 GHz: 498 -> 6.
    - `_Bordered` works out X A^-1 X^T in threads (SuperLU has one, but lets others run) and with X as a dense matrix: N 9475 30 -> 5 s, N 23 751 (7857 in the border) 208 -> 31 s. The same border for the vias of a board without openings gains nothing (N 17 800, 322 vias: 9.6 / 14 s).
    - `Mesh.unsplit_barrels` shared the openings' unknown numbers with its original: after a quasi-static Solver on a mesh another one with full-wave vias gave S21 0.05 instead of 1, no warning.
103. **Barrels in plane openings are islands of copper, and their charge counts** (2026-12-31; `Mesh.cut_barrels`, `Solver.CUT_BARRELS`, `aperture._piece_fields`, `ApertureModel._spread`, `ViaWave.opening_columns`; tests `test_caged_via_through_meshed_openings`,
    `test_field_of_a_charged_via_piece`, reference `ref_via_pair_palace.py`). What decision 102 left: an opening went through the barrel, which was one filament without charge at the plane.
    - The barrel's cross-section (12-gon of its area) is cut out of the opening and the via connected to the plane there (decision 91: an island's potential is free). In place on the caller's mesh at Solver time, when the stack order is known; `mesh.whole_vias` then has the plane in `connect`,
      `layout.vias` has not. Not for grid meshes, `antipad=`, barrels at the rim or split by the user: those stay as in decision 102. Such a via then gets 4 filaments and linear functions like any other.
    - The linear functions (barrel charge between two planes) couple to openings: rho H_phi from `plate_current`, its 1 / k tail in closed form. Their rows follow the metal's in B (`n_rows`); the dense solver eliminates them (`opening_columns`), the others have them as unknowns.
      Field between two planes against images of the charge: 1e-3 (2e-5 with 4000 pieces).
    - **False resonance** (10 to 60 GHz, lower with coarser openings; |dS| 0.6 there, |S| 1.004): a filament stands on the barrel's wall, half of its cross-section over the opening's triangles. Loops of magnetic current took what passed them for a charge. Finer quadrature, a tube instead of a disc, a larger island only move it.
      **No conduction current may pass the triangles of an opening where the via ends on its plane:** there a filament is 8 points on its sector of the barrel, at 0.9 of the radius (or of the distance to the rim, which the edge correction moves inwards), with no radius of its own. At 1.0 the resonance is back.
    - Caged via through two planes, |S11| (linear) at 20 / 30 GHz, Palace 0.253 / 0.276: 0.252 / 0.282, S21 phase +1.3 / +2.1 deg (copper cells 0.12 mm: +0.9 / +1.4); `antipad=` 0.254 / 0.281, +0.6 / +0.8 deg. Opening cells of 0.25 / 0.1 to 0.08 / 0.02 mm change S by less than 0.006 up to 60 GHz. 8 filaments: 0.250 / 0.278, same phase.
    - Two vias 0.8 mm apart through one oblong opening (1.2 x 2.0 mm) in each of two planes, 10 cage vias, |S11| (linear) at 10 / 20 / 30 GHz: differential 0.082 / 0.135 / 0.126 (Palace 0.086 / 0.138 / 0.127), common 0.338 / 0.554 / 0.627 (0.338 / 0.543 / 0.623). Two round `antipad=` instead: 0.073 / 0.119 / 0.109, 0.318 / 0.518 / 0.593. With decision 105: 0.086 / 0.139 / 0.131 and 0.345 / 0.562 / 0.636.
      0.3.0 with the openings: 0.758 / 0.291 / 0.015, 0.612 / 0.417 / 0.688.
104. **Interpolated sweeps of the dense solver: order 5** (2026-12-31; `FreqInterp(order=None)`, test `test_default_order_with_vias`). With the default step and order 3 small models with vias had |dS| 1e-3 to 5e-3, once 2e-2, between the anchors (25 random boards, 0.1-30 GHz, against every frequency filled).
    - The block of vias among themselves is the weak one (error 3e-4 to 8e-4, metal 1e-5): no phase is taken out of it (decision 21). Two more anchors per point: |dS| 3e-3 -> 4.5e-5 and 1.5e-3 -> 1.1e-5 with 7 instead of 5 fills; 15 mm line with 154 vias, N 2465: 2e-4 -> 3e-5 with 11 fills either way, same time.
    - Bands up to 0.6 of a step wide keep order 3 (4 fills, |dS| 2e-7).
105. **The wall of a barrel in small pads and at meshed openings** (2026-12-31; `trimesh._passes_opening`, `_wall_rings`, `Mesh._attach`, `barrel_rims` in `edgefix.py`; tests `test_small_pad_does_not_depend_on_the_angle_of_the_board`, `test_via_in_a_narrow_line_...`). The two rings of decision 67 were left out where the edge band of the
    pad reached the barrel (0.25 mm pad, 0.15 mm drill, 0.05 mm edge cells), and always at `add_aperture` openings. The filaments' current then entered wherever a triangle lay. Found by turning random boards.
    - One via between two lines, board turned by 0-90 deg, largest |dS| to the mean at 25 GHz: `antipad=` 0.02 -> 6e-4, opening 0.05 -> 6e-4; S21 phase 124.6-126.1 / 121.3-126.4 -> 122.6 / 122.7 deg (half the cells 122.7). |S11| 0.025 / 0.044 -> 0.065 / 0.067 (0.062).
    - Caged via of decision 103, |S11| at 20 / 30 GHz (Palace 0.253 / 0.276): openings 0.252 / 0.282 -> 0.260 / 0.289, with finer cells everywhere 0.257 / 0.287; `antipad=` 0.254 / 0.281. So part of the agreement before was chance; 0.003 / 0.006 are left
      between openings and `antipad=`. Eight filaments instead of four change it by 0.001.
      The rim of an island is no longer moved by the edge correction: the barrel goes on above and below, there is no edge (0.262 / 0.293 with it, and more change with the cells).
    - All other vias: decision 107.
    - Tried: each filament's current spread over neighbouring triangles with its centre on the filament (as `ChipMesh`). Less scatter at the end of a stub, but 6-50 % too little inductance in a narrow line. Dropped.
    - Now the edge band leaves the wall free (its cells get thinner there). With less than 0.25 radii of copper round the hole only the inner ring; the pad's edge is the other. N 617 -> 746 on that board.
106. **Loss of the plane above a line** (2026-12-31; `LayeredGreens.plane_loss`, `plane_loss_spectral`; test `test_both_planes_of_a_stripline_have_loss`). Decision 13 gave the plane below its loss, as if nothing were above. Between two planes the return current is sinh(k (d - z)) / sinh(k d) of the line's
    in the lower and sinh(k z) / sinh(k d) in the upper one; the loss kernel is the product of the two levels' factors, summed over both planes. In space a sum of images, 1 / sinh^2 x = 4 sum n exp(-2 n x), the rest beyond 60 of them as a constant; it falls as exp(-pi rho / d).
    - Planes of the striplines of decision 97, R / Rs at 5 GHz against 2-D: 1270 / 1230, 647 / 636, 1265 / 1165, 634 / 616. Before: 0.3 mm below the far plane and 0.1 mm from the near one above, the near one had none.
    - Holds for `top="pec"`, every section between inner planes, and the cover of a shielding box. `ground_loss=False` switches all of it off. Vias' own plate currents still have no loss. `SkeletonSolver`: unchanged (floor only).
107. **Vias as squares of four quarters** (2027-01-01; `trimesh.SQUARES`, `_square_size`, `Mesh._quarter`; test `test_via_in_a_narrow_line_does_not_depend_on_the_angle_of_the_board`). The hole of a via that passes no plane was a hexagon, left out where the edge band of the copper reached it, and each
    of its four filaments entered at the triangle under it: beside the hexagon, or anywhere. Now a square with its corners on the axes and lines to its centre, one quarter per filament, symmetric to it. Edge band as in decision 105. No more unknowns than before.
    - Over the angle of the board (0-90 deg), |S21| at 25 / 5 GHz; reference: wall resolved (decision 67), 8 filaments, cells 0.03 / 0.01 mm. 0.15 mm shunt via in a 0.2 mm line on 0.2 mm of eps_r 3.7, 25 GHz, cells 0.25 / 0.05 mm: 0.081-0.115 -> 0.100-0.101 (0.1034); cells 0.12 / 0.03: 0.100-0.112 -> 0.099-0.100.
      0.1 mm via: 0.133-0.164 -> 0.157-0.165, finer 0.153-0.157 -> 0.155-0.156 (0.1545). The same at the end of a 1 mm stub, 5 GHz: 0.1 mm 0.246-0.256 -> 0.274-0.275 (0.2724), 0.15 mm 0.243-0.252 -> 0.261-0.262 (0.258).
      Wider lines on 0.254 mm of eps_r 3.66, 12.75 GHz, cells 0.25 / 0.06 mm (line / via in mm; in brackets wall resolved, 16 filaments): 0.556 / 0.3 0.081-0.086 -> 0.080-0.082 (0.082); 0.556 / 0.15 0.163-0.169 -> 0.175-0.178 (0.171); 0.3 / 0.2 0.054-0.060 -> 0.054-0.055 (0.056);
      1.2 / 0.3 0.318-0.336 -> 0.371-0.372 (0.351). So the scatter is gone and 2-6 % of error stay, which finer cells do not remove: the current enters in the quarter, not at the wall.
    - Tried: a square ring along the wall (half diagonals 1.0-1.4 or 1.1-1.7 radii, 8 nodes): better in the 1.2 mm line (-1 %), worse in the 0.556 mm line with the 0.3 mm via (-6 / -8 %). `vias="full"` does not split the barrels, `"auto"` does: one filament gives 20 % too little in that last line (decision 41).
    - Half diagonal 1.25 radii (the area of a quarter is then that of a quarter of the hole), 1.0 where there is less copper. 1.0 everywhere: up to 10 % too much in wide lines; 1.12 or 1.5: not better.
    - Random boards with stubs, openings, transitions turned by 33 and 90 deg, mirrored, and with cells of 0.6 (`|dS|` up to 25 GHz): before decisions 105 and 107 half of them beyond 6e-3 / 6e-3 / 6e-3 / 3e-2, up to 0.08; now 2 of 16, 7e-3.
108. **`add_via(wall=True)`** (2027-01-01; `Via.wall`, test `test_resolved_wall`). The mesh and the 8 filaments of decision 67 for a via that passes no plane. Inductance error against cells of 0.1 / 0.025 mm with the same model, cells 0.25 / 0.05 mm, line turned by 0 / 30 deg, default -> wall:
    0.1 and 0.15 mm via in a 0.2 mm line +2.5 / +1.7 -> +1.2 / +1.3 %, -2.2 / -2.8 -> +0.7 / +0.6 %; 0.15 and 0.3 mm via in 0.556 mm +4.4 / +3.0 -> +0.4 / +0.1 %, +0.1 / -1.4 -> +0.6 / +0.1 %; 0.3 mm in 1.2 mm +8.2 / +8.4 -> +0.3 / +0.2 %; 0.2 mm at the end of a 0.32 mm stub +2.6 / +3.2 -> -0.3 / +0.1 %.
    - Not the default: 60-140 unknowns per via. A square ring of 8 nodes along the wall for all vias (half diagonals 1.0-1.25 radii, 4 filaments) left up to 5 % and made stitched boards 25-85 % slower per frequency.
    - Stub of 0.42 mm in a stitched pour, shorted to an inner plane, against Palace (order 2, 0.08 and 0.05 mm, extrapolated): reactance at 2 GHz +9.5 % by default, +4 % with `wall=True`.
    - Shorted stubs on two random boards (via 0.2 mm in a 0.31-0.32 mm stub) against Palace extrapolated from cells of 0.08 / 0.05 mm, largest |dS| over 2-30 GHz: default 0.054 and 0.064, `wall=True` 0.016 and 0.030; 60-100 unknowns more.
109. **Antipads couple to the whole board** (2027-01-01; `radial.py`, `uneven._triangles`, `FrillModel._charges`, `_vertical_layers`; test `test_antipads_couple_to_the_whole_board`). All fields of an antipad were cut off at 15 heights of the layer. At the cut a line sees the potential that is left as a
    voltage in series; with a thin layer (1.5 mm for 0.1 mm) and in closed sections (radial wave, 1 / sqrt(r)) that is not small. Found with random boards against Palace: S21 phase 2.5-3 deg off at 30 GHz on one with 0.1 mm layers, meshed openings right.
    - That board (two changes of side, 3.4 mm), `antipad=` against meshed openings, 10 / 20 / 30 GHz: |dS| 0.007 / 0.015 / 0.039 -> 0.001 / 0.001 / 0.004. 24 mm line with six changes, layers 0.2 / 0.1 / 0.1 mm, cut at 15 / 25 / 40 / 60 / 120 heights against none: |dS| 0.051 / 0.052 / 0.014 / 0.010 / 0.004.
    - Faster all the same: one table over the distance per kind of opening and layer (`Radial`: sums for a few distances, else a spline with steps of at most a quarter of 1 / k), shared by all antipads; triangles further than `FAR` = 12 of their size with one point (|dS| 2e-5 against 60);
      the triangle integrals go to the basis functions by sparse products. 160 mm line with 38 vias through antipads, 320 stitching vias, N 22 374, FFT: 404 -> 90 s per frequency (the antipads 354 -> 43 s), S the same to 2e-10 between the versions without cut-off.
110. **H-matrix: a cluster tree per section** (2027-01-01; `HOperator._root`, test `test_lines_on_both_sides_of_a_plane`). Lines on both sides of a plane shared clusters. Their far blocks fall into two parts without coupling, and the cross approximation stopped when the first one was done: couplings along the other line missing.
    |dS| to dense, 24 mm line that changes sides six times, 1 / 10 / 30 GHz: 6e-3 / 1.4e-3 / 3.7e-3 -> 3e-5 / 3e-6 / 4e-6. No warning told; the FFT solver, which `"auto"` prefers, has no such blocks. Any matrix that falls apart (zeros between groups of unknowns) needs this.
111. **Line voltage in the port fit of models with openings** (2027-01-01; `Solver._opening_at_a_feed`). `v_weight` was 0 as soon as the model had an opening anywhere, so the currents alone had to give Z0 and the waves: poor below a few GHz with the usual feeds (decision 82). Now only if an opening lies within a line height
    of the cuts used for the fit (they start 4 heights behind the reference plane), in a plane next to the line's section. 8 mm line with two vias through openings, 6 mm feeds, 0.01 / 0.1 / 0.3 GHz: |S21| 0.782 / 0.997 / 0.999 -> 0.988 / 1.000 / 1.000 (the same line without vias 0.988 / 1.000 / 1.000); |S11| at 0.1 / 1 GHz 0.079 / 0.009 -> 0.016 / 0.008.
    8 mm line over a 3 x 1 mm opening, 6 mm feeds against 30 mm ones, |dS| at 0.1 / 1 / 3 / 10 / 25 GHz: opening 0.2 mm (1 height) inside the reference plane, currents alone 0.16 / 0.010 / 0.007 / 0.001 / 0.004, with the voltage 0.0003 / 0.0004 / 0.003 / 0.001 / 0.009;
    opening reaching 0.8 mm under the feed 0.16 / 0.014 / 0.006 / 0.001 / 0.002 and 0.002 / 0.004 / 0.006 / 0.001 / 0.005.
    Full suite with decisions 109-111: 494 passed, 2 skipped, 1 failed for the old signature of `_vertical_layers` in the test (fixed, passes). 40 random boards: the three solvers agree, no gain.
112. **Thick copper above an opening** (2027-01-01; `ApertureModel._coupling`, test `test_thick_copper_over_an_opening_at_low_frequency`). The vertical current of the side walls (`add_thickness`) still had the static field with images in a homogeneous section, which decision 102 had replaced for vias: loops of magnetic
    current round it kept a charge, which gave false resonances below about 5 GHz. Found by turning and mirroring random boards (`|dS|` 0.3-0.7 at 1 GHz between the two). Now a wall is a current from its upper sheet to the plane less one from its lower sheet, each less the field of its end charge; that charge lies on the
    edge and cancels the one at the edge of the sheet, so nothing is needed on triangles.
    - 8 mm line, 35 um thick, over a 3 x 1 mm slot, |S11| (linear) at 0.3 / 0.6 / 1 / 2 / 5 / 15 / 25 GHz: 0.008 / 0.538 / 0.042 / 0.082 / 0.185 / 0.362 / 0.242, now 0.012 / 0.023 / 0.038 / 0.074 / 0.184 / 0.363 / 0.244 (thin copper 0.012 / 0.023 / 0.038 / 0.076 / 0.185 / 0.362 / 0.235). Largest singular value 1.107 -> 1.000.
    - `planeloss._via_field` keeps the static field: it is for the loss of vias only.
113. **Chip solver, conductors of one metal close beside each other** (2027-01-01; `structure._facing_setback`, `_gap_beside`, `ChipMesh._connected`; tests `test_barrels_do_not_join_neighbours`, `test_capacitance_over_a_narrow_gap`, `test_facing_side_walls`; issues #13, #14).
    - Every sheet was widened by SETBACK x spacing (0.44 um for 2 um metal with 2 sheets), also towards a conductor nearer than twice that: the sheets overlapped and C12 of 2 x 2 um bars at 0.5 um was 406 pF/m instead of 208. Decision 101 moved the lowest sheet by 0.08 um and made it 272 359 pF/m (never released).
      Now each outline node looks for the side wall that faces it, and the widening follows the conformal map of two endless stacks that face each other: K(k) / K(k') = spacing / gap, k' = tanh(pi remaining / (2 spacing)). It tends to SETBACK far away and never reaches half the gap; no fit.
    - Against thick bars in 2-D (converged sheets): 2 sheets +8 % at gap = 2 t, +13 % at t, +38 % at t / 4; 4 sheets +2 / +2 / +6 %. The cells pull the other way: default mesh -22 % (2 sheets), -15 % (4) at t / 4; 4 sheets with edge 0.08 um -6 %.
    - Left: lines of 1 um get one cell across (-40 % at 0.24 um); edge cells there would be the next step.
    - Joints take only triangles connected to the one on their axis. 6 sheets at 0.3 um: 1.3 S between the bars -> 3e-11 S.
114. **Chip solver, stacked thin films and the rest of the scatter at films** (2027-01-01; `Structure._films`, `groundmesh._split_at_film`, `quadmesh.pair_triangles(films=)`, `solver.SOLVE_ERROR`; tests `test_two_films_on_one_metal`, `test_film_plates_of_any_shape`,
    `test_thin_film_with_any_mesh`, partly from pull request #16). Three causes, looked at with plates of 30 x 20 um over 24 nm, C against eps A / h (right: +1 to +5 %, side walls and fringe):
    - Decision 101 gave a metal the outline of the *union* of those facing it. With one above and one below, the smaller outline vanished in the larger one: 0.28-0.49 instead of 0.91 pF. Now every outline by itself, and all metals of a stack of films get the lines of all.
    - A quadrilateral could still consist of a triangle below the plate and one beside it (lines only count less in the pairing): -5.6 to -9.4 % with edge 1 um, cell 3 um, one film as well. Pairs across such an outline are now forbidden.
    - `solve` ran at the first tolerance of the tree (3e-3) whatever its own error estimate said: C scattered from -36 to +11 % with the place of the port, estimate 0.04-1.1. It looked like mesh scatter and did not react to more integration points. `solve` now tightens the tolerance down to an
      estimate of 2e-3 as `sweep` does to `accuracy` (`sweep` was right before). **Look at the estimate before looking at the mesh.**
    - So cells that coincide on both plates (pull request #16) are not needed for the errors to cancel.
    - Was open, solved for the default mesh and 3 um cells by decision 117: films thinner than 100 nm of a permittivity well above that around them (40 nm of eps_r 9 +16 %, eps_r 12 +8 / -3545 %). More integration points and a larger `IMAGE_RANGE` changed nothing.
115. **Adaptive sweep of `Solver` stays passive** (2027-01-01; `adaptive.clip_gain`, tests `test_interpolated_s_is_passive`, `test_clip_gain`; issue #6). Open stub, 1-10 GHz: largest singular value 1.0011 at 1 GHz, in a *solved* frequency: not the fit of S but the port data smoothed over few
    frequencies (decision 47), worst at the ends of the band; one frequency at a time 0.9993. Singular values above those of the single solutions (at least 1) are cut off. Nothing is done if these have a gain above the tolerance themselves (amplifiers, bad ports): that must stay visible.
116. **Walls of shorts resolved by default** (2027-01-01; `add_via(wall=None)`, `trimesh.find_shorts`, `Via.resolved`; tests `test_shorts_are_found`, `test_via_in_a_narrow_line_does_not_depend_on_the_angle_of_the_board`). Decision 108 by itself for vias from copper with at most `SHORTS` = 2 vias to ground that reaches
    further than `SHORT_LENGTH` = 5 drills from the via. Bridges of gap ports and lumped parts do not count as copper: they tie a line to the pour. Not for pads, fences, via ports.
    - 15 random boards against extrapolated Palace, largest |dS| (linear): the two with shorted stubs 0.051 -> 0.016 (N 2925 -> 2995) and 0.064 -> 0.030 (3059 -> 3153); the other 13 have no such via and do not change.
    - 0.15 mm via in a 0.2 mm line, |S21| at 25 GHz: 0.1005 -> 0.104 (reference 0.1034).
    - Trap: the mesh then has the rings of the wall for 8 filaments. A barrel split by hand afterwards (`split_barrels(4)`) does not fit them: a shunt via on eps_r 3.66 came out 2-3 % below openEMS (`test_split_full_wave_via_vs_openems`, now `wall=False`). Pass `wall=False` when splitting by hand.
117. **Thin films of high permittivity: images close to the film** (2027-01-01; `tree.IMAGE_RATIO`, `BoxTree._find_images`; test `test_thin_high_k_film`). Not the Green's table: for the film pair it agrees with `LayeredGreens` to 3e-7 (24-100 nm, eps_r 4.1-16.87, rho 0-30 um). The fault was the fit of `GreenTable.split`: four images at
    `nearest * max(2, (largest / nearest)^(1/4))` (2.1-2.5 for a film and cells of 1-3 um) plus a polynomial are ill-conditioned; C moved by hundreds of percent when the fit range was halved, and the estimate of the solver stayed at 1e-3..1e-2. Now `nearest * 1.5^k`.
    - 30 x 20 um plates in eps_r 4.1, default mesh, C / (eps A / h) - 1, before -> after: 40 nm eps_r 9 +15.8 -> +1.6 %, 12 +8.4 -> +1.3 %; 24 nm eps_r 12 -33.4 -> +0.4 %. All of 24 / 40 / 100 nm x eps_r 4.1 / 9 / 12 / 25: +0.4..+5.2 % (default and edge 1 um / cell 3 um), estimate 1e-6..2e-3.
    - Cells of 1 um were still +2..+21 % (40 nm eps_r 25 +41 %, 24 nm eps_r 25 +91 %): decision 118.

118. **Medium rule out to 16 cells at a thin film** (2027-01-01; `cells.FILM_MEDIUM`, `Cells._has_film`; test `test_thin_high_k_film` on cells of 1 um). The capacitance of a film is the small difference of two large potentials; beyond `medium` = 4 cells the centre rule
    does not cancel between two meshes. `Cells(medium=None)` takes `FILM_MEDIUM` = 16 if two metals lie closer than 1 / `FILM` (8) of the longest cell, else `MEDIUM` = 4 (so models without a thin film are unchanged). Measured with a fixed `medium` on cells of 1 um: 4 -> 16:
    24 nm eps_r 12 +20.9 -> +2.2 %, 40 nm eps_r 25 +40.9 -> +10.8 %, 24 nm eps_r 25 +90.7 -> +14.6 %; other values (8, 12, 24) were erratic for eps_r 25 (-302 .. +91 %), 16 is not special: the eps_r 25 case is not solved.
    - 24 / 40 / 100 nm x eps_r 4.1 / 9 / 12 / 25, 30 x 20 um: default mesh and edge 1 um / cell 3 um +0.4..+5.2 % as before; cells of 1 um +1.9..+3.8 % for eps_r <= 12, eps_r 25 +3.1 / +10.8 / +14.6 %. Time of one solve 5-22 s (was 5-38 s).
    - Cost of `FILM_MEDIUM`: 2-12 parallel lines (6 um wide, 300 um long, 1.7-8.7 k unknowns) over a ground with 2 um oxide, plan + one frequency: 0.3 / 1.2 / 2.5 s at medium 4, x1.06-1.11 at 16, |dS| 1e-4; with 15 um oxide the film rule is not used (same time).
    - Above 10 k unknowns the rule costs more: 16.7 k unknowns (24 lines over 2 um oxide) 4.9 s -> 6.5 s, 27.6 k (40 lines) 12.4 s -> 16.6 s, x1.33 for plan + one frequency; max |dS| 1e-4.
    - Open: eps_r 25 (reflection 0.72 needs more than `IMAGES` = 4 images).

119. **Port barrels: `pitch` argument, smaller barrels instead of an error** (2027-01-01; `Structure.add_port(pitch=)`, `PORT_SHRINK`, `_port_row`; issue #15, test `test_port_barrels_fit_between_neighbours`). A port line along a strip 1 um wide with neighbours 0.6 um away moved its barrels inwards (conductors ahead of the line) and the added metal joined the neighbour: `ValueError`, the only way round was changing `PORT_PITCH` for all ports. Now `pitch` [m] sets the distance of one port's barrels (no retry with it), and without it the barrels shrink to 0.7, 0.5 and 0.35 of their diameter while the added metal joins two conductors; the error remains if 0.35 does not fit.

120. **Edge cells on conductors down to 0.6 um** (2027-01-01; `ladders.NARROW_WIDTH`, issue #14; test `test_narrow_lines_get_edge_cells`). `_conductor_depths` gave a conductor narrower than 1.3 um a single cell across whatever `edge`. Two lines of 1 x 0.49 um at a gap of 0.24 um: 84 pF/m between them against 141 (2-D finite differences). With the floor at 0.6 um (and `width >= 2 x edge cell` as before): default edge 0.3 um 119 pF/m (-16 %), 0.15 um 134 (-5 %), 0.08 um 143 (+1.2 %). Lines 1 um at 1 um gap: 49.7 -> 57.9 pF/m (fine mesh 57.1); 0.8 um at 0.3 um gap: 77.3 -> 110.9 (fine 107); a lone line 1 um wide, C to ground -2.3 % -> -0.3 % with edge 0.08 um. Cost: 52 -> 212 unknowns for two 1 um lines of 20 um length. Full suite 541 passed, 2 skipped.
    - Open: `sheets=4` is lower than `sheets=2` for thick lines close together (-7 % against +1.2 % at edge 0.08 um); two bars of 2 x 2 um at 0.5 um are still -6 % (4 sheets, edge 0.08 um), as the widening of the sheets overlaps (issue #14, first case).

121. **`SOLVE_ERROR` 2e-4 (was 2e-3)** (2027-01-02; `solver.SOLVE_ERROR`; CI failure of `test_thin_high_k_film[24 nm, eps_r 12, cells of 1 um]` on Python 3.13 with numpy 2.6.0 / scipy 1.18.1, -7.6e-11 F against 2.7e-12; Python 3.10 with numpy 2.2.6 / scipy 1.15.3 passes). The case is fragile: C / (eps A / h) is 1.022, but with a relative noise of 1e-11 on the right-hand side of the fit in `GreenTable.split` two runs in six gave 2.56 and 1.16 (1e-9: 2.54 and 1.35), each with an estimate of 1.3e-3 to 1.8e-3, below the old limit, so `solve` did not tighten the tolerance; the runs that did tighten ended at 5e-5 and were right. The fit has a condition number of 1.3e7 and factors up to 1.5e5 that cancel against the quadrature of the rest. With 2e-4: 1.022 in all six runs at 1e-11 (2e-5: also one of six wrong at 1e-9). A ridge term in the fit did not help (1e-7: good at 1e-11 noise, not at 1e-9; 1e-5 changes the clean result to 1.76). The 100 nm eps_r 25 case is stable (1.031 in every run). Time of `test_skeleton.py` 238 s -> 243 s.
    - Open: the cause is the cancellation in the image fit, not fixed; the estimate does not see it.

122. **The fit of `GreenTable.split` drops its farthest image above a condition number of 1e7** (2027-01-02; `tables.FIT_CONDITION`, `MIN_IMAGES` = 3; the root cause behind decision 121). The four images of a film of a few 10 nm make the least-squares fit ill-conditioned (1.3e7 on cells of 1 um, 3 to 5e6 on the default mesh and on cells of 3 um), and noise of 1e-11 (another numpy / scipy) in the table moved the factors so far that C was 2.5 times too large. Now the farthest image gets the factor 0 while the condition number is above 1e7, at least three images stay; the tree is not changed. 24 nm, eps_r 12, cells of 1 um: cond 1.3e7 -> 2.6e6, C / (eps A / h) 1.022 as before; with `SOLVE_ERROR` 2e-3 all six noisy runs at 1e-11 are now right (before: two wrong), at 1e-9 one of six wrong (before two). Film grid (24 / 40 / 100 nm x eps_r 4.1 / 9 / 12 / 25 x default, edge 1 um / cell 3 um, cells of 1 um; medium 4 and 16): C differs from four images by at most 0.1 percentage points (thresholds 1e7 and 5e6 alike). Rejected: a fixed smaller number of images (3: 24 nm, eps_r 12 robust at 1e-9, but eps_r 25 +24 % instead of +3 %, once -148 %; 2: +4 %), image ratio 2.0 (fit breaks) or 1.25 (no better), a longer fit range (4 x: cond 9.6e5 but clean C +2.8 %, 16 x worse). Still open: one of six wrong at 1e-9 noise, eps_r 25 on cells of 1 um +3 to +15 %. Notes `film/FINDINGS-highk.md`.

## Validation baseline (keep these numbers when changing things)

- εr=1 slab vs images: < 1e-6 (relative to 1/4πR), 1–30 GHz.
- 50 Ω line on RO4003 (εr 3.55, h 0.508 mm, W 1.137 mm): εeff within 0.1–0.2 % of
  Kirschning–Jansen 2–10 GHz; |S11| < 1e-3; |S21| = 1 ± 0.003; phase < 0.1°;
  MoM Z0 ≈ 50.4 Ω at 1 GHz (mesh 0.5 mm, edge 0.08 mm).
- Open-end ΔL 0.22 mm vs Hammerstad-Bekkadal 0.21 mm.
- 50→25 Ω step: S11 within 0.1 % of quasi-static; unitarity/reciprocity < 4e-3 to 8 GHz.
- Notch filter vs openEMS: 3.658 vs 3.671 GHz (tri 0.5 / 0.05 mm; 3.662 with edge_growth=0; decision 68), |S21| within 0.2 dB (1–7 GHz).
  (A naive "stub from line edge + ΔL" estimate is ~2 % off — that's the
  T-junction, not a solver bug.)
- Timing (original box): ~1.5 s/freq at N=757, ~17 s/freq at N=3173.
- Shunt via (0.3 mm drill, 50 ohm line, RO4350B 0.254) vs openEMS: |S21|
  0.0746 vs 0.0777 @10.25 GHz, 0.0247 vs 0.0293 @3.75 GHz; S11 phase offset
  1.5-3.5 deg growing with f (~70 um ref-plane snapping in openEMS).
- GCPW pour (gap 0.2, 1.2 mm wide, 1 mm fence) vs openEMS: S21 phase within
  0.5-3 deg over 10 mm, 1-15 GHz; MoM Z0 47.1 ohm, eeff 2.73 (exact static 46.9, 2.71).
- Multilayer: air stack vs images < 1e-6; stripline (W 0.4, b 0.508, er 3.66)
  eeff 3.663, Z0 40.5 vs Cohn 40.76; top (W 1.112) -> via -> inner (W 0.45),
  2 x 0.254 mm: S21 phase within 0.4-0.9 deg of openEMS 1-15 GHz, |S11|
  < 0.06 both; MoM |S21| 0.996 vs openEMS 0.988 @15 GHz (via does not
  radiate in MoM); reciprocity |S12-S21| up to 0.013 @15 GHz (different-width
  ports, like the 50->25 ohm step). N=3789, ~20 s/freq.

- Inner plane (3 x 0.254 mm, eps 3.66, L2 at 0.508, antipad 0.7): top W 0.56
  -> via -> stripline W 0.24 vs openEMS, 1.5-15 GHz: S21 phase within
  0.1-0.8 deg, |S21| within 0.025; stripline eeff 3.664. Lost power without
  stitching MoM 0.7 -> 7.9 %, openEMS 1.2 -> 10.7 % (MoM ~25 % low); with 4
  stitching vias < 0.6 % / < 1.2 %. |S11| MoM high above 9 GHz (0.30 vs
  0.20 @15 GHz). Suspect: antipad aperture (magnetic ring current drives
  the parallel plate directly; also the barrel-to-plane C) -- next fix.

- Tri mesh: through line eeff within 0.1 % of KJ (grid 0.05 %), Z0 51.56 vs
  grid 51.28 ohm @10 GHz; notch vs openEMS as grid; shunt via vs openEMS as
  grid.
- FreqInterp at N ~ 9000 (141 vias, 57 points at 0.25 GHz): 10 anchors,
  35 min instead of ~100; per point 6-7 s interpolation + 15-17 s LU;
  max|dS| 1.1e-4 against exact points.

## openEMS cross-checks

openEMS (v0.37) with Python bindings was used as the independent reference.
To regenerate the reference: take `openEMS/python/Tutorials/MSL_NotchFilter.py`,
set a writable `Sim_Path`, strip the matplotlib plotting, and save
`np.c_[f, abs(s11), abs(s21)]`. Runs in ~30 s. Use the same approach for new
reference cases (e.g. coupled lines) before trusting new features.

## ODB++ import (Engine/mom25d/odb.py, Engine/tools/odb_import.py)

- Parsed layers are pickled to `<odb>/../cache/mom25d/<step>_<layer>_v<CACHE_VERSION>.pkl`;
  **bump `CACHE_VERSION` whenever parsing changes** (the mtime check alone
  keeps stale caches).
- `parse_features` returns one entry per feature record (None for text etc.)
  so indices match the EDA `FID C <layer> <feature>` records used for net
  selection. `LYR` order in `eda/data` defines the layer index.
- Altium surfaces list hole (H) contours NOT directly after their island:
  in a board-wide GND pour (dozens of islands, thousands of holes) a trace
  clearance came thousands of records after its island. Assigning holes
  sequentially (or `make_valid` on the huge polygon) filled the clearances
  -> GND looked solid under traces. Fix: assign each hole to the smallest
  containing island.
- Tensor grid + staircase: a narrow 45-degree trace at 0.5 mm cells became
  corner-touching squares (no RWG edge -> open circuit). Default cell for
  non-Manhattan copper is w_min/2.5; `port_connectivity` refuses disconnected
  meshes. Fine cells propagate over the whole window (tensor grid). Use
  `--mesh tri` for non-Manhattan copper (decision 19).
- Stackup (`ODB.stack`, `ODB.gap`, `build_stackup`; spec: Engine/docs/odb_spec_user.pdf,
  "ODB++ System Attributes"): standard exports have DIELECTRIC layers with
  `.layer_dielectric` (thickness in the attrlist's UNITS=INCH/MM),
  `.dielectric_constant`, `.loss_tangent`; masks the same (eps_r = 1 is a
  placeholder -> --mask-er). Altium (vendor) exports have no DIELECTRIC
  layers: `.layer_dielectric` on a copper layer = the dielectric BELOW it
  (verified on a multilayer export: sum without the bottom layer's value =
  board thickness to 0.1 %; the bottom layer's value repeats the bottom
  mask), no eps_r -> --er required. `.copper_weight` oz x 34.8 um. Copper
  between modelled levels is added to the dielectric above it. Never run on
  default h / eps_r: a wrong h moved a line's Z0 by 20 %.
- The ODB++ sample `Models/odb_rigidflex_sample/geometry/designodb_rigidflex.tgz` (standard stack, rigid-
  flex) drives `test_sample_design_stack` (skipped when absent). Solder mask
  vs openEMS: `Engine/tests/data/ref_mask_openems.py` (mask / bare, ~10 min each).
- `Solver.sweep` (verbose) prints `[k/n] elapsed, ETC, done at HH:MM` after
  each point; the user asked for ETC on long runs -- start long sweeps with
  nohup/`PYTHONUNBUFFERED=1` in the background and report the ETC line.
- Ports must be where the window cuts a trace (not on component pads); a
  trace crossing the window edge obliquely gives a too-wide port.

## Scaling guidance: large boards, MLFMM (discussed 2026-10-04)

- No MLFMM. Large models use H-matrix/ACA (decision 24): kernel-independent,
  so it works on the exact tabulated layered kernels; MLFMM would need
  complex-image / free-space-core approximations and breaks down at low
  frequency (our 1-3 GHz range). Measured: 120 mm GCPW (2-6 lambda_g),
  N 25397 -> 19 % / 9.4 % of dense storage at 3 / 9 GHz (compresses
  better at higher f; cost there is GMRES its, not rank).
- Rule of thumb (literature / scaling, NOT measured here): ACA stays near
  N log N to ~10 lambda_g; 10-30 lambda_g measure rank growth, next step a
  nested H^2 matrix; MLFMM / directional H^2 pays off beyond ~30 lambda_g
  and N > 1e5-1e6. Offered (not done): sweep one layout 2-20 lambda_g and
  plot max block rank / storage to find mom25d's own crossover.
- Whole board, e.g. multilayer 30 x 50 cm at 31 GHz (~60 x 100 lambda_g,
  1e7-1e8 unknowns with patterned planes): do NOT solve it whole.
  Cut-and-stitch: (1) full-wave windows of 5-30 mm (1-6 lambda_g, N ~
  5-30k) around transitions, launches, breakouts, filters/couplers,
  neighbouring channels (odb_import --window, tri mesh, GCPW ports, real
  ODB stackup); (2) long uniform runs as TL models; (3) cascade with
  SweepResult.connect / Network; (4) board-level plane cavity / edge /
  PI effects with a cavity model, coarse openEMS or an SI/PI tool.
  Gaps at 31 GHz: quasi-static via barrel (k1 h ~ 0.3 per 0.254 mm layer
  OK, long through-vias not), solid planes only, differential ports for symmetric pairs only (decision 49),
  no board edges (infinite planes), manual window stitching (could be
  automated: nets -> windows -> cascade). Validate one window per
  structure type vs openEMS with mesh convergence.

## Open items / next steps

**From 2026-12-23 (FFT solver, decision 43):**
- ~~Thick metal in the FFT solver~~ done 2026-12-24 (decision 45).
- ~~`method="auto"` choosing the FFT~~ done 2026-12-24 (decision 50). (30 GHz iterations and ports solved together: decision 48.)
- FFT on uneven meshes: the longest edge sets the grid and the near range of the whole board (decision 50). Plane openings in the FFT: their block is dense.

**From 2026-10-16 (large multilayer boards):**
- ~~Metal in void~~ done (decision 91): copper in the opening of a plane on the same level. Open: feed ports on such lines.
- ~~Signal via through a stack of plane openings with a ground-via cage~~ done (decisions 102, 103).

**From 2026-10-14 (internal ports / aperture models, decision 35):**
- Root cause of the tan d = 0 internal-port error (kernel path for real-axis poles near the gap).
- ~~Large plane openings (decision 37 open point)~~ done (decision 102).
- A port for a line in a plane aperture (CPW over an infinite plane): e.g. a slot port (magnetic-current delta
  source across the aperture between line and plane), or allow a meshed sheet on the same level as a plane
  (today it needs a thin spacer layer).
- A coplanar-mode gap port (line against both side grounds at once, like the feed's CoplanarGround).
- `current_view` was very slow / unresponsive on a ~2 k-unknown aperture model in Chrome and its plane layers did
  not show; `fields.plane_currents` ignores aperture fields (image of the sheet currents only) -- for aperture
  models take the plane current from n x H including M.
- Thin-sheet effective width (edge expansion / Hammerstad dW) as an option, instead of hand-tuned edge offsets.
- `Solver(method="auto")` may pick the FFT or H-matrix method; `memory_estimate()` then returns None (callers that
  print it need `method="dense"`).

**Proposed 2026-10-05 (from the first DXF board model):**
- ~~`Stackup(bottom="air")`: an open bottom section~~ done 2026-12-29 (decision 89) for models with internal ports. Open: feed-line ports without
  a ground plane, and planes together with an open bottom (boards with microstrip on both outer layers still need a dummy ground).
- ~~Copper thickness~~ done 2026-10-05 (decision 30, two sheets + walls).
  Possible next: N sheets, a cheaper effective-width option (Hammerstad dW)
  for large boards.
- Plane currents: done (`fields.plane_currents`, decision 31) from the via
  segment currents; the antipad gap voltages only change the near field
  (Ampere: the TEM amplitude beyond ~d is set by the enclosed via current).
- ~~Generic 3D geometry / current viewers~~ done 2026-10-05 (`view3d.py`,
  decision 31; also a cut-plane E-field viewer).

**Roadmap (suggested 2026-10-04, in this order):**
1. Version control: `git init`, `.gitignore` for `.venv/`, `*.egg-info`,
   `__pycache__`, `.pytest_cache`, the unpacked ODB++ sample + caches,
   proprietary `Models/<board>/` folders, numba cache files (`*.nbi`,
   `*.nbc`), then a first commit. The code grew ~3x on 2026-10-03 and
   was reorganised into Engine/ + Models/ on 2026-10-04 without any history.
   Open decisions (ask the user): commit `results/` or not (generated; two
   7.8 MB HTML pages); local only or a private remote. Do not keep `.git`
   on the Drive mount (no symlinks, slow stat, Drive sync conflicts in
   .git/): repo on the Linux side (e.g. replace the stale ~/mom25d) with
   Drive as a copy, or `git --git-dir` on the Linux side.
2. ~~Faster fill with numba~~ done 2026-10-04 (decision 26: 7-9x, same
   Z); antipad blocks 8.6x (decision 22). LU now dominates dense runs
   above N ~ 5000.
3. ~~Differential / coupled-line ports~~ done 2026-12-24 (decision 49) for
   symmetric pairs; open: unequal lines, three or more coupled feeds.
4. Low-frequency stabilisation (loop-star basis or Calderon-type
   preconditioner): Z cond ~1e5 at 1-3 GHz -> GMRES 150-330 its, and
   small Z errors amplified in S (decision 21 precision trap).
5. Multi-pin S-parameter parts from ODB++ (port-to-pin map in the JSON
   table, e.g. {"U1": {"file": "amp.s2p", "ports": [["1","3"],["2","3"]]}}),
   bottom-side parts.
6. Smaller: oblique ports in `find_ports`; read `matrix/stackup.xml`;
   solder mask following the trace contours / opened over pads; cos/sin
   phi antipad modes (only for antipads >> pad).

- Inner planes (2026-10-03): solid infinite planes done, validated vs
  openEMS (see baseline). Antipads: experimental m = 0 model (decision 22),
  confirmed against the refined openEMS reference (small / medium holes
  within ~16 %, large holes overshoot -> cos/sin phi modes); patterned planes and
  voids, finite board cavity, ODB `--planes` option (plane layer -> Stackup
  plane, antipads from its holes, refuse windows with voids under traces).

- ODB GCPW imports (2026-10-03): with `--mesh tri` a board window with a
  1 mm pour band was N ~ 9000 (grid: 22k), ~100 s/freq, GCPW feeds measured
  at the window edge. Wider bands / windows still need ACA or an iterative
  solver. The feed ground width is capped by the band (band - gap).
- ODB stackup import done (2026-10-03). matrix/stackup.xml (optional in
  the spec, full material data) is not read yet.
- ODB multilayer: patterned (non-solid) planes inside the stack can only be
  modelled as a meshed metal level (huge); solid ones are `planes=`.

- Full-wave vias (layered G_A^zz, G_A^zx, formulation-C correction) instead of
  the quasi-static vertical part; matters once k1 h is no longer small.
- Tri mesh with anisotropic edge band and oblique ports done (2026-10-03).
  Next: `find_ports` could now place ports along oblique traces at the
  window edge (today such a crossing gives a too-wide axis-aligned port);
  the finer tri mesh keeps a few 1-2 deg triangles at micron CAD steps
  (snap = 0.05 edge_cell is then < 2 um).
- Coupled-line / multimode ports. Lumped components: done (decision 23);
  next: multi-pin parts from ODB (pin-to-ground ports), bottom-side parts.
- Compressed / iterative solver done (decision 24). Next: a low-frequency-stable
  preconditioner (loop-star / Calderon) to cut GMRES iterations at 1-3 GHz,
  FreqInterp for compressed blocks.
- Frequency interpolation of Z: done (decision 21).
