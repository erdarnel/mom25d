"""Fast direct solver for meshes with internal ports.

    solver = SkeletonSolver(mesh, stack)
    result = solver.sweep(freqs, accuracy=1e-3)    # solves a few frequencies and interpolates S between them
    S, error = solver.solve([10e9, 20e9])          # only these frequencies

The physics are those of `mom25d.Solver(vias="quasi-static")` (same Green's
functions, same meshes); what differs is the way to the S-parameters:

1. cells       two triangles become one quadrilateral with fewer unknowns
2. tables      Green's functions of all pairs of metal levels, tabulated
3. tree        plan of the elimination, once per mesh
4. correction  elimination at each frequency, corrected with the residual of
               the full matrix, which also gives an error estimate
5. sweep       rational interpolation that picks the frequencies to solve

Supported are via ports (`Layout.add_via_port`) and the ports of
`Structure`. Feed-line and gap ports, lumped elements, apertures, antipad
frills and `Layout.add_thickness` need `mom25d.Solver`.
"""

import copy
import os
import threading
import time
import warnings
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from scipy.special import hankel2

from ..constants import C0, MU0
from ..layered import Dielectric, Stackup
from ..solver import SweepResult
from .cells import Cells, ExtraBranches
from .correction import TreeSolver, pade
from .sweep import AdaptiveSweep
from .tables import TableMaker

LATERAL_RESISTANCE = 10.0  # ohm in series with every source of a lateral port, taken out again afterwards
TIGHTEST = 1e-5  # smallest tolerance of the tree
SOLVE_ERROR = 2e-4  # estimated error of S from which on `solve` tightens the tolerance as well (films a few 10 nm thick need it; 2e-3 let
# a film of 24 nm, eps_r 12 on cells of 1 um through with an estimate of 1.3e-3 and C 2.5 times too large after 1e-11 of noise in the fit)
TYPICAL_CELL = 5e-6  # [m] the compiled kernels are made for cells of about this size
ROUNDING = 1e-6  # error of S from the single-precision matrix entries, which the residual does not show
SMALL_PIVOT = 1e-5  # smaller pivots mean that single precision may have lost too many digits
LONG_VIA = 0.1  # [rad] electrical length of a via above which its quasi-static model gets too inaccurate
RADIAL_WAVE = 1.0  # [ohm] part of the impedance of a via between two planes that may be left out without a warning


class PortSource(NamedTuple):
    """How a port is fed.

    segments : via segments with a gap, all at the voltage of the port
    sign     : +1 if the port current (into the plus terminal) flows down these segments, -1 if it flows up
    lateral  : for a port between two places of one metal the sources from the plus to the minus side,
               [((triangles, shares), (triangles, shares)), ...]. They all carry the same current.
    """

    name: str
    z_ref: float
    segments: list
    sign: int
    lateral: list


@dataclass
class SkeletonResult(SweepResult):
    """S-parameters of a sweep, with the methods of `SweepResult` (renormalize, connect, write_touchstone, ...).

    solved, error : as in `SweepResult`; `error` is the estimated largest error of any S-parameter, from the solver and
             the interpolation
    reason : why no more frequencies were solved: "accuracy" (reached), "grid" (all of them solved), or "noise" /
             "max_points" (stopped before the accuracy was reached)
    seconds : time spent per step
    """

    reason: str = ""
    seconds: dict = None


def _checked(freqs):
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if not freqs.size or not np.isfinite(freqs).all() or freqs.min() <= 0:
        raise ValueError("frequencies must be finite and positive; take a low one instead of 0")
    return freqs


def _scaled_mesh(mesh, scale):
    """The mesh with all lengths divided by `scale`."""
    if scale == 1:
        return mesh
    out = copy.copy(mesh)
    out.nodes, out.verts, out.centroid = mesh.nodes / scale, mesh.verts / scale, mesh.centroid / scale
    out.area, out.edge_len = mesh.area / scale**2, mesh.edge_len / scale
    out.vias = [replace(v, xy=(v.xy[0] / scale, v.xy[1] / scale), drill=v.drill / scale, pad=v.pad / scale,
                        antipad=None) for v in mesh.vias]
    return out


def _scaled_stack(stack, scale):
    """The stack with all lengths divided by `scale`; its surface impedances are the same at `scale` times the
    frequency."""
    if scale == 1:
        return stack
    layers = [Dielectric(d.t / scale, d.eps_r, d.tand) for d in stack.layers]
    sigma = None if stack.sigma is None else stack.sigma * scale
    rough = stack.roughness
    if rough:  # Rz, or (radius of the spheres, area ratio)
        rough = (rough[0] / scale, rough[1]) if np.ndim(rough) else rough / scale
    return Stackup(layers, dict(stack.metals), stack.top, sigma, stack.t / scale, stack.ground_loss,
                   dict(stack.planes) if stack.planes else None, rough, stack.bottom)


class SkeletonSolver:
    """S-parameters of a mesh with internal ports.

    mesh       : Mesh of a Layout or of a `Structure`
    stack      : Stackup, or a callable freq -> Stackup with the same levels at all frequencies (dielectrics that change
                 with frequency, such as conducting silicon)
    impedance  : callable freq -> (surface impedance per metal level, wall impedance of the vias) in ohm; default: that
                 of the stack
    resistance : series resistance per via segment in ohm, default 0
    ports      : [PortSource, ...]; default: the via ports of the layout
    tol        : relative accuracy of the skeletons. It changes speed and memory, hardly the result, see `correction`;
                 `sweep` tightens it by itself where necessary.
    threads    : default: environment variable MOM25D_THREADS, or 8, at most the number of processors
    verbose    : print a line per step

    Several Python threads may share a solver; their calls then run one after the other.
    """

    def __init__(self, mesh, stack, impedance=None, resistance=None, ports=None, tol=3e-3, threads=None, verbose=False):
        if not 0 < tol < 1 or not (threads is None or threads >= 1):
            raise ValueError(f"tol = {tol} must lie between 0 and 1, threads = {threads} be at least 1")
        stack_at = stack if callable(stack) else stack.at  # with the permittivities of the frequency
        self.mesh = mesh = self._prepared(mesh, stack_at(1e9))
        self._check(mesh)  # not earlier: antipads show only when the levels are in the order of the stack
        self.ports = self._layout_ports(mesh) if ports is None else list(ports)
        if not self.ports:
            raise ValueError("the mesh has no ports")
        self.tol = tol
        self.threads = threads or min(int(os.environ.get("MOM25D_THREADS", 8)), os.cpu_count() or 1)
        self.verbose = verbose
        self.seconds = {}
        self._lock = threading.RLock()
        self._limits = None  # lowest and highest frequency of the plan

        # Only the ratio of all lengths to the wavelength counts, and the kernels are made for the cells of chips.
        # Larger structures are computed in the reduced scale 1 : _scale at a frequency higher by the same factor.
        size = np.median(np.sqrt(mesh.area)) / TYPICAL_CELL
        self._scale = scale = 1 if 0.1 < size < 10 else 10.0 ** round(np.log10(size))

        if impedance is None:
            def impedance(freq):
                now = stack_at(freq)  # the via walls are smooth
                return np.full(len(mesh.layer_names), now.surface_impedance(freq), complex), now.surface_impedance(freq, rough=False)
        self._impedance = lambda freq: impedance(freq / scale)
        mesh = _scaled_mesh(mesh, scale)
        some_stack = _scaled_stack(stack_at(1e9), scale)
        level_z = {name: some_stack.level_z(name) for name in list(some_stack.metals) + list(some_stack.planes or [])}
        extra = ExtraBranches.from_mesh(mesh, level_z, resistance)
        self._via_ends = np.array([extra.z0, extra.z1])
        self._via_radius = np.array(extra.drill) / 2
        branches, excitation = self._sources(extra)
        cells = Cells(mesh, [level_z[name] for name in mesh.layer_names], extra)
        self._tree = TreeSolver(cells, self._impedance, branches, excitation, tol=tol, threads=self.threads,
                                image=some_stack.bottom == "gnd")
        diagonal = np.hypot(*np.ptp(mesh.verts.reshape(-1, 2), axis=0))
        self._stack = lambda freq: _scaled_stack(stack_at(freq / scale), scale)
        self._table = TableMaker(self._stack, mesh.layer_names, 1.02 * diagonal)
        self.n_unknowns = cells.n_branches + cells.n_cells

    @staticmethod
    def _check(mesh):
        layout = mesh.layout
        found = [text for text, there in (
            ("feed-line ports", getattr(layout, "ports", None)),
            ("gap ports or lumped elements", getattr(layout, "lumped", None) or getattr(layout, "components", None)),
            ("thick metal (add_thickness)", getattr(mesh, "n_walls", 0)),
            ("apertures in planes", getattr(mesh, "n_ap", 0)),
            ("a shielding box", getattr(mesh, "box", None) is not None),
            ("antipads", getattr(mesh, "n_frills", 0))) if there]
        if found:
            raise NotImplementedError(f"SkeletonSolver does not support {', '.join(found)}; use mom25d.Solver")

    @staticmethod
    def _prepared(mesh, stack):
        """The mesh as `Solver(vias="quasi-static")` uses it: without the filaments into which a full-wave `Solver` has
        split its barrels, and with the via segments in the order of the levels of the stack."""
        levels = mesh.layer_names + list(getattr(mesh, "planes", []))
        missing = [name for name in levels if name not in {**stack.metals, **(stack.planes or {})}]
        if missing:
            raise ValueError(f"{missing} are not levels of the stackup {list(stack.metals)}")
        if getattr(mesh, "auto_split", False):
            mesh = mesh.unsplit_barrels()
        order = sorted(levels, key=stack.level_z)
        if mesh.level_order != order:
            mesh.assign_levels(order)
        return mesh

    @staticmethod
    def _layout_ports(mesh):
        """The via ports of the layout: a gap at the end `at` of the via, port current flowing from the barrel into it: down at
        the lower end, up at the upper one."""
        ports = []
        for port in getattr(mesh.layout, "internal_ports", []):
            found = [(i, sign) for i, s in enumerate(mesh.via_segments) if s["via"] == port["via"]
                     for end, sign in (("bottom", 1), ("top", -1)) if s[end] == port["at"]]
            if len(found) != 1:
                raise ValueError(f"via port {port['name']}: no via segment ending on {port['at']!r}")
            ports.append(PortSource(port["name"], port["z_ref"], [found[0][0]], found[0][1], []))
        return ports

    def _sources(self, extra):
        """Numbers of the extra branches with a source, and the source voltages per driven group: a port, or a single
        source of a lateral port."""
        branches, groups, signs = [], [], []
        self._vertical = []  # (port, group)
        self._lateral = []  # (port, groups)
        n_groups = 0
        for p, port in enumerate(self.ports):
            if port.lateral:
                numbers = [extra.add_lateral(plus, minus, LATERAL_RESISTANCE) for plus, minus in port.lateral]
                own = list(range(n_groups, n_groups + len(numbers)))
                self._lateral.append((p, own))
            else:
                numbers = list(port.segments)
                own = [n_groups] * len(numbers)
                self._vertical.append((p, n_groups))
            branches += numbers
            groups += own
            signs += [port.sign] * len(numbers)
            n_groups = own[-1] + 1
        excitation = np.zeros((len(branches), n_groups))
        excitation[np.arange(len(branches)), groups] = signs
        return np.array(branches), excitation

    def _port_admittance(self, Y):
        """Admittance matrix of the ports from that of the driven groups.

        A port with a gap is one group. The k sources of a lateral port carry the same current i / k, because parallel
        voltage sources without impedance of their own would be badly determined; the port voltage is the mean of
        theirs, without the drop at their series resistance.
        """
        if not self._lateral:
            return Y
        ports_v, v = (np.array([pair[k] for pair in self._vertical], int) for k in (0, 1))
        ports_l = np.array([p for p, _ in self._lateral])
        rest = np.concatenate([groups for _, groups in self._lateral])
        share = np.zeros((len(rest), len(ports_l)))  # current of each source per ampere of its port
        start = 0
        for column, (_, groups) in enumerate(self._lateral):
            share[start:start + len(groups), column] = 1 / len(groups)
            start += len(groups)
        # source voltages V_l = from_current i + from_voltage V_v
        solved = np.linalg.solve(Y[np.ix_(rest, rest)], np.c_[share, -Y[np.ix_(rest, v)]])
        from_current, from_voltage = np.split(solved, [len(ports_l)], axis=1)
        impedance = share.T @ from_current - LATERAL_RESISTANCE * share.T @ share
        transfer = share.T @ from_voltage
        out = np.empty((len(self.ports), len(self.ports)), complex)
        current = np.linalg.inv(impedance)
        out[np.ix_(ports_l, ports_l)] = current
        out[np.ix_(ports_l, ports_v)] = -current @ transfer
        coupling = Y[np.ix_(v, rest)]
        out[np.ix_(ports_v, ports_l)] = coupling @ from_current @ current
        out[np.ix_(ports_v, ports_v)] = (Y[np.ix_(v, v)] + coupling @ from_voltage
                                         - coupling @ from_current @ current @ transfer)
        return out

    def _scattering(self, Y):
        root = np.sqrt([port.z_ref for port in self.ports])
        y = root[:, None] * Y * root
        one = np.eye(len(y))
        return np.linalg.solve((one + y).T, (one - y).T).T

    def _check_vias(self, low, freq):
        layers = self._stack(freq * self._scale).layers
        height = np.cumsum([0] + [d.t for d in layers])
        path = np.cumsum([0] + [d.t * np.sqrt(d.eps_r) for d in layers])  # length in vacuum with the same delay
        bottom, top = np.interp(self._via_ends, height, path)
        length = 2 * np.pi * freq * self._scale / C0 * (top - bottom).max(initial=0)
        if length > LONG_VIA:
            warnings.warn(f"the longest via measures {length:.2g} rad at {freq / 1e9:.4g} GHz, much for the quasi-static vias of "
                          "SkeletonSolver: coupling through stitched ground may come out too high. mom25d.Solver has "
                          "full-wave vias", stacklevel=3)
        # Between two planes a via launches a radial wave. The tree has its reactance, as an inductance, at the lowest frequency.
        left_out = 0.0
        sections = [self._stack(f * self._scale).via_sections(f * self._scale) for f in (low, freq)]
        for (_, _, k_low), (bottom, top, k) in zip(*sections):
            if k is not None:
                length = np.diff(np.clip(self._via_ends, bottom, top), axis=0)[0]
                wave = hankel2(0, k * self._via_radius) - 1j * hankel2(0, k_low * self._via_radius).imag
                ohm = 2 * np.pi * freq * self._scale * MU0 * length**2 / (4 * (top - bottom)) * abs(wave)
                left_out = max(left_out, ohm.max(initial=0))
        if left_out > RADIAL_WAVE:
            warnings.warn(f"vias between two planes or under a metal cover: SkeletonSolver leaves out up to {left_out:.2g} ohm of their "
                          f"impedance at {freq / 1e9:.4g} GHz, the wave between the planes. mom25d.Solver has it", stacklevel=3)

    # ---------------------------------------------------------------- solution
    def _timed(self, step, function, *args, **options):
        start = time.perf_counter()
        out = function(*args, **options)
        self.seconds[step] = self.seconds.get(step, 0.0) + time.perf_counter() - start
        return out

    def plan(self, low, high):
        """Plan the elimination for frequencies between `low` and `high` [Hz]."""
        low, high = _checked([low, high])
        self._check_vias(low, high)
        with self._lock:
            tables = [self._timed("tables", self._table, freq * self._scale) for freq in (low, high)]
            self._tree.tol = self.tol
            self._timed("plan", self._tree.plan, *tables)
            self._limits = low, high
        if self.verbose:
            print(f"  plan for {low / 1e9:g} to {high / 1e9:g} GHz: {self.n_unknowns} unknowns, "
                  f"tolerance {self.tol:.1e}, largest block {self._tree.largest[0]}", flush=True)

    def solve(self, freqs):
        """(S, error): S-parameters (F, P, P) and the estimated error of the solver at each of the frequencies [Hz].
        The tolerance is tightened only where that error is above `SOLVE_ERROR`; `sweep` goes on to the wanted accuracy."""
        freqs = _checked(freqs)
        with self._lock:
            if self._limits is None or freqs.min() < self._limits[0] or freqs.max() > self._limits[1]:
                self.plan(freqs.min(), freqs.max())
            solved = dict(zip(freqs, zip(*self._solve(freqs))))
            self._refine(solved, SOLVE_ERROR)
            self._tree.release()
        S, error = (np.array(x) for x in zip(*(solved[f] for f in freqs)))
        if error.max() > SOLVE_ERROR:
            warnings.warn(f"estimated error of the solver {error.max():.1e} at the tightest tolerance")
        return S, np.maximum(error, ROUNDING)

    def _solve(self, freqs):
        """As `solve`, for frequencies within the plan. The error is that of the skeletons alone."""
        cases = [(self._timed("tables", self._table, f), *self._impedance(f)) for f in np.array(freqs) * self._scale]
        try:
            self._timed("solve", self._tree.solve, cases)
        except ZeroDivisionError:
            raise ArithmeticError("a pivot of the elimination is 0; a different cell size usually helps") from None
        if self._tree.pivot.min() < SMALL_PIVOT:
            warnings.warn(f"the elimination met a pivot of only {self._tree.pivot.min():.0e}: the result may contain "
                          "rounding errors that the estimate does not show; a different cell size usually helps")
        S, error = [], []
        for sums in zip(self._tree.first, self._tree.second, self._tree.third):
            sums = [self._port_admittance(y) for y in sums]
            first, second, third = (self._scattering(y) for y in sums)
            before, last = abs(first - second).max(), abs(second - third).max()
            S.append(self._scattering(pade(*sums)))
            # the next term of the series is about the last one times the ratio of the last two
            error.append(last * min(1.0, last / max(before, 1e-12)))
        return np.array(S), np.array(error)

    def _refine(self, solved, limit):
        """Tighten the tolerance until the estimated error of all solved frequencies is below `limit`. True if anything
        was solved again. solved : {freq: (S, error)}, updated in place."""
        changed = False
        while (worst := max(error for _, error in solved.values())) > limit and self.tol > TIGHTEST:
            self.tol *= min(0.5, max(0.1, 0.7 * limit / worst))
            self.plan(*self._limits)
            again = [freq for freq, (_, error) in solved.items() if error > limit / 2]
            solved.update(zip(again, zip(*self._solve(again))))
            changed = True
        return changed

    def sweep(self, freqs, accuracy=1e-3, max_points=60):
        """S-parameters at all `freqs` [Hz].

        accuracy   : allowed error of any S-parameter. It holds for the solution of this mesh; how well the mesh
                     represents the structure is another matter.
        max_points : largest number of frequencies that are solved
        """
        freqs = _checked(freqs)
        if not accuracy > 0:
            raise ValueError(f"accuracy = {accuracy} must be positive")
        with self._lock:
            return self._sweep(freqs, accuracy, max_points)

    def _sweep(self, freqs, accuracy, max_points):
        self.seconds = {}
        self.plan(freqs.min(), freqs.max())

        def new_sweep():
            return AdaptiveSweep(freqs, len(self.ports), accuracy, max(1, self.threads // 2), max_points=max_points)

        adaptive, solved = new_sweep(), {}
        while not adaptive.done:
            batch = adaptive.next()
            solved.update(zip(batch, zip(*self._solve(batch))))
            if self._refine(solved, accuracy):  # the old solutions differ a little from the new ones: start over
                adaptive, batch = new_sweep(), list(solved)
            for freq in batch:
                adaptive.add(freq, *solved[freq])
            if self.verbose:
                print(f"  {len(solved)} frequencies solved, estimated error {adaptive.error:.1e}", flush=True)
        self._tree.release()
        S = self._timed("interpolation", adaptive.values, freqs)
        solver_error = max(error for _, error in solved.values())
        if solver_error > accuracy:
            warnings.warn(f"estimated error of the solver {solver_error:.1e} at the tightest tolerance")
        if adaptive.reason not in ("accuracy", "grid"):
            why = {"noise": "the solutions scatter too much", "max_points": f"max_points = {max_points} reached"}
            warnings.warn(f"estimated error of the interpolation {adaptive.error:.1e}: {why[adaptive.reason]}")
        z_ref = np.tile([port.z_ref for port in self.ports], (len(freqs), 1))
        unknown = np.full(z_ref.shape, complex(np.nan, np.nan))  # no feed lines
        return SkeletonResult(freqs, S, z_ref, unknown, z_ref, unknown, [port.name for port in self.ports],
                              solved=np.isin(freqs, list(solved)), error=max(solver_error, adaptive.error, ROUNDING),
                              reason=adaptive.reason, seconds=self.seconds)
