"""mom25d.skeleton: fast direct solver for meshes with internal ports, and Structure (metals of finite thickness)."""

import threading
import warnings

import numpy as np
from scipy.interpolate import CubicSpline
import pytest

pytest.importorskip("numba")
shapely = pytest.importorskip("shapely")

from mom25d import Dielectric, GHz, Layout, Solver, Stackup, Substrate, mm  # noqa: E402
from mom25d.constants import EPS0  # noqa: E402
from mom25d.layered import LayeredGreens  # noqa: E402
from mom25d.skeleton import SkeletonSolver, Slab, Structure, delaunay  # noqa: E402
from mom25d.skeleton.correction import _Crew  # noqa: E402
from mom25d.skeleton.quadmesh import find_fault, quad_mesh, simple_mesh  # noqa: E402
from mom25d.skeleton.sweep import AdaptiveSweep  # noqa: E402
from mom25d.skeleton import tables  # noqa: E402
from mom25d.skeleton.tables import GreenTable, TableMaker  # noqa: E402

um = 1e-6
SIGMA = 3.0e7


def singular(S):
    return np.linalg.svd(S, compute_uv=False).max()


def box(x0, y0, x1, y1):
    """Rectangle in micrometres."""
    return shapely.box(x0 * um, y0 * um, x1 * um, y1 * um)


def across(x, y0, y1):
    """Port line at x from y0 to y1, in micrometres."""
    return (x * um, y0 * um), (x * um, y1 * um)


def thin_line(length=150 * um, bottom="air"):
    """A line of thin metal over a meshed ground plane on conducting silicon."""
    chip = Structure([Slab(100 * um, 11.9, sigma=2.0), Slab(2 * um, 4.1), Slab(8 * um, 4.1, 1e-3)], bottom=bottom)
    chip.add_metal("ground", 101 * um, 1 * um, SIGMA, ground=True)
    chip.add_metal("signal", 107 * um, 1 * um, SIGMA)
    chip.add_polygon("ground", shapely.box(-20 * um, -30 * um, length + 20 * um, 30 * um))
    chip.add_polygon("signal", shapely.box(0, -4 * um, length, 4 * um))
    for name, x in (("P1", 0), ("P2", length)):
        chip.add_port(name, "signal", "ground", line=((x, -4 * um), (x, 4 * um)))
    return chip


# ---------------------------------------------------------------- parts
@pytest.mark.parametrize("bottom", ["gnd", "air"])
def test_tables(bottom):
    """The tabulated Green's functions are those of LayeredGreens, also with levels in different layers."""
    layers = [Dielectric(20 * um, 11.9, 0.2), Dielectric(4 * um, 4.1), Dielectric(3 * um, 6.6, 1e-3)]
    stack = Stackup(layers, {"a": 1, "b": 2, "c": 3}, bottom=bottom, ground_loss=False)
    names = ["a", "b", "c"]
    f, rho_max = 80 * GHz, 400 * um
    table = TableMaker(stack, names, rho_max)(f)
    exact = LayeredGreens(f, stack, rho_max=rho_max, levels=names)
    rho = np.random.default_rng(1).uniform(0.5 * um, rho_max, 100)
    x = np.sqrt(rho) * table.step
    k = x.astype(int)
    d = x - k
    for i in range(3):
        for j in range(3):
            c = table.smooth[i, j, k].T
            distance = 4 * np.pi * np.hypot(rho, table.dz[i, j])
            pair = exact.pair(i, j)
            A = ((c[6] * d + c[4]) * d + c[2]) * d + c[0] + table.cA[i, j] / distance
            V = ((c[7] * d + c[5]) * d + c[3]) * d + c[1] + table.cV[i, j] / distance
            assert abs((A - pair.gA(rho)) * distance).max() < 1e-6  # relative to the direct wave
            assert abs((V - pair.gV(rho)) * distance).max() < 1e-6 * max(1, abs(table.cV[i, j]))


def shapes():
    box = shapely.box  # in micrometres, as `quad_mesh` wants them
    ring = shapely.Point(0, 0).buffer(60, quad_segs=2).difference(shapely.Point(0, 0).buffer(48, quad_segs=2))
    return {
        "line": box(0, 0, 100, 8),
        "bend": box(0, 0, 80, 8).union(box(72, 0, 80, 60)),
        "tee": box(-50, 0, 50, 6).union(box(-3, 6, 3, 40)),
        "ring": ring.difference(box(40, -4, 80, 4)),
        "round hole": box(0, 0, 60, 40).difference(shapely.Point(30, 20).buffer(9)),
        "comb": shapely.union_all([box(0, 0, 60, 4)] + [box(6 * k, 4, 6 * k + 3, 30) for k in range(10)]),
    }


@pytest.mark.parametrize("angle", [0, 45, 17.3])
def test_quad_mesh(angle):
    """Every inner edge belongs to two triangles, the area is right, cells are triangles or quadrilaterals."""
    for name, shape in shapes().items():
        polygon = shapely.affinity.rotate(shape, angle, origin=(0, 0))
        plane = shapely.box(*polygon.buffer(25).bounds)
        for outline, options in ((polygon, {}), (plane, dict(ground=True, signal=polygon))):
            nodes, tris, cell = quad_mesh(outline, **options)
            corner = nodes[tris]
            u, v = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
            area = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
            assert area.sum() == pytest.approx(outline.area, rel=1e-4), name
            assert area.min() > 0, name
            edges = np.sort(tris[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), axis=1)
            edges, count = np.unique(edges, axis=0, return_counts=True)
            assert count.max() == 2, name
            middle = shapely.points(nodes[edges[count == 1]].mean(axis=1))
            assert shapely.distance(middle, outline.boundary).max() < 0.03, name  # no hanging nodes
            assert np.bincount(cell).max() == 2, name
            assert np.mean(np.bincount(cell) == 2) > 0.5, name  # mostly quadrilaterals, fewer around a round hole


def test_fine_ground_plane():
    """No fallback mesh if points of the coarse grid fall onto a line of the plan, or many nodes onto few edges."""
    line = shapely.box(-0.75, 0, 60, 6)
    vias = [(0, y, 1.2) for y in (1, 3, 5)]
    frame = shapely.box(-100, -100, 160, 110).difference(shapely.box(-85, -85, 145, 95))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for outline, places in ((shapely.box(-15, -20, 75, 26), vias), (frame, ())):
            nodes, tris, _ = quad_mesh(outline, places, edge=0.5, cell=2, largest=2.5, ground=True, signal=line)
            longest = np.linalg.norm(nodes[tris] - nodes[np.roll(tris, 1, 1)], axis=2).max()
            assert longest < 6


@pytest.mark.parametrize("width, number", [(8, 3), (12, 4), (24, 5)])
def test_cells_across(width, number):
    """Two edge cells and between them cells of at most 8 um: the eddy currents in a wide conductor need two."""
    xy, tri, cell = quad_mesh(shapely.box(0, 0, 200, width))
    line = shapely.LineString([(101.3, 0), (101.3, width)])
    assert len(np.unique(cell[shapely.intersects(shapely.polygons(xy[tri]), line)])) == number


def test_triangulation():
    """Random points in a square with a hole, and a wall through three points on a line. Every segment is an edge; at
    all other edges the two opposite angles are at most 180 degrees together, the mark of a Delaunay triangulation."""
    free = np.random.default_rng(3).uniform(0.1, 8.9, (300, 2))
    free = free[~((free > 3.9) & (free < 5.1)).all(1)]
    points = np.concatenate([[(0, 0), (9, 0), (9, 9), (0, 9)], [(4, 4), (5, 4), (5, 5), (4, 5)],
                             [(1, 1), (1, 2), (1, 8)], free])
    ring = np.array([(0, 1), (1, 2), (2, 3), (3, 0)])
    tri, edges = delaunay.triangulate(points, [*ring, *ring + 4, (8, 10)], holes=[(4.5, 4.5)])
    assert len(tri) == 2 * len(points) - 8
    assert {(8, 9), (9, 10)} < set(map(tuple, edges)) and len(edges) == 10
    corners = points[tri]
    along, back = np.roll(corners, -1, 1) - corners, np.roll(corners, 1, 1) - corners
    cross = along[..., 0] * back[..., 1] - along[..., 1] * back[..., 0]
    assert cross.min() > 0 and cross[:, 0].sum() / 2 == pytest.approx(80)
    sides, number = np.unique(np.sort(np.stack([np.roll(tri, -1, 1), np.roll(tri, 1, 1)], -1).reshape(-1, 2), 1),
                              axis=0, return_inverse=True)
    angles = np.bincount(number.ravel(), np.arctan2(cross, (along * back).sum(-1)).ravel())
    fixed = (sides[:, None] == edges).all(-1).any(1)
    assert angles[~fixed].max() < np.pi + 1e-9
    with pytest.raises(ValueError, match="crosses"):
        delaunay.triangulate(points[:4], [*ring, (0, 2), (1, 3)])


def test_simple_mesh():
    """The mesh that takes the place of a planned one that fails."""
    shape = shapely.Point(0, 0).buffer(30).difference(shapely.box(-8, -3, 11, 5))
    points, tri = simple_mesh(shape, 6)
    assert not find_fault(shape, points, tri)
    assert len(tri) > 100


def test_adaptive_sweep():
    """Two resonances and a delay: few points give the whole curve."""
    grid = np.linspace(1, 101, 401) * GHz

    def network(f):
        s = 1j * f / GHz
        y = 0.1 * s / (s**2 + 0.8 * s + 40**2) + 0.2 * s / (s**2 + 1.5 * s + 72**2)  # in series between the ports
        reflection = 1 / (1 + 100 * y)
        delay = np.exp(-2j * np.pi * f * 2e-12)
        return np.array([[reflection, 1 - reflection], [1 - reflection, reflection]]) * delay

    for at_once in (1, 3, 12):
        sweep = AdaptiveSweep(grid, 2, accuracy=1e-3, at_once=at_once)
        while not sweep.done:
            for f in sweep.next():
                sweep.add(f, network(f))
        exact = np.array([network(f) for f in grid])
        assert sweep.reason == "accuracy"
        assert len(sweep.freqs) <= 24
        assert abs(sweep.values() - exact).max() < 3e-3


def test_sweep_limits():
    """Frequencies that differ only by rounding count once, and the number of points can be limited."""
    grid = np.linspace(1, 100, 100) * GHz
    grid = np.sort(np.r_[grid, grid * (1 + 1e-14)])

    def network(f):
        return np.array([[0.5 * np.exp(-2j * np.pi * f * 5e-12)]])

    for limit in (1, 4, 60):
        sweep = AdaptiveSweep(grid, 1, accuracy=1e-12 if limit == 60 else 1e-3, max_points=limit)
        while not sweep.done:
            for f in sweep.next():
                sweep.add(f, network(f))
        assert len(sweep.freqs) <= max(2, limit)
        assert sweep.values(grid).shape == (200, 1, 1)


@pytest.mark.parametrize("resonance, coupling", [(30.5, 0.16), (45.5, 0.08), (45.5, 0.025)])
def test_hidden_resonance(resonance, coupling):
    """A coil with a loop of high quality next to it: no sign of the loop at the first points, so that all
    interpolants agree on a wrong curve. The control points have to find it."""
    grid = np.arange(1, 241) * GHz

    def network(f):
        w, w0 = 2 * np.pi * f, 2 * np.pi * resonance * GHz
        coil, loop, quality = 80e-12, 50e-12, 50
        Z = 1j * w * coil + 0.8 * np.sqrt(1 + 1j * f / (5 * GHz))
        Z += (w * coupling) ** 2 * coil * loop / (w0 * loop / quality + 1j * w * loop + w0**2 * loop / (1j * w))
        y = 50 * (1 / Z + 1j * w * 8e-15)
        return np.array([[(1 - y) / (1 + y)]])

    sweep = AdaptiveSweep(grid, 1, accuracy=1e-3)
    while not sweep.done:
        for f in sweep.next():
            sweep.add(f, network(f))
    exact = np.array([network(f) for f in grid])
    assert abs(sweep.values() - exact).max() < 5e-3


def test_crew():
    """Tasks may add tasks; an exception in one of them stops the crew and reaches the caller."""
    done = []

    def count(thread, n):
        done.append(n)
        if n:
            crew.add(0, count, [(n - 1,), (n - 1,)])

    crew = _Crew(3)
    crew.add(0, count, [(6,)])
    crew.run()
    assert len(done) == 2**7 - 1

    def fail(thread, n):
        if n == 5:
            raise ZeroDivisionError("pivot")
        crew.add(1, fail, [(n + 1,)])

    crew = _Crew(3)
    crew.add(0, fail, [(0,)])
    with pytest.raises(ZeroDivisionError, match="pivot"):
        crew.run()


# ---------------------------------------------------------------- against the dense solver
@pytest.mark.parametrize("bottom", ["air", "gnd"])
def test_line_on_silicon(bottom):
    """Same mesh in both solvers: the results agree within what the pairing of the triangles changes."""
    chip = thin_line(bottom=bottom)
    mesh = chip.mesh(edge=0.8 * um, cell=8 * um)
    freqs = [5 * GHz, 110 * GHz]
    S, error = chip.solver(mesh, tol=1e-3).solve(freqs)
    assert abs(S - chip.solve_dense(mesh, freqs)).max() < 5e-3
    assert error.max() < 1e-3
    assert singular(S) < 1 + 1e-5
    assert np.allclose(S, S.transpose(0, 2, 1), atol=1e-6)


def test_thick_conductor():
    """Four sheets joined by barrels stand for a thick conductor; both solvers agree on them."""
    chip = Structure([Slab(6 * um, 4.1), Slab(6 * um, 4.1)], bottom="gnd")
    chip.add_metal("top", 5 * um, 3 * um, SIGMA, sheets=4)
    chip.add_polygon("top", shapely.box(0, 0, 60 * um, 5 * um))
    for name, x in (("P1", 0), ("P2", 60 * um)):
        chip.add_port(name, "top", "gnd", line=((x, 0), (x, 5 * um)))
    mesh = chip.mesh(edge=1 * um)
    freqs = [10 * GHz, 100 * GHz]
    S, _ = chip.solver(mesh, tol=1e-3).solve(freqs)
    assert abs(S - chip.solve_dense(mesh, freqs)).max() < 5e-3


def test_via_models():
    """What the quasi-static vias of the fast solver cost: little on a chip. With vias="auto" the dense solver splits the barrels between the sheets
    into filaments. One of them can lie beside the copper of the narrower sheets; if it then enters these at the barrel axis, but the others at its own
    place, S is 0.007 off."""
    chip = Structure([Slab(10 * um, 4.1), Slab(5 * um, 4.1)], bottom="gnd")
    chip.add_metal("top", 10 * um, 3 * um, SIGMA, sheets=4)
    chip.add_polygon("top", box(0, 0, 60, 6))
    for name, x in (("P1", 0), ("P2", 60)):
        chip.add_port(name, "top", "gnd", line=across(x, 0, 6))
    S = {vias: chip.solve_dense(chip.mesh(), [100 * GHz], vias=vias) for vias in ("quasi-static", "full", "auto")}
    assert abs(S["auto"] - S["full"]).max() < 1.5e-3
    assert abs(S["quasi-static"] - S["full"]).max() < 4e-3


def test_port_direction():
    """The plus terminal of the second port on the lower metal: S21 changes its sign, in both solvers."""
    chip = thin_line(length=60 * um)
    chip.ports.pop()
    chip.add_port("P2", "ground", "signal", line=across(60, -4, 4))
    mesh = chip.mesh(edge=2 * um)
    S, _ = chip.solver(mesh).solve([1 * GHz])
    assert S[0, 1, 0].real < -0.9
    assert abs(S - chip.solve_dense(mesh, [1 * GHz])).max() < 5e-3


@pytest.mark.parametrize("kind", ["grid", "tri"])
def test_board_with_via_ports(kind):
    """An ordinary Layout on a circuit board, a hundred times larger than a chip. The cells of the two solvers differ
    (pairs of triangles, single triangles), so their results only meet on a fine mesh: at 10 GHz 0.027, 0.016 and 0.006
    apart with triangles of 0.8, 0.4 and 0.2 mm."""
    if kind == "tri":
        pytest.importorskip("numba")  # meshes without the triangle package too
    layout = Layout()
    layout.add_rect(-0.6 * mm, 0, 20.6 * mm, 1.1 * mm)
    layout.add_rect(8 * mm, 1.1 * mm, 9.1 * mm, 7 * mm)
    for name, x in (("P1", 0), ("P2", 20 * mm)):
        layout.add_via_port(name, layout.add_via(x, 0.55 * mm, drill=0.4 * mm, pad=0.6 * mm))
    mesh = layout.mesh(max_cell=0.4 * mm, edge_cell=0.1 * mm, kind=kind)
    board = Substrate(eps_r=3.55, h=0.508 * mm, tand=0.0027, sigma=5.8e7, ground_loss=False)
    freqs = np.array([1, 6, 10]) * GHz
    reference = Solver(mesh, board, verbose=False, vias="quasi-static").sweep(freqs)
    with pytest.warns(UserWarning, match="quasi-static vias"):  # 0.2 rad long at 10 GHz
        S, _ = SkeletonSolver(mesh, board.to_stackup()).solve(freqs)
    assert abs(S - reference.renormalize(50)).max() < 0.02


@pytest.mark.parametrize("order", [("ground", "line"), ("line", "ground")])
def test_layout_of_a_chip(order):
    """A Layout with a meshed ground, its levels drawn in any order. A full-wave Solver has used the mesh before and has split the shunt via into
    filaments; the fast solver takes the via as drawn."""
    layout = Layout()
    for name in order:
        margin = 20 if name == "ground" else 0
        layout.add_rect(-margin * um, -margin * um, (120 + margin) * um, (6 + margin) * um, layer=name)
    hole = dict(drill=2 * um, pad=2.2 * um, top="line", bottom="ground")
    for name, x in (("P1", 3), ("P2", 117)):
        layout.add_via_port(name, layout.add_via(x * um, 3 * um, **hole))
    layout.add_via(60 * um, 3 * um, **hole)
    mesh = layout.mesh(max_cell=4 * um, edge_cell=1 * um)
    stack = Stackup([Dielectric(50 * um, 4.1), Dielectric(8 * um, 4.1)], {"ground": 1, "line": 2}, bottom="air")
    full = Solver(mesh, stack, verbose=False)
    assert len(full.mesh.vias) == 6
    dense = Solver(mesh, stack, verbose=False, vias="quasi-static").sweep([60 * GHz]).S
    solver = SkeletonSolver(mesh, stack)
    S, _ = solver.solve([60 * GHz])
    assert len(solver.mesh.vias) == 3 and len(mesh.vias) == 6
    assert abs(S - dense).max() < 5e-3
    assert abs(S - full.sweep([60 * GHz]).S).max() < 1e-2


@pytest.mark.parametrize("roughness", [None, 3e-6, (0.2e-6, 5.0)])
def test_dispersion_roughness_and_port_ends(roughness, monkeypatch):
    """A board, solved at a reduced scale: permittivity that changes with frequency, rough foils, and a port at the upper end of its via."""
    monkeypatch.setattr(Solver, "SHEET_LOSS", False)  # SkeletonSolver has the one-face impedance on a Layout: compare like with like
    stack = Stackup([Dielectric(0.3 * mm, 3.6, 0.02, f_ref=1 * GHz), Dielectric(0.2 * mm, 3.6, 0.02, f_ref=1 * GHz)], {"low": 1, "top": 2},
                    sigma=5e7, roughness=roughness)
    layout = Layout()
    layout.add_rect(0, -0.3 * mm, 10 * mm, 0.3 * mm)
    layout.add_rect(-0.5 * mm, -1 * mm, 10.5 * mm, 1 * mm, layer="low")
    for name, x, at in (("P1", 0.3, "low"), ("P2", 9.7, "top")):
        layout.add_via_port(name, layout.add_via(x * mm, 0, 0.2 * mm, pad=0.25 * mm, bottom="low"), at=at)
    mesh = layout.mesh(0.25 * mm, edge_cell=0.05 * mm, kind="tri")
    freqs = [2 * GHz, 15 * GHz]
    plain = Stackup([Dielectric(d.t, d.eps_r, d.tand) for d in stack.layers], stack.metals, sigma=5e7)
    with pytest.warns(UserWarning, match="quasi-static vias"):
        S, S0 = (SkeletonSolver(mesh, st).solve(freqs)[0] for st in (stack, plain))
    dense, dense0 = (Solver(mesh, st, vias="quasi-static", method="dense", verbose=False).sweep(freqs).S for st in (stack, plain))
    assert abs(S - dense).max() < 0.02  # the cells differ, as in test_board_with_via_ports
    change = abs(dense - dense0)[1].max()
    assert change > 0.03
    assert abs((S - S0) - (dense - dense0)).max() < 0.03 * change  # that difference cancels here


def test_inner_plane():
    """Via ports between a line and a plane inside the stack."""
    layout = Layout()
    layout.add_plane("mid")
    layout.add_rect(0, 0, 100 * um, 6 * um, layer="line")
    for name, x in (("P1", 3), ("P2", 97)):
        layout.add_via_port(name, layout.add_via(x * um, 3 * um, drill=2 * um, pad=2.2 * um, top="line", bottom="mid"))
    mesh = layout.mesh(max_cell=3 * um, edge_cell=0.75 * um)
    stack = Stackup([Dielectric(8 * um, 4.1), Dielectric(8 * um, 4.1)], {"line": 2}, planes={"mid": 1})
    dense = Solver(mesh, stack, verbose=False, vias="quasi-static").sweep([60 * GHz]).S
    assert abs(SkeletonSolver(mesh, stack).solve([60 * GHz])[0] - dense).max() < 2e-3


def line_with_vias(length, width, drill, size, extra=lambda layout: None):
    """A line with a via port to ground at each end, all in micrometres."""
    layout = Layout()
    layout.add_rect(0, 0, length * um, width * um, layer="line")
    for name, x in (("P1", 3 / 8 * width), ("P2", length - 3 / 8 * width)):
        layout.add_via_port(name, layout.add_via(x * um, width / 2 * um, drill=drill * um, pad=1.05 * drill * um, top="line"))
    extra(layout)
    return layout.mesh(max_cell=size * um, edge_cell=size / 4 * um)


def test_two_ports_at_one_via():
    """A port at each end of one via segment: two sources in the same branch."""
    def both_ends(layout):
        via = layout.add_via(50 * um, 4 * um, drill=3 * um, pad=3.2 * um, top="line")
        for name, end in (("LOW", "gnd"), ("HIGH", "line")):
            layout.add_via_port(name, via, at=end)

    mesh = line_with_vias(100, 8, 3, 4, both_ends)
    stack = Stackup([Dielectric(8 * um, 4.1)], {"line": 1})
    freqs = [1 * GHz, 100 * GHz]
    dense = Solver(mesh, stack, verbose=False, vias="quasi-static").sweep(freqs).S
    assert abs(SkeletonSolver(mesh, stack).solve(freqs)[0] - dense).max() < 5e-3


def test_vias_between_planes():
    """The wave that a via launches between two planes is missing. That is harmless under a lid far above a chip, and on a board a warning says so."""
    freqs = [1 * GHz, 150 * GHz]
    chip, lid = line_with_vias(200, 8, 3, 4), Stackup([Dielectric(8 * um, 4.1), Dielectric(300 * um, 1)], {"line": 1}, top="pec")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        S, _ = SkeletonSolver(chip, lid).solve(freqs)
    assert abs(S - Solver(chip, lid, verbose=False, vias="quasi-static").sweep(freqs).S).max() < 5e-3
    board = line_with_vias(600, 40, 20, 20, lambda layout: layout.add_plane("upper"))
    stack = Stackup([Dielectric(100 * um, 4.1)] * 3, {"line": 1}, planes={"upper": 2})
    with pytest.warns(UserWarning, match="between two planes"):
        SkeletonSolver(board, stack).solve([60 * GHz])


# ---------------------------------------------------------------- against formulas
def capacitance(chip):
    """Of a structure whose ports all lie in parallel, at 1 GHz, with the default mesh."""
    S, _ = chip.solver().solve([1 * GHz])
    one = np.eye(len(chip.ports))
    return np.linalg.solve(one + S[0], one - S[0]).sum().imag / 50 / (2 * np.pi * GHz)


def plate(gap, width=6 * um, length=60 * um):
    """Capacitance per permittivity of a plate at the distance `gap` from a plane, with its fringing field."""
    def side(w):
        return 1 + 2 * gap / (np.pi * w) * (1 + np.log(np.pi * w / gap))

    return width * length / gap * side(width) * side(length)


@pytest.mark.parametrize("gap", [0.25 * um, 1 * um])
def test_close_to_ground(gap):
    """Metal much closer to the ground plane than its cells are long: the mirror image is as sharp as the source."""
    chip = Structure([Slab(20 * um, 4.1)], bottom="gnd")
    chip.add_metal("m", gap - 0.01 * um, 0.01 * um, SIGMA, sheets=1)
    chip.add_polygon("m", box(0, 0, 60, 6))
    chip.add_port("P1", "m", "gnd", line=across(0, 0, 6))
    assert capacitance(chip) == pytest.approx(4.1 * EPS0 * plate(gap), rel=0.02, abs=0)


@pytest.mark.parametrize("film, margin, tolerance", [(0.05 * um, 5, 0.03), (0.2 * um, 5, 0.03), (0.04 * um, 0.6, 0.03)])
def test_thin_film(film, margin, tolerance):
    """Two metals with a thin film of another permittivity between them: many images at small distances, and cells of
    the two plates that do not lie on top of each other."""
    chip = Structure([Slab(5 * um, 4.1), Slab(film, 7.0), Slab(10 * um, 4.1)])
    chip.add_metal("low", 4.5 * um, 0.5 * um, SIGMA)
    chip.add_metal("high", 5 * um + film, 0.5 * um, SIGMA)
    chip.add_polygon("low", box(-margin, -margin, 30 + margin, 20 + margin))
    chip.add_polygon("high", box(0, 0, 30, 20))
    chip.add_port("P1", "high", "low", line=across(0, 5, 15))
    fringe = plate(film, 20 * um, 30 * um) - 600 * um**2 / film  # partly in the other dielectric
    assert capacitance(chip) == pytest.approx(EPS0 * (7 * 600 * um**2 / film + 5.5 * fringe), rel=tolerance, abs=0)


@pytest.mark.parametrize("side, film, margin, edge_charge", [
    (10, 0.04, 0.3, 2.93), (10, 0.04, 3, 3.44), (30, 0.04, 3, 3.44), (10, 0.15, 3, 2.63), (30, 0.4, 3, 2.07)])
def test_plate_capacitor(side, film, margin, edge_charge):
    """Plates 1 um thick, the lower one larger: the outline of the upper one has to be a line of the lower mesh, and
    the sheet at the film must not be widened for a side wall. edge_charge: C beyond side^2 / film per length of the
    edge and permittivity, from panels in 2-D."""
    chip = Structure([Slab(300 * um, 4.1)])
    chip.add_metal("low", 150 * um, 1 * um, SIGMA)
    chip.add_metal("high", (151 + film) * um, 1 * um, SIGMA)
    chip.add_polygon("low", box(-margin, -margin, side + margin, side + margin))
    chip.add_polygon("high", box(0, 0, side, side))
    chip.add_port("P1", "high", "low", line=across(0, 0.3 * side, 0.7 * side))
    expected = 4.1 * EPS0 * um * (side**2 / film + 4 * side * edge_charge)
    assert capacitance(chip) == pytest.approx(expected, rel=0.035, abs=0)


def film_capacitance(chip, **sizes):
    """C of every port in farad at 1 GHz, the others shorted."""
    S, _ = chip.solver(mesh=chip.mesh(**sizes)).solve([1 * GHz])
    one = np.eye(len(chip.ports))
    return np.diag(np.linalg.solve(one + S[0], one - S[0])).imag / 50 / (2 * np.pi * GHz)


SIZES = [{}, dict(edge=1 * um, cell=3 * um), dict(edge=0.3 * um, cell=1.5 * um, largest=2 * um)]


@pytest.mark.parametrize("film, eps, margin", [(0.024 * um, 4.1, 0.6), (0.024 * um, 4.1, 5), (0.04 * um, 7.0, 5),
                                               (0.1 * um, 16.87, 0.6)])
@pytest.mark.parametrize("sizes", SIZES)
def test_thin_film_with_any_mesh(film, eps, margin, sizes):
    """The capacitance of a film does not depend on the margin of the larger plate or the cells (issue #12). From pull request #16. The
    formula has no side walls, which add 1-2 %; films of another permittivity are up to 6 % high on coarse cells."""
    chip = Structure([Slab(5 * um, 4.1), Slab(film, eps), Slab(10 * um, 4.1)])
    chip.add_metal("low", 4.5 * um, 0.5 * um, SIGMA)
    chip.add_metal("high", 5 * um + film, 0.5 * um, SIGMA)
    chip.add_polygon("low", box(-margin, -margin, 30 + margin, 20 + margin))
    chip.add_polygon("high", box(0, 0, 30, 20))
    chip.add_port("P1", "high", "low", line=across(0, 5, 15))
    fringe = plate(film, 20 * um, 30 * um) - 600 * um**2 / film
    C = film_capacitance(chip, **sizes)
    assert C == pytest.approx(EPS0 * (eps * 600 * um**2 / film + (eps + 4.1) / 2 * fringe), rel=0.065, abs=0)


@pytest.mark.parametrize("film, eps", [(0.04 * um, 9), (0.04 * um, 12), (0.024 * um, 12), (0.1 * um, 25)])
@pytest.mark.parametrize("sizes", SIZES[:2] + [dict(cell=1 * um, largest=1 * um)])
def test_thin_high_k_film(film, eps, sizes):
    """Films thinner than 100 nm of a permittivity well above the oxide (decision 117): the images close to the film are
    part of the fit of `GreenTable.split`; with a wide spacing C came out +16 % (9), +8 % (12), -33 % (24 nm, 12) on the default mesh.
    Cells of 1 um: the medium rule reaches 16 cells at a film (decision 118), before +21 % (24 nm, 12)."""
    chip = Structure([Slab(5 * um, 4.1), Slab(film, eps), Slab(10 * um, 4.1)])
    chip.add_metal("low", 4.5 * um, 0.5 * um, SIGMA)
    chip.add_metal("high", 5 * um + film, 0.5 * um, SIGMA)
    chip.add_polygon("low", box(-5, -5, 35, 25))
    chip.add_polygon("high", box(0, 0, 30, 20))
    chip.add_port("P1", "high", "low", line=across(0, 5, 15))
    assert film_capacitance(chip, **sizes) == pytest.approx(EPS0 * eps * 600 * um**2 / film, rel=0.06, abs=0)


def _image_table(distance, weight):
    """A GreenTable of one level whose smooth part is the sum of images of the given weights at the given distances [m]."""
    n, rho_max = 1500, 20e-6
    root = np.linspace(0, np.sqrt(rho_max), n + 1)
    f = sum(w / (4 * np.pi * np.sqrt(root**4 + d * d)) for w, d in zip(weight, distance)).astype(complex)
    spline = CubicSpline(root, np.stack([f, f], -1))
    smooth = (spline.c[::-1] * root[1] ** np.arange(4)[:, None, None]).transpose(1, 0, 2).reshape(1, 1, n, 8)
    return GreenTable(1e9, smooth, 1 / root[1], np.zeros((1, 1), complex), np.zeros((1, 1), complex), np.zeros((1, 1)), [], np.nan)


def test_fit_drops_an_image_when_ill_conditioned(monkeypatch):
    """Decision 122: `GreenTable.split` leaves out the farthest image (factor 0) while the condition number of its fit is
    above `FIT_CONDITION`, not below it, and keeps at least `MIN_IMAGES`. The fit of a table made of three images recovers them."""
    distance = 0.03e-6 * 1.5 ** np.arange(4)
    table = _image_table(distance[:3], [2.0, -1.0, 0.5])
    factors, _ = table.split(0, 0, distance, 1e-6)
    assert factors.shape == (4, 2) and np.all(factors != 0)  # 1e7 is not reached at this spacing
    monkeypatch.setattr(tables, "FIT_CONDITION", 1.0)
    factors, rest = table.split(0, 0, distance, 1e-6)
    assert np.all(factors[3] == 0) and np.all(factors[:3] != 0)
    monkeypatch.setattr(tables, "MIN_IMAGES", 2)
    factors, rest = table.split(0, 0, distance, 1e-6)
    assert np.all(factors[2:] == 0) and np.all(factors[:2] != 0)
    assert np.isfinite(rest).all()


@pytest.mark.parametrize("low, high", [
    (box(0, 0, 40, 20), box(20, 5, 60, 15)),
    (box(0, 0, 40, 22).difference(box(30, 8, 36, 14)), box(2, 2, 38, 20)),
    (shapely.affinity.rotate(box(-2, -2, 32, 17), 30, origin=(0, 0)), shapely.affinity.rotate(box(0, 0, 30, 15), 30, origin=(0, 0)))],
    ids=["partial", "hole", "oblique"])
def test_film_plates_of_any_shape(low, high):
    """Plates that overlap in part, with a hole, with oblique edges: a mesh without a warning, and the capacitance of the overlap, to which
    the metal of the port adds a few square micrometres. From pull request #16."""
    chip = Structure([Slab(5 * um, 4.1), Slab(10 * um, 4.1)])
    chip.add_metal("low", 4.998 * um, 0.002 * um, SIGMA, sheets=1)
    chip.add_metal("high", 5.022 * um, 0.002 * um, SIGMA, sheets=1)
    chip.add_polygon("low", low)
    chip.add_polygon("high", high)
    both = low.intersection(high)
    a, b = np.array(both.exterior.coords)[:2]
    chip.add_port("P1", "high", "low", line=(tuple(a + 0.3 * (b - a)), tuple(a + 0.7 * (b - a))))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = chip.mesh(edge=1 * um, cell=3 * um)
    corners = mesh.nodes[mesh.tris[mesh.tri_layer == mesh.layer_names.index("high")]][:, :, :2]
    port = shapely.area(shapely.polygons(corners)).sum() - high.area  # its metal lies over `low` as well
    assert 0 < port < 10 * um**2
    C = film_capacitance(chip, edge=1 * um, cell=3 * um)
    assert C == pytest.approx(4.1 * EPS0 * (both.area + port) / (0.024 * um), rel=0.04, abs=0)


@pytest.mark.parametrize("sizes", SIZES[:2])
@pytest.mark.parametrize("low, high", [(box(0, 0, 30, 20), box(-4, -4, 34, 24)), (box(-4, -4, 34, 24), box(0, 0, 30, 20)),
                                       (box(0, 0, 20, 20), box(10, 5, 30, 15))], ids=["small below", "small above", "crossing"])
def test_two_films_on_one_metal(low, high, sizes):
    """A metal between two films: the three get the outlines of each other. 0.3-0.5 of C when the smaller outline was lost in the larger one
    (pull request #16 found that such a case needs care)."""
    middle = box(-2, -2, 32, 22)
    chip = Structure([Slab(5 * um, 4.1), Slab(10 * um, 4.1)])
    for name, z, shape in (("low", 4.5, low), ("middle", 5.024, middle), ("high", 5.548, high)):
        chip.add_metal(name, z * um, 0.5 * um, SIGMA)
        chip.add_polygon(name, shape)
    for name, a, b, other in (("P1", "middle", "low", low), ("P2", "high", "middle", high)):
        edge = min(middle.bounds[2], other.bounds[2])
        chip.add_port(name, a, b, line=across(edge / um, 7, 13))
    expected = [4.1 * EPS0 * middle.intersection(other).area / (0.024 * um) for other in (low, high)]
    assert film_capacitance(chip, **sizes) == pytest.approx(expected, rel=0.06, abs=0)


def test_film_outline_in_the_mesh():
    """The outline of a plate above a long line is made of mesh edges, whatever its shape; the line stays whole."""
    line = shapely.box(0, 0, 120, 12)
    for plate_ in (shapely.box(30, 2, 45, 10), shapely.box(100, -3, 130, 7), shapely.Point(60, 6).buffer(4),
                   shapely.box(20, 1, 30, 11) | shapely.box(70, 1, 80, 11), shapely.box(50, -20, 58, 30)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nodes, tris, cell = quad_mesh(line, film=plate_)
        corners = nodes[tris]
        area = shapely.area(shapely.polygons(corners))
        assert area.sum() == pytest.approx(line.area, rel=2e-3)
        inside = shapely.area(shapely.intersection(shapely.polygons(corners), plate_)) / area
        assert (area * np.minimum(inside, 1 - inside)).sum() < 0.01 * plate_.area
        whole = np.bincount(cell, area)  # nor does a cell consist of a triangle below the plate and one beside it
        inside = np.bincount(cell, area * inside) / whole
        assert (whole * np.minimum(inside, 1 - inside)).sum() < 0.01 * plate_.area


# ---------------------------------------------------------------- ports, low frequencies, sweeps
def loop(side=80 * um, width=6 * um, gap=4 * um):
    """An open square loop without any ground plane, with a port across its gap."""
    chip = Structure([Slab(30 * um, 4.1)], bottom="air")
    chip.add_metal("top", 10 * um, 2 * um, SIGMA, sheets=4)
    outer = shapely.box(0, 0, side, side)
    ring = outer.difference(outer.buffer(-width, join_style="mitre"))
    middle = side / 2
    chip.add_polygon("top", ring.difference(shapely.box(middle - gap / 2, -um, middle + gap / 2, 2 * width)))
    lines = [((x, 0), (x, width)) for x in (middle - gap / 2, middle + gap / 2)]
    chip.add_port("P1", "top", "top", line=lines[0], minus_line=lines[1])
    return chip


def test_joints_of_the_sheets():
    """The barrels between the sheets of a metal do not short-circuit part of its inductance. They stand anywhere in the cells; with their current spread
    evenly over the triangle that they hit, the inductance was 3 % lower."""
    def inductance(joints):
        chip = Structure([Slab(10 * um, 4.1), Slab(5 * um, 4.1)], bottom="gnd")
        chip.add_metal("top", 10 * um, 3 * um, SIGMA, sheets=4)
        chip.add_polygon("top", box(0, 0, 80, 6))
        for name, x in (("P1", 0), ("P2", 80)):
            chip.add_port(name, "top", "gnd", line=across(x, 0, 6))
        mesh = chip.mesh(edge=1 * um, joints=joints)
        for via, triangles, shares in zip(mesh.vias, mesh.via_attach, mesh.via_share):
            for name, share in shares.items():
                centre = share @ mesh.centroid[triangles[name]]
                assert share.min() > 0 and share.sum() == pytest.approx(1)
                assert np.hypot(*(centre - via.xy)) < 0.02 * um
        S = chip.solver(mesh).solve([5 * GHz])[0][0]
        one = np.eye(2)
        return (-1 / np.linalg.solve(one + S, one - S)[1, 0]).imag

    assert inductance(5 * um) == pytest.approx(inductance(1000 * um), rel=5e-3, abs=0)


def two_bars(length, width, t, gap, sheets, **sizes):
    """Admittance matrix at 1 GHz of two bars beside each other, one port at the same end of each."""
    chip = Structure([Slab(40 * um, 4.0)], bottom="gnd")
    chip.add_metal("M", 5 * um, t * um, 5.8e7, sheets=sheets)
    for name, x in (("P1", 0), ("P2", width + gap)):
        chip.add_polygon("M", box(x, 0, x + width, length))
        chip.add_port(name, "M", "gnd", line=((x * um, 0), ((x + width) * um, 0)))
    S = chip.solver(mesh=chip.mesh(**sizes)).solve([1 * GHz])[0][0]
    return np.linalg.solve(np.eye(2) + S, np.eye(2) - S) / 50


@pytest.mark.filterwarnings("ignore:metal 'M'. conductors")
@pytest.mark.parametrize("sheets", [2, 4, 6])
def test_barrels_do_not_join_neighbours(sheets):
    """The barrels between the sheets of a metal (1 um) reach over a gap of 0.3 um to the next conductor (issue #13:
    1.3 S between the bars with 6 sheets)."""
    assert abs(two_bars(12, 2, 2, 0.3, sheets)[0, 1].real) < 1e-8


@pytest.mark.parametrize("sheets, low, high", [(2, 0.8, 1.05), (4, 0.85, 1.05)])
def test_capacitance_over_a_narrow_gap(sheets, low, high):
    """Two bars 2 um x 2 um, 0.5 um apart: 208 pF/m between them in 2-D (issue #14). The widened sheets of the two must
    not overlap."""
    sizes = dict(edge=0.15 * um)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        C = [-two_bars(length, 2, 2, 0.5, sheets, **sizes)[0, 1].imag / (2 * np.pi * GHz) for length in (10, 20)]
    assert any("0.5 um apart" in str(w.message) for w in caught) == (sheets < 4)
    assert low * 208e-12 < (C[1] - C[0]) / (10 * um) < high * 208e-12


def test_facing_side_walls():
    """Widening of sheets next to another side wall: SETBACK far away, and never half the gap."""
    from mom25d.skeleton.structure import SETBACK, _facing_setback, _gap_beside, _outward
    gap = np.array([1e-3, 0.1, 0.5, 1.0, 3.0, 5.0, np.inf])
    wide = _facing_setback(gap, 1.0)
    assert np.all(np.diff(wide) >= -1e-12) and np.all(wide <= gap / 2)
    assert wide[3:] == pytest.approx(SETBACK, rel=0.01)
    # a U: its arms face each other, its outside faces nothing
    xy = np.array([[0, 0], [3, 0], [3, 4], [2, 4], [2, 1], [1, 1], [1, 4], [0, 4]], float)
    tri = np.array([[0, 5, 7], [5, 6, 7], [0, 1, 5], [1, 4, 5], [1, 2, 4], [2, 3, 4]])
    beside = _gap_beside(xy, tri, 2.0)
    assert np.isinf(beside[[0, 1]]).all() and beside[3:7] == pytest.approx(1.0, abs=0.02)
    assert _outward(xy, tri)[0] == pytest.approx([-1, -1])


def _mutual_capacitance(width, thickness, gap, **mesh):
    """Capacitance per metre between two parallel lines over a ground (from two lengths), pF/m."""
    values = []
    for length in (10, 20):
        chip = Structure([Slab(40 * um, 4.0)], bottom="gnd")
        chip.add_metal("M", 5 * um, thickness * um, 5.8e7)
        for name, x in (("P1", 0), ("P2", width + gap)):
            chip.add_polygon("M", box(x, 0, x + width, length))
            chip.add_port(name, "M", "gnd", line=((x * um, 0), ((x + width) * um, 0)))
        S = chip.solver(chip.mesh(**mesh)).solve([1 * GHz])[0][0]
        Y = np.linalg.solve(np.eye(2) + S, np.eye(2) - S) / 50
        values.append(-Y[0, 1].imag / (2 * np.pi * GHz))
    return (values[1] - values[0]) / 10e-6 * 1e12


@pytest.mark.parametrize("edge, rel", [(0.08, 0.04), (0.3, 0.20)])
def test_narrow_lines_get_edge_cells(edge, rel):
    """Lines 1 um wide, 0.24 um apart (issue 14): they had one cell across whatever `edge`, 84 pF/m against 141 (2-D finite
    differences). Now the edge cell is applied: 143 pF/m with 0.08 um, 119 with the default 0.3 um."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _mutual_capacitance(1, 0.49, 0.24, edge=edge * um) == pytest.approx(141, rel=rel, abs=0)


def test_port_across_a_gap():
    """Resistance and inductance of a loop at low frequency against the direct-current resistance and the formula for
    a square loop of rectangular wire (Grover)."""
    side, width, gap, thickness = 80 * um, 6 * um, 4 * um, 2 * um
    chip = loop(side, width, gap)
    S, _ = chip.solver(chip.mesh(edge=2 * um)).solve([0.2 * GHz])
    Z = 50 * (1 + S[0, 0, 0]) / (1 - S[0, 0, 0])
    a = side - width  # between the centre lines
    section = width + thickness
    squares = (4 * a - gap) / width - 4 * 0.44  # a corner counts 0.56 squares
    resistance = squares / (SIGMA * thickness)
    inductance = 2e-7 * (4 * a - gap) * (np.log(2 * a / section) - np.log(1 + np.sqrt(2)) + np.sqrt(2) - 0.5
                                         + 0.2235 * section / a)
    assert Z.real == pytest.approx(resistance, rel=0.05)
    assert Z.imag / (2 * np.pi * 0.2 * GHz) == pytest.approx(inductance, rel=0.05, abs=0)


def _strip_with_neighbours(pitch=None):
    """A port along the middle of a strip 1 um wide, with a neighbour 0.6 um away on each side (issue 15)."""
    chip = Structure([Slab(20 * um, 4.1)], bottom="gnd")
    chip.add_metal("M1", 2 * um, 0.5 * um, 2.3e7)
    chip.add_metal("M2", 3 * um, 0.5 * um, 2.3e7)
    chip.add_polygon("M1", box(-10, -10, 10, 10))
    for x in (-1.6, 0, 1.6):
        chip.add_polygon("M2", box(x - 0.5, -3, x + 0.5, 3))
    chip.add_port("P1", "M2", "M1", line=((0, -3 * um), (0, 3 * um)), pitch=pitch)
    return chip


def test_port_barrels_fit_between_neighbours():
    """Barrels of the default size would make the added metal join the neighbours: they shrink until they fit; with a
    `pitch` given nothing is retried, so a pitch that is too coarse raises, a fine one works and gives the same result."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        S = [_strip_with_neighbours(p).solver(_strip_with_neighbours(p).mesh()).solve([1 * GHz])[0][0, 0, 0]
             for p in (None, 1.2 * um)]
        with pytest.raises(ValueError, match="join two conductors"):
            _strip_with_neighbours(1.8 * um).mesh()
    assert abs(S[0]) == pytest.approx(abs(S[1]), rel=0.05)
    with pytest.raises(ValueError, match="pitch"):
        _strip_with_neighbours(-1 * um)


@pytest.mark.parametrize("gap", [0.5, 1, 3])
def test_ports_at_a_narrow_gap(gap):
    """The metal that is added at a port line must not close the gap between two conductors in front of each other."""
    chip = Structure([Slab(5 * um, 4.1), Slab(10 * um, 4.1)], bottom="gnd")
    chip.add_metal("m", 8 * um, 1 * um, SIGMA)
    chip.add_polygon("m", box(0, 0, 30, 6))
    chip.add_polygon("m", box(30 + gap, 0, 60 + gap, 6))
    chip.add_port("P1", "m", "gnd", line=across(30, 0, 6))
    chip.add_port("P2", "m", "gnd", line=across(30 + gap, 0, 6))
    S, _ = chip.solver(chip.mesh(edge=1 * um)).solve([1 * GHz])
    assert abs(S[0, 1, 0]) < 2e-3
    chip.ports.clear()
    chip.add_port("P1", "m", "m", line=across(30, 0, 6), minus_line=across(30 + gap, 0, 6))
    S, _ = chip.solver(chip.mesh(edge=1 * um)).solve([1 * GHz])
    impedance = 50 * (1 + S[0, 0, 0]) / (1 - S[0, 0, 0])
    assert -1 / (2 * np.pi * GHz * impedance.imag) < 5e-15  # a small capacitance, no short circuit


def test_long_line():
    """A long line of small cells: single precision must do in the elimination, whatever the tolerance."""
    chip = Structure([Slab(20 * um, 4.1, 1e-3)], bottom="gnd")
    chip.add_metal("m", 5 * um, 1 * um, SIGMA, sheets=1)
    chip.add_polygon("m", box(0, 0, 1000, 2))
    for name, x in (("P1", 0), ("P2", 1000)):
        chip.add_port(name, "m", "gnd", line=across(x, 0, 2))
    mesh = chip.mesh(edge=0.5 * um, cell=2 * um, largest=6 * um)
    freqs = [1e6, 1 * GHz, 10 * GHz]
    S = [chip.solver(mesh, tol=tol).solve(freqs)[0] for tol in (3e-3, 1e-4, 1e-5)]
    assert abs(S[0] - S[1]).max() < 1e-5
    assert abs(S[0] - S[2]).max() < 1e-5


def test_two_threads_share_a_solver():
    chip = thin_line()
    solver = chip.solver(chip.mesh(edge=2 * um))
    freqs = [5 * GHz, 150 * GHz]
    alone = solver.solve(freqs)[0]
    found = {}

    def work(k):
        found[k] = [solver.solve(freqs[k:k + 1])[0][0] for _ in range(5)]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for k in range(2):
        assert len(found[k]) == 5
        assert max(abs(S - alone[k]).max() for S in found[k]) < 1e-5


def test_sweep():
    """The interpolated curve agrees with direct solutions between the solved frequencies."""
    chip = thin_line(length=400 * um)
    mesh = chip.mesh(edge=0.8 * um, cell=8 * um)
    solver = chip.solver(mesh)
    freqs = np.linspace(10, 200, 77) * GHz
    result = solver.sweep(freqs, accuracy=1e-3)
    assert result.reason == "accuracy"
    assert result.solved.sum() < 15 and result.error < 1e-3
    assert singular(result.S) < 1 + 2e-3
    check = freqs[[5, 23, 50, 70]]
    S, _ = solver.solve(check)
    assert abs(S - result.S[[5, 23, 50, 70]]).max() < 3e-3


def test_error_estimate():
    """With a coarse tolerance the estimate tells about the size of the error."""
    chip = thin_line()
    mesh = chip.mesh(edge=0.8 * um, cell=8 * um)
    good, _ = chip.solver(mesh, tol=1e-5).solve([100 * GHz])
    for tol in (3e-2, 3e-3):
        S, error = chip.solver(mesh, tol=tol).solve([100 * GHz])
        assert abs(S - good).max() < 10 * error[0] + 3e-5


def test_via_resistance():
    """Vias between two metals add the resistance of the field."""
    def line(sigma):
        chip = Structure([Slab(4 * um, 4.1), Slab(10 * um, 4.1)], bottom="gnd")
        chip.add_metal("low", 4 * um, 0.5 * um, SIGMA)
        chip.add_metal("high", 6 * um, 0.5 * um, SIGMA)
        chip.add_via_layer("v", "low", "high", sigma)
        chip.add_polygon("low", shapely.box(0, 0, 40 * um, 10 * um))
        chip.add_polygon("high", shapely.box(30 * um, 0, 70 * um, 10 * um))
        chip.add_polygon("v", shapely.box(31 * um, 1 * um, 39 * um, 9 * um))
        chip.add_port("P1", "low", "gnd", line=((0, 0), (0, 10 * um)))
        chip.add_port("P2", "high", "gnd", line=((70 * um, 0), (70 * um, 10 * um)))
        S, _ = chip.solver(chip.mesh(edge=1 * um)).solve([1 * GHz])
        return 50 * 2 * (1 - S[0, 1, 0]) / S[0, 1, 0]  # series impedance of a short line

    height, area = 1.5 * um, (8 * um) ** 2
    difference = (line(2e4) - line(1e7)).real
    assert difference == pytest.approx(height / area * (1 / 2e4 - 1 / 1e7), rel=0.1)


def two_metals():
    chip = Structure([Slab(4 * um, 4.1), Slab(12 * um, 4.1)], bottom="gnd")
    chip.add_metal("low", 4 * um, 0.5 * um, SIGMA)
    chip.add_metal("high", 7 * um, 0.5 * um, SIGMA)
    chip.add_via_layer("v", "low", "high", 1e7)
    return chip


def test_vias_of_two_conductors():
    """Vias closer than 1.6 um are joined to one field, but only within a conductor."""
    chip = two_metals()
    for name, y in (("P1", 0), ("P2", 4.5)):
        chip.add_polygon("high", box(0, y, 60, y + 4))
        chip.add_polygon("low", box(15, y, 60, y + 4))
        chip.add_polygon("v", box(20, y + 0.2, 40, y + 3.8))
        chip.add_port(name, "high", "gnd", line=across(0, y, y + 4))
    S, _ = chip.solver(chip.mesh(edge=1 * um)).solve([1 * GHz])
    assert abs(S[0, 1, 0]) < 0.02  # a small capacitance, no connection


def test_vias_to_ground():
    """Drawn twice, the vias still count once; the lower end of a via layer can be the ground plane."""
    chip = Structure([Slab(10 * um, 4.1)], bottom="gnd")
    chip.add_metal("m", 4 * um, 0.5 * um, SIGMA)
    chip.add_via_layer("v", "m", "gnd", 1e4)
    chip.add_polygon("m", box(0, 0, 20, 10))
    for _ in range(2):
        chip.add_polygon("v", box(10, 1, 18, 9))
    chip.add_port("P1", "m", "gnd", line=across(0, 0, 10))
    S, _ = chip.solver(chip.mesh(edge=1 * um)).solve([1 * GHz])
    Z = 50 * (1 + S[0, 0, 0]) / (1 - S[0, 0, 0])
    assert Z.real == pytest.approx(4 * um / (1e4 * 64 * um**2), rel=0.05)


def test_structure_errors():
    """What cannot be meshed as drawn raises an error that names the place."""
    def error(text, *steps):
        chip = two_metals()
        chip.add_polygon("low", box(0, 0, 60, 10))
        chip.add_polygon("high", box(0, 0, 60, 10))
        with pytest.raises(ValueError, match=text):
            for step in steps:
                step(chip)
            chip.mesh()

    def port(plus="high", minus="low", line=across(0, 0, 10), **options):
        return lambda chip: chip.add_port("P1", plus, minus, line, **options)

    error("does not lie on the metal", port(line=across(-3, 0, 10)))
    error("'low' lies between", port(minus="gnd"))
    error("must be positive", port(z_ref=0))
    error("length", port(line=across(0, 5, 5)))
    error("minus_line", port(minus="high"))
    error("does not lie on both", port(), lambda chip: chip.add_polygon("v", box(70, 0, 72, 2)))
    error("has no polygons", port(), lambda chip: chip.metals["low"].polygons.clear())
    error("overlap in height", port(), lambda chip: (chip.add_metal("m", 7.2 * um, 1 * um, SIGMA),
                                                    chip.add_polygon("m", box(50, 0, 80, 10))))
    error("pass through the metal 'm'", port(line=across(60, 0, 10)), lambda chip: (
        chip.add_metal("m", 5.5 * um, 0.5 * um, SIGMA), chip.add_polygon("m", box(0, 0, 20, 10)),
        chip.add_polygon("v", box(5, 2, 10, 7))))
    for wrong in (dict(t=0), dict(sigma=-1), dict(sheets=0)):
        with pytest.raises(ValueError, match="must be positive"):
            two_metals().add_metal(**{**dict(name="m", z=9 * um, t=1 * um, sigma=SIGMA), **wrong})
    with pytest.raises(ValueError, match="must be positive"):
        Slab(1 * um, 0)


def test_structure_warnings():
    chip = two_metals()
    chip.metals["high"].sheets = 1
    for metal in ("low", "high"):
        chip.add_polygon(metal, box(0, 0, 60, 10))
    chip.add_port("P1", "high", "low", line=across(0, 0, 10))
    with pytest.warns(UserWarning, match="use sheets=2"):
        chip.metals["high"].z = 5 * um
        mesh = chip.mesh()
    chip.add_polygon("high", box(50, 0, 80, 10))
    with pytest.raises(ValueError, match="changed after"):
        chip.solver(mesh)


def test_refuses_what_it_cannot_do():
    layout = Layout()
    layout.add_rect(0, 0, 10 * mm, 1 * mm)
    layout.add_port("P1", (0, 0.5 * mm), "-x", 1 * mm, 5 * mm)
    layout.add_port("P2", (10 * mm, 0.5 * mm), "+x", 1 * mm, 5 * mm)
    board = Substrate(eps_r=3.55, h=0.508 * mm).to_stackup()
    with pytest.raises(NotImplementedError, match="feed-line"):
        SkeletonSolver(layout.mesh(max_cell=1 * mm), board)
    layout = Layout()
    layout.add_rect(0, 0, 10 * mm, 1 * mm)
    layout.add_rect(11 * mm, 0, 20 * mm, 1 * mm)
    layout.add_gap_port("P1", (10 * mm, 0.5 * mm), (11 * mm, 0.5 * mm), 1 * mm)
    with pytest.raises(NotImplementedError, match="gap ports"):
        SkeletonSolver(layout.mesh(max_cell=1 * mm), board)
    layout = Layout()  # a via through a plane; no Solver has put the levels of this mesh in the order of the stack
    layout.add_plane("plane")
    for name in ("high", "low"):
        layout.add_rect(0, 0, 100 * um, 8 * um, layer=name)
        layout.add_via_port(name, layout.add_via(4 * um, 4 * um, drill=3 * um, pad=3.2 * um, top=name, bottom="plane"))
    layout.add_via(96 * um, 4 * um, drill=3 * um, pad=3.2 * um, antipad=6 * um, top="high", bottom="low")
    stack = Stackup([Dielectric(8 * um, 4.1)] * 3, {"low": 1, "high": 3}, planes={"plane": 2})
    with pytest.raises(NotImplementedError, match="antipads"):
        SkeletonSolver(layout.mesh(max_cell=4 * um), stack)
    with pytest.raises(ValueError, match="no ports"):
        thin_line_without_ports = Structure([Slab(5 * um, 4.1)])
        thin_line_without_ports.add_metal("m", 5 * um, 1 * um, SIGMA)
        thin_line_without_ports.add_polygon("m", shapely.box(0, 0, 50 * um, 5 * um))
        thin_line_without_ports.mesh()
    chip = thin_line(length=60 * um)
    with pytest.raises(ValueError, match="tol"):
        chip.solver(tol=0)
    solver = chip.solver(chip.mesh(edge=2 * um))
    for freqs in ([], [0, 1 * GHz], [np.nan], [np.inf]):
        with pytest.raises(ValueError, match="frequencies"):
            solver.solve(freqs)
        with pytest.raises(ValueError, match="frequencies"):
            solver.sweep(freqs)
