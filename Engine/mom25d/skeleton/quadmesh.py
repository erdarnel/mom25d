"""Mesher for planar metal that uses quadrilaterals wherever it can.

`quad_mesh` turns one metal level (a shapely polygon) into triangles, most of
which form pairs: two triangles with the same cell number are one
quadrilateral.

The nodes come first. `ladders` divides a signal conductor by rungs that run
from every edge node to the opposite edge, so that both sides get matching
nodes; at bends the rungs are mitres. Points on the rungs give one narrow
cell at each metal edge, where the current crowds, and long cells along the
conductor. `groundmesh` does the same for a ground plane, with the outline of
the signals above as the guide line and further lines beside it.

This module does the rest:

1. *Triangulation.* All planned lines are segments of a constrained Delaunay
   triangulation, which adds no points of its own. Between two rungs it only
   draws the diagonals; at branches it fills the remaining area from the
   points that are there. Every edge is shared by the triangles on its two
   sides, so there are no hanging nodes.
2. *Pairing.* Neighbouring triangles are joined to quadrilaterals by a
   matching with the largest total weight. A greedy choice would leave more
   single triangles behind.
3. *Check.* The area, the outline, the connections and the holes of the
   finished mesh are compared with the metal. If they do not agree, a simple
   triangulation with additional points takes the place of the planned one,
   and a warning says where.

The error of the characteristic impedance comes almost only from the width of
the edge cell, not from the number of cells across, and the number of
unknowns hardly depends on this width. A useful choice is an edge cell of
0.3 um with cells up to 30 um long, or 20 um if conductors are narrower than
4 um.

All lengths are in micrometres.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import shapely
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Point, Polygon

from . import delaunay
from .groundmesh import MITRE, cut_long_lines, divide_lines, far_points, film_plan, ground_plan
from .ladders import area_error, clean_rings, conductor_plan, parts, plan_segments, rings

# Defaults that rarely need a change; 0 stands for the value in brackets.
TUNING = dict(
    second_line=0.0,  # second line along all conductor edges, in edge cells (none); for reference meshes
    gap_line=4.0,     # the same only at edges with a narrow gap in front of them, in edge cells (none)
    narrow_gap=0.5,   # a gap is narrow below this share of the conductor width. 1.2 with gap_line = 3 helps
                      # narrow-band coupled filters (band-pass at 170 GHz: error of S 0.036 -> 0.025 with
                      # 19 % more unknowns)
    length=0.0,       # largest cell length along a conductor (largest); at most aspect x conductor width
    core=0.0,         # largest cell across, between the edge cells (cell; 1.5 cell in a ground plane). Wide metal in
                      # the field of others needs two: with one, a coil of 12 um metal had 27 % too much loss at 9 GHz
    ground_line=0.0,  # first cell of a ground plane beside the outline of the signals (cell / 2)
    growth=1.0,       # increase of the cell length per unit of distance from ends, branches and vias
    bend=0.0,         # cell length at 45-degree bends in conductor widths (bends do not refine the mesh)
)

MANY_PAIRS = 10000  # above this number of possible pairs the matching is found by linear programming


def quad_mesh(polygon, vias=(), edge=0.3, cell=8.0, largest=20.0, aspect=30.0, ground=False, signal=None,
              film=None, **tuning):
    """Mesh one metal level with quadrilaterals and a few triangles.

    polygon: shapely Polygon or MultiPolygon in um.
    vias: (n, 3) x, y and diameter in um of the vias that end on this level.
    edge: width of the narrow cells along the metal edges.
    cell: normal cell width.
    largest: largest cell length along a conductor, and largest cell of a ground plane.
    aspect: largest ratio of the cell length to the width of the conductor.
    ground: mesh the metal as a ground plane under `signal`, the union of the signal metals. Without
        `signal` it is meshed like a conductor.
    film: metals that face this level across a film much thinner than the cells, one shape or a list; the
        outline of each becomes a line of the mesh.
    tuning: replaces values of `TUNING`.

    Returns the nodes (n, 2) in um, the triangles (m, 3) and the cell number of every triangle (m,): two
    triangles with the same number form a quadrilateral. The outline of the mesh follows the metal within
    about 0.02 um. Overlapping polygons are united first. Warns if a part of the metal needs the simple
    fallback mesh and raises ValueError if that is not valid either.
    """
    options = mesh_options(edge, cell, largest, aspect, signal if ground else None, tuning)
    options.films = [film] if hasattr(film, "geom_type") else list(film or ())
    options.film = shapely.union_all(options.films) if options.films else None
    if not polygon.is_valid:  # metal that overlaps, touches along a side or crosses itself
        polygon = shapely.union_all(shapely.make_valid(shapely.get_parts(polygon)))
    pieces = [_without_dust(piece) for piece in parts(polygon)]
    if not pieces:
        raise ValueError("quad_mesh: the polygon has no area")
    outlines = [ring for piece in pieces for ring in rings(piece)]
    level_edges = np.concatenate(outlines), np.concatenate([np.roll(ring, -1, 0) for ring in outlines])
    nodes, triangles, cells = [], [], []
    n_nodes = n_cells = 0
    for piece in pieces:
        own_vias = [via for via in vias if piece.distance(Point(via[0], via[1])) < 1e-6]
        points, corners, lines = _mesh_piece(piece, own_vias, options, level_edges)
        numbers = pair_triangles(points, corners, lines, options.films)
        nodes.append(points)
        triangles.append(corners + n_nodes)
        cells.append(numbers + n_cells)
        n_nodes += len(points)
        n_cells += numbers.max() + 1
    return np.concatenate(nodes), np.concatenate(triangles), np.concatenate(cells)


def mesh_options(edge, cell, largest, aspect, signal, tuning):
    """All options of a mesh in one object, with the zeros of `TUNING` replaced by their meaning."""
    unknown = set(tuning) - set(TUNING)
    if unknown:
        raise TypeError(f"unknown mesh options: {', '.join(sorted(unknown))}")
    if not all(value > 0 for value in (edge, cell, largest, aspect)):
        raise ValueError("quad_mesh: edge, cell, largest and aspect must be positive")
    if signal is not None and signal.is_empty:
        signal = None
    options = SimpleNamespace(edge=edge, cell=cell, largest=largest, aspect=aspect, signal=signal,
                              **{**TUNING, **tuning})
    options.length = options.length or largest
    options.core = options.core or (cell if signal is None else 1.5 * cell)
    options.ground_line = options.ground_line or 0.5 * cell
    return options


def _without_dust(polygon):
    """Polygon without holes below the resolution: narrower than 2 nm, or less than 0.05 um large."""
    holes = [Polygon(ring) for ring in polygon.interiors]
    kept = [hole.exterior for hole in holes
            if np.ptp(hole.exterior.coords, 0).max() > 0.05
            and (hole.area > 2e-3 * hole.length or not hole.buffer(-1e-3).is_empty)]
    return polygon if len(kept) == len(holes) else Polygon(polygon.exterior, kept)


def _mesh_piece(polygon, vias, options, level_edges):
    """Checked mesh of a single polygon: points, triangles and the segments meant as cell borders."""
    if options.film is not None and options.signal is None and any(
            polygon.buffer(-0.05).intersects(shapely.boundary(film)) for film in options.films):
        try:
            points, triangles, lines = _planned_mesh(polygon, vias, options, level_edges, True)
            if not find_fault(polygon, points, triangles):
                return points, triangles, lines
        except Exception:  # then without the outline of the other metal
            pass
        warnings.warn("quad_mesh: no mesh with the outline of the metal beyond a thin film; the capacitance between "
                      "the two can be far too small, use small cells", RuntimeWarning, stacklevel=3)
    try:
        points, triangles, lines = _planned_mesh(polygon, vias, options, level_edges)
        fault = find_fault(polygon, points, triangles)
    except Exception as error:  # whatever goes wrong in a plan, the simple mesh does not depend on it
        fault = f"{type(error).__name__}: {error}"
    if not fault:
        return points, triangles, lines
    bounds = ", ".join(f"{value:.1f}" for value in polygon.bounds)
    where = f"face with the bounds ({bounds}) um"
    warnings.warn(f"quad_mesh uses the simple fallback mesh for the {where}: {fault}", RuntimeWarning,
                  stacklevel=3)
    # corners that miss another edge by a rounding error spoil every mesh: then try the outline on a 1 nm grid
    rounded = shapely.set_precision(polygon, 1e-3)
    for shape in (polygon, rounded):
        if shape.geom_type != "Polygon":
            continue
        try:
            points, triangles = simple_mesh(shape, options.cell)
            fault = find_fault(shape, points, triangles)
        except Exception as error:
            fault = f"{type(error).__name__}: {error}"
        if not fault:
            return points, triangles, ()
    raise ValueError(f"quad_mesh: no valid mesh for the {where}: {fault}")


def _planned_mesh(polygon, vias, options, level_edges, film=False):
    """Mesh from the plan of a conductor, of one beside a thin film, or, if the options hold a signal, of a ground
    plane."""
    if options.signal is None and not film:
        points, segments = plan_segments(conductor_plan(polygon, vias, options, level_edges))
        extra = np.zeros((0, 2))
    else:
        plan, region = (film_plan if film else ground_plan)(polygon, vias, options)
        points, segments = cut_long_lines(*plan_segments(plan), options.largest)
        extra = far_points(region, points, options.largest)
    middle = shapely.points(points[segments].mean(1))
    segments = segments[shapely.distance(middle, polygon) < 0.04]  # no lines across holes and notches
    segments, extra = divide_lines(points, segments, extra, 0.05 * options.largest)
    return triangulate(points, segments, hole_points(polygon.interiors), extra)


# ---------------------------------------------------------------- triangulation
def hole_points(outlines):
    """One point inside every hole, given by its outline."""
    points = []
    for ring in outlines:
        hole = Polygon(ring)
        if not hole.is_valid:
            hole = hole.buffer(0)
        points.append(max(parts(hole), key=lambda part: part.area).representative_point().coords[0])
    return points


def triangulate(points, segments, holes, extra):
    """Constrained Delaunay triangulation without additional points.

    extra: further points, most of them on no segment; in `segments` their numbers follow those of
    `points`. Points that are not used are dropped. Returns the points, the triangles and the segments in
    the new numbering.
    """
    n_planned = len(points)
    points = np.concatenate([points, extra])
    used = np.zeros(len(points), bool)
    used[segments.ravel()] = True
    used[n_planned:] = True
    number = np.cumsum(used) - 1
    points = points[used]
    triangles, lines = delaunay.triangulate(points, number[segments], holes)
    in_mesh, triangles = np.unique(triangles, return_inverse=True)
    return points[in_mesh], triangles.reshape(-1, 3), np.searchsorted(in_mesh, lines)


def simple_mesh(polygon, cell):
    """Fallback: the outline divided into pieces of at most one cell, and a grid of points in the metal."""
    vertices, segments = [], []
    outlines = clean_rings(polygon)
    for corners in outlines:
        first = len(vertices)
        for start, end in zip(corners, np.roll(corners, -1, 0)):
            n = max(1, int(np.ceil(np.hypot(*(end - start)) / cell)))
            vertices += [start + (end - start) * k / n for k in range(n)]
        number = np.arange(first, len(vertices))
        segments.append(np.c_[number, np.roll(number, -1)])
    x0, y0, x1, y1 = polygon.bounds
    x, y = np.meshgrid(np.arange(x0 + cell / 2, x1, cell), np.arange(y0 + cell / 2, y1, cell))
    grid = np.c_[x.ravel(), y.ravel()]
    grid = grid[shapely.contains_xy(polygon.buffer(-cell / 2), *grid.T)]
    points, triangles, _ = triangulate(np.array(vertices), np.concatenate(segments), hole_points(outlines[1:]), grid)
    return points, triangles


def triangle_sides(triangles):
    """Sides (3 m, 2) of all triangles, smaller node first: first those opposite node 0, then 1, then 2."""
    sides = np.concatenate([triangles[:, [1, 2]], triangles[:, [2, 0]], triangles[:, [0, 1]]])
    return np.sort(sides, 1)


def find_fault(polygon, points, triangles):
    """Reason why a mesh does not fit its polygon, an empty string if it does."""
    a, b, c = np.moveaxis(points[triangles], 1, 0)
    area = abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
    if not abs(area.sum() - polygon.area) < area_error([polygon]):
        return f"the mesh covers {area.sum():.6g} um^2 instead of {polygon.area:.6g} um^2"
    if not area.min() > 1e-7:
        return "a triangle has no area"
    sides, count = np.unique(triangle_sides(triangles), axis=0, return_counts=True)
    if count.max() > 2:
        return "more than two triangles share a side"
    middle = points[sides[count == 1]].mean(1)
    distance = shapely.distance(shapely.points(middle), shapely.boundary(polygon)).max()
    if not distance < 0.05:
        return f"the mesh has an open side {distance:.3g} um away from the outline"
    return _connection_fault(polygon, points, triangles, sides, count)


def _connection_fault(polygon, points, triangles, sides, count):
    """Reason why a mesh joins or separates metal in another way than its polygon, else an empty string.

    A closed slot or a lost neck a few nanometres wide changes neither the area nor the open sides enough
    to be seen there.
    """
    first, second = _neighbours(triangles, len(points))[:2]
    links = csr_matrix((np.ones(len(first)), (first, second)), (len(triangles), len(triangles)))
    n_parts = connected_components(links, directed=False)[0]
    if n_parts > 1:
        return f"the mesh falls into {n_parts} separate parts"
    n_holes = 1 - (len(np.unique(triangles)) - len(sides) + len(triangles))  # Euler's formula
    if n_holes != len(polygon.interiors):
        fault = f"the mesh has {n_holes} holes instead of {len(polygon.interiors)}"
        for growth in (-1e-3, 1e-3):  # are there necks or slots below the resolution of the point numbers?
            pieces = parts(polygon.buffer(growth, **MITRE))
            if len(pieces) == 1 and len(pieces[0].interiors) == n_holes:
                break
        else:
            return fault
        warnings.warn(f"quad_mesh ignores a neck or a slot narrower than 2 nm: {fault}", RuntimeWarning,
                      stacklevel=5)
    outline = np.concatenate([places for ring in rings(polygon)
                              for places in (ring, (ring + np.roll(ring, -1, 0)) / 2)])
    open_sides = shapely.STRtree(shapely.linestrings(points[sides[count == 1]]))
    distance = open_sides.query_nearest(shapely.points(outline), return_distance=True)[1].max()
    if not distance < 1.0:  # less is normal at the tip of a needle
        return f"{distance:.3g} um of the outline are missing in the mesh"
    return ""


# ---------------------------------------------------------------- pairing
def pair_triangles(points, triangles, lines=(), films=(), limit=78.0):
    """Cell number of every triangle; the two triangles of a quadrilateral get the same number.

    lines: planned segments (k, 2). They are meant as borders of cells, so pairs across them count less
        than half and only appear where triangles would stay single otherwise.
    films: shapes of metals beyond a thin film. No pair at all across their outlines: half of its charge would
        have no opposite.
    limit: largest deviation of an angle of a quadrilateral from 90 degrees.
    """
    n = len(triangles)
    first, second, sides, deviation = _possible_pairs(points, triangles)
    keep = deviation < limit
    for film in films:
        outline = shapely.boundary(film)
        ends = [shapely.distance(shapely.points(place), outline) < 0.05
                for place in (points[sides[:, 0]], points[sides[:, 1]], points[sides].mean(1))]
        keep &= ~np.all(ends, 0)
    first, second, sides, deviation = first[keep], second[keep], sides[keep], deviation[keep]
    number = np.arange(n)
    if len(first):
        # one per pair, so that many pairs win, and up to a half for right angles
        weight = 1 + 0.5 * (1 - deviation / 90)
        if len(lines):
            borders = np.sort(np.asarray(lines), 1)
            on_line = np.isin(_side_keys(sides, len(points)), _side_keys(borders, len(points)))
            weight = np.where(on_line, 0.45 * weight, weight)
        chosen = _heaviest_matching(first, second, weight, n)
        one, other = first[chosen], second[chosen]
        number[np.maximum(one, other)] = np.minimum(one, other)
    return np.unique(number, return_inverse=True)[1].ravel()


def _side_keys(sides, n_points):
    """One integer per side, equal for equal sides."""
    return sides[:, 0] * n_points + sides[:, 1]


def _neighbours(triangles, n_points):
    """All pairs of triangles with a common side: first and second triangle, side, node opposite in each."""
    sides = triangle_sides(triangles)
    owner = np.tile(np.arange(len(triangles)), 3)
    opposite = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])
    key = _side_keys(sides, n_points)
    order = np.argsort(key, kind="stable")
    shared = np.nonzero(key[order][1:] == key[order][:-1])[0]
    i, j = order[shared], order[shared + 1]
    return owner[i], owner[j], sides[i], opposite[i], opposite[j]


def _possible_pairs(points, triangles):
    """All pairs of triangles with a common side: first and second triangle, side, deviation in degrees.

    The deviation is the largest difference of an angle of the quadrilateral from 90 degrees.
    """
    first, second, sides, p, q = _neighbours(triangles, len(points))
    a, b = points[sides[:, 0]], points[sides[:, 1]]
    p, q = points[p], points[q]
    angles = np.c_[_angle(p, a, b), _angle(q, a, b),
                   _angle(a, p, b) + _angle(a, q, b), _angle(b, p, a) + _angle(b, q, a)]
    return first, second, sides, abs(angles - 90).max(1)


def _angle(corner, to1, to2):
    """Angles in degrees at `corner` between the directions to two other points, for arrays of points."""
    u, v = to1 - corner, to2 - corner
    lengths = np.maximum(np.hypot(*u.T) * np.hypot(*v.T), 1e-30)
    return np.degrees(np.arccos(np.clip((u * v).sum(1) / lengths, -1, 1)))


def _heaviest_matching(first, second, weight, n):
    """Numbers of the pairs with the largest total weight in which every triangle occurs at most once.

    The search stops after 3 s with the best matching found so far. Only meshes of several thousand
    triangles need that long; their pairing can then differ from one run to the next. Above `MANY_PAIRS`
    possible pairs linear programming takes its place, with nearly the same result.
    """
    m = len(weight)
    pair = np.tile(np.arange(m), 2)
    uses = csr_matrix((np.ones(2 * m), (np.r_[first, second], pair)), (n, m))
    if m > MANY_PAIRS:
        # The integer search overruns its time limit here and can take minutes. Without the condition of
        # whole numbers the solution is whole as well, except on rings of an odd number of triangles.
        share = linprog(-weight, A_ub=uses, b_ub=np.ones(n), bounds=(0, 1), method="highs-ds").x
        return _best_first(first, second, weight if share is None else weight + 10 * np.round(share), n)
    result = milp(-weight, constraints=LinearConstraint(uses, -np.inf, 1), integrality=np.ones(m),
                  bounds=Bounds(0, 1), options=dict(mip_rel_gap=2e-3, time_limit=3.0))
    if result.x is not None:
        return np.nonzero(result.x > 0.5)[0]
    return _best_first(first, second, weight, n)  # no solution within the time limit


def _best_first(first, second, weight, n):
    """Matching that takes the heaviest pairs one after the other."""
    chosen = []
    free = np.ones(n, bool)
    for k in np.argsort(-weight):
        if free[first[k]] and free[second[k]]:
            free[first[k]] = free[second[k]] = False
            chosen.append(k)
    return np.array(sorted(chosen))
