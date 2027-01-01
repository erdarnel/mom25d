"""Ground planes: a ladder below the signals, lines beside them, large cells elsewhere.

The current in a ground plane follows the conductors above it. The mesh
therefore takes its guide lines from the outline of the signals as seen from
above, with narrow gaps between them closed, and not from the shape of the
plane:

- *Below the signals* the plane is divided like a conductor (see `ladders`):
  rungs run from one side of the outline to the other. One cell across is
  enough here.
- *Beside the signals* the rungs go on outwards. They carry points at the
  distances t, 3t and 7t from the outline, with t half a cell, because the
  current density falls with the distance from the conductor. Between two
  conductors a rung reaches from one outline to the next.
- *The border of the plane* gets a narrow cell only where a signal passes
  close by.
- *Far away* a few points of a coarse grid make large cells.

`ground_plan` makes the plan of one ground plane and the region beside the
signals, `cut_long_lines` completes it, `far_points` makes the points of the
coarse grid, and `divide_lines` puts those that nearly lie on a planned line
onto it. All lengths are in micrometres.
"""

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon

from .ladders import (
    BORDER, INNER, OUTER, TOLERANCES, LadderPlan, build_ladders, largest_offset, parts, rings, same_shape,
    set_depths)

SHORT = 0.01  # edges below this length only make slivers
MITRE = dict(join_style="mitre", mitre_limit=2.0)  # keep corners sharp when shapes grow or shrink


def ground_plan(polygon, vias, options):
    """Plan of one ground plane.

    polygon: a single polygon; vias: (x, y, diameter) of the vias that end on it; options: see
    `quadmesh.mesh_options`, with the union of the signal metals in `options.signal`.
    Returns the plan and the region beside the signals (None if the signals cover the whole plane).
    """
    return _plan(polygon, vias, options, options.signal, options.ground_line, _split_plane(polygon, options))


def film_plan(polygon, vias, options):
    """Plan of a conductor that faces other metal, `options.film`, across a thin film.

    The charge of the film ends within a film thickness of the outline of the other metal. A cell that lies
    only partly below it would carry the same charge everywhere, and the capacitance would come out far too
    small. So that outline divides the conductor, as that of the signals divides a ground plane, but exactly,
    and all edges of the conductor keep their narrow cells. Returns the same as `ground_plan`.
    """
    return _plan(polygon, vias, options, options.film, options.edge, _split_at_film(polygon, options.film, options.films), True)


def _plan(polygon, vias, options, signal, first_line, pieces, film=False):
    """Plan of a plane divided into the `pieces` (below, beside) the metal `signal`."""
    below, beside = pieces
    plan = LadderPlan(options.growth)
    plan.longest_outside = 5.0 * options.cell
    plan.merge_distance = 0.3 * first_line
    for k, piece_rings in enumerate(shared_rings([*below, *beside])):
        for ring in piece_rings:
            plan.add_ring(ring, INNER if k < len(below) else BORDER)
    plan.finish_edges()
    _join_twins(plan)

    def signal_distance(places):
        """Distance from places in the plane to the signals as seen from above, 0 below them."""
        return shapely.distance(shapely.points(places), signal)

    plan.edge_cell = np.full(len(plan.length), first_line)
    plan.size_field = lambda places: np.maximum(2 * first_line, 3 * signal_distance(places))
    build_ladders(plan, vias, options, end_length=2 * first_line)
    _divide_border(plan, signal_distance, options, film)
    region = shapely.union_all(beside) if beside else None
    law = _depth_law(plan, signal_distance, first_line)
    set_depths(plan, _film_law(plan, law, options.edge) if film else law, options.core,
               options.core if film else options.largest, _free_places(region))
    return plan, region


# ---------------------------------------------------------------- pieces of the plane
def _split_plane(polygon, options):
    """Divide a plane into the pieces below and the pieces beside the signals.

    Slivers narrower than 0.6 um (below) or 0.8 um (beside) go to the neighbouring piece. With a signal beyond a thin
    film its outline has to be exact, see `film_plan`.
    """
    if options.film is not None:
        return _split_at_film(polygon, options.signal)
    reach = 0.3 * options.cell
    outline = options.signal.buffer(reach, **MITRE).buffer(-reach, **MITRE).simplify(0.05)
    # where the outline almost follows the border of the plane, use the border itself
    outline = shapely.snap(outline, polygon, 0.15 * options.ground_line).buffer(0)
    below = _without_slivers(polygon.intersection(outline), 0.3, polygon)
    beside = _without_slivers(polygon.difference(below), 0.4, polygon)
    below = _large_parts(shapely.difference(polygon, beside, grid_size=1e-3), 0.5)
    if below.is_empty:
        beside = polygon
    else:
        beside = shapely.difference(polygon, below, grid_size=1e-3)
    below = parts(below)
    beside = [part for part in parts(beside) if part.area > 0.02]
    return below, beside if below or beside else [polygon]


def _split_at_film(polygon, film, metals=()):
    """Divide a conductor at the outline of the metal that faces it. An outline that runs closer than 0.1 um to an
    edge of the conductor is taken as that edge.

    metals: if several metals face it, `film` is their union; the part below is divided at the outline of each."""
    film = shapely.snap(film, polygon, 0.05).buffer(0)
    beside = _without_slivers(polygon.difference(film), 0.05, polygon)
    below = _large_parts(shapely.difference(polygon, beside, grid_size=1e-3), 0.02)
    beside = shapely.difference(polygon, below, grid_size=1e-3) if not below.is_empty else polygon
    below = parts(below)
    for metal in metals if len(metals) > 1 else ():
        metal = shapely.snap(metal, polygon, 0.05).buffer(0)
        divided = []
        for piece in below:
            rest = _without_slivers(piece.difference(metal), 0.05, piece)
            inside = _large_parts(shapely.difference(piece, rest, grid_size=1e-3), 0.02)
            rest = shapely.difference(piece, inside, grid_size=1e-3) if not inside.is_empty else piece
            divided += parts(inside) + [part for part in parts(rest) if part.area > 1e-3]
        below = divided
    return below, [part for part in parts(beside) if part.area > 1e-3]


def _large_parts(geometry, area=1e-6):
    """The polygons of a geometry that are larger than `area`."""
    return MultiPolygon([part for part in parts(geometry) if part.area > area])


def _without_slivers(geometry, half_width, polygon):
    """Geometry without the places narrower than 2 half_width, inside `polygon`."""
    opened = _large_parts(geometry).buffer(-half_width, **MITRE).buffer(half_width, **MITRE)
    return _large_parts(opened.intersection(polygon))


def shared_rings(polygons):
    """Rings of neighbouring polygons with common corners, as one list of rings per polygon.

    Edges are divided at the corners of other polygons that lie on them, and corners on straight lines
    are removed from all polygons at once. A border between two polygons then consists of the same edges
    on both sides.
    """
    points, numbered_rings = _number_corners(polygons)
    neighbours = {}
    divided = []
    for owner, ring in numbered_rings:
        chain = []
        for a, b in zip(ring, ring[1:] + ring[:1]):
            if a == b:
                continue
            direction = points[b] - points[a]
            length = np.hypot(*direction)
            direction = direction / length
            step = points - points[a]
            t = step @ direction
            off = abs(step[:, 0] * direction[1] - step[:, 1] * direction[0])
            on_edge = np.nonzero((off < 4e-3) & (t > 3e-3) & (t < length - 3e-3))[0]
            chain += [a, *on_edge[np.argsort(t[on_edge])]]
        divided.append((owner, chain))
        for a, b in zip(chain, chain[1:] + chain[:1]):
            neighbours.setdefault(a, set()).add(b)
            neighbours.setdefault(b, set()).add(a)
    first_result = None
    for tolerance in TOLERANCES:
        removed = _straight_corners(points, dict(neighbours), tolerance)
        result = [[] for _ in polygons]
        for owner, chain in divided:
            chain = [number for number in chain if number not in removed]
            if len(chain) > 2:
                result[owner].append(points[chain])
        if same_shape(result, polygons):
            return result
        first_result = first_result or result
    return first_result


def _number_corners(polygons):
    """Points and rings as (number of the polygon, point numbers); corners within about 2 nm are one."""
    points, numbers = [], {}

    def number_of(corner):
        """Number of the point at a corner, a new one if there is none yet."""
        x, y = round(float(corner[0]) * 500), round(float(corner[1]) * 500)
        for i in (0, 1, -1):
            for j in (0, 1, -1):
                if (x + i, y + j) in numbers:
                    return numbers[(x + i, y + j)]
        numbers[(x, y)] = len(points)
        points.append((float(corner[0]), float(corner[1])))
        return len(points) - 1

    numbered_rings = [(owner, [number_of(corner) for corner in ring])
                      for owner, polygon in enumerate(polygons) for ring in rings(polygon)]
    return np.array(points), numbered_rings


def _straight_corners(points, neighbours, tolerance):
    """Points that can go because their two edges form a straight line; `neighbours` is updated.

    So can one end of an edge shorter than `SHORT`. As in `ladders.clean_ring` no point is further
    than `tolerance` from the edge left in the end.
    """
    removed = set()
    passed = {}  # edge -> points removed from it
    changed = True
    while changed:
        changed = False
        for corner, linked in neighbours.items():
            if corner in removed or len(linked) != 2:
                continue
            a, b = linked
            chord = points[b] - points[a]
            length = np.hypot(*chord)
            if length < 1e-6 or b in neighbours[a]:
                continue
            step = points[corner] - points[a]
            forward = step @ (points[b] - points[corner]) > 0
            if not forward:
                short = min(np.hypot(*step), np.hypot(*(points[b] - points[corner]))) < min(tolerance, SHORT)
                if not short or _turns_back(points, neighbours, corner, a, b):
                    continue
            if abs(step[0] * chord[1] - step[1] * chord[0]) / length > tolerance:
                continue
            gone = [*passed.get(frozenset((a, corner)), ()), corner, *passed.get(frozenset((corner, b)), ())]
            if len(gone) > 1 and largest_offset(points[gone], points[a], points[b]) > tolerance:
                continue
            passed[frozenset((a, b))] = gone
            removed.add(corner)
            neighbours[a] = (neighbours[a] - {corner}) | {b}
            neighbours[b] = (neighbours[b] - {corner}) | {a}
            changed = True
    return removed


def _turns_back(points, neighbours, corner, a, b):
    """True if an edge from a to b in place of `corner` would run back along an edge next to it."""
    for near, far in ((a, b), (b, a)):
        chord = points[near] - points[far]
        for other in neighbours[near] - {corner}:
            step = points[other] - points[near]
            if chord @ step < -0.98 * np.hypot(*chord) * np.hypot(*step):
                return True
    return False


def _join_twins(plan):
    """Link the two sides of every edge of the signal outline that has the plane on both sides."""
    number = {ends: i for i, ends in enumerate(zip(plan.first, plan.last))}
    for i, (a, b) in enumerate(zip(plan.first, plan.last)):
        if plan.has_ladder[i] and (b, a) in number:
            other = number[(b, a)]
            plan.twin[i], plan.twin[other] = other, i
            plan.kind[other] = OUTER


# ---------------------------------------------------------------- nodes beside the signals
def _divide_border(plan, signal_distance, options, everywhere=False):
    """Nodes on the border of the plane; near a signal, or everywhere, they send a rung into the plane."""
    for i in np.argsort(plan.length, kind="stable"):
        if plan.kind[i] != BORDER:
            continue
        nodes = plan.nodes[i]
        places = [place for node1, node2 in zip(nodes, nodes[1:])
                  for place in plan.divisions(node1, node2, options.largest)]
        for place in places:
            if abs(plan.nearest_node(i, place).place - place) < 0.5:
                continue
            node = plan.add_node(i, place)
            if everywhere or signal_distance(plan.position(node.point)) < 2 * plan.longest_outside:
                plan.cast(node, False, options.largest)
                plan.cast_waiting(options.length)


def _depth_law(plan, signal_distance, first_line):
    """The function that gives `set_depths` the distances of the points on a rung."""
    lines = [first_line, 3 * first_line, 7 * first_line]

    def lines_towards_border(width):
        """Lines between a signal and the border of the plane, the last one not too close to the border."""
        return [line for line, before in zip(lines, [0, *lines]) if line < width - 0.6 * (line - before)]

    def border_depths(node, width, opposite):
        """Narrow cells at the border of the plane, only where a signal passes close by."""
        distance = float(signal_distance(plan.position(node.point)))
        if distance > 15.0 or distance < 1.0:
            return []
        narrow = min(max(2.0, distance / 4), 4.0)
        if opposite is not None and opposite.edge >= 0 and plan.kind[opposite.edge] == OUTER:
            rest = width - max([0, *lines_towards_border(width)])
            return [narrow] if rest > 2.2 * narrow else []
        return [depth for depth in (narrow, 3 * narrow) if depth < 0.4 * width]

    def law(node, width, opposite):
        """No points below the signals; beside them the lines, at the border of the plane narrow cells."""
        if plan.has_ladder[node.edge]:
            return []
        if plan.kind[node.edge] == BORDER:
            return border_depths(node, width, opposite)
        if opposite is not None and opposite.edge >= 0 and plan.kind[opposite.edge] == BORDER:
            return lines_towards_border(width)
        return [line for line in lines if line < 0.42 * width]

    return law


def _film_law(plan, law, edge):
    """`law` of a ground plane, but with a narrow cell along all edges of the metal itself."""
    def film_law(node, width, opposite):
        """Also below the other metal, where an edge of the conductor is an edge of that part."""
        if plan.kind[node.edge] == BORDER or plan.has_ladder[node.edge] and node.edge not in plan.twin:
            return [min(edge, width / 3)] if width > 2 * edge else []
        return law(node, width, opposite)

    return film_law


def _free_places(region):
    """Function that tells which points in front of an edge have no other edge closer than their own."""
    if region is None:
        return None
    border = shapely.boundary(region)

    def allowed(places, depths):
        """Which of the places lie in the region and at least about `depths` away from its border."""
        inside = shapely.contains_xy(region, places[:, 0], places[:, 1])
        return inside & (shapely.distance(shapely.points(places), border) > 0.9 * depths)

    return allowed


def cut_long_lines(points, segments, longest):
    """Divide the planned lines that are more than twice as long as the largest cell.

    The lines beside the signals have nodes only where a rung meets them, and none in front of the end of
    a narrow conductor. Returns the points with the new ones at the end, and the segments.
    """
    chord = points[segments[:, 1]] - points[segments[:, 0]]
    length = np.hypot(*chord.T)
    new_points, pieces = [points], [segments[length <= 2 * longest]]
    n = len(points)
    for k in np.nonzero(length > 2 * longest)[0]:
        share = np.arange(1, round(length[k] / longest)) / round(length[k] / longest)
        new_points.append(points[segments[k, 0]] + share[:, None] * chord[k])
        chain = np.r_[segments[k, 0], n + np.arange(len(share)), segments[k, 1]]
        pieces.append(np.c_[chain[:-1], chain[1:]])
        n += len(share)
    return np.concatenate(new_points), np.concatenate(pieces)


def far_points(region, points, spacing):
    """Points (n, 2) of a coarse grid in the region beside the signals, away from all other points."""
    if region is None:
        return np.zeros((0, 2))
    x0, y0, x1, y1 = region.bounds
    nx = max(1, round((x1 - x0) / spacing))
    ny = max(1, round((y1 - y0) / spacing))
    x, y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx,
                       y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)
    grid = np.c_[x.ravel(), y.ravel()]
    grid = grid[shapely.contains_xy(region, grid[:, 0], grid[:, 1])]
    if len(grid):
        grid = grid[shapely.distance(shapely.points(grid), shapely.boundary(region)) > 0.5 * spacing]
    if len(grid):
        grid = grid[cKDTree(points).query(grid)[0] > 0.6 * spacing]
    return grid


def divide_lines(points, segments, extra, tolerance):
    """Move extra points closer than `tolerance` to a planned line onto it, and divide the line there.

    Between the line and the point a triangle almost without height would remain. points (n, 2) and
    segments (m, 2): the plan, extra (k, 2): points of the coarse grid. Returns the segments, in which
    extra point i has the number n + i, and the extra points.
    """
    if not len(extra):
        return segments, extra
    lines = shapely.STRtree(shapely.linestrings(points[segments]))
    (close, line), distance = lines.query_nearest(shapely.points(extra), return_distance=True, all_matches=False)
    close, line = close[distance < tolerance], line[distance < tolerance]
    start = points[segments[line, 0]]
    chord = points[segments[line, 1]] - start
    place = ((extra[close] - start) * chord).sum(1) / (chord ** 2).sum(1)
    extra = extra.copy()
    extra[close] = start + place[:, None] * chord
    pieces = [np.delete(segments, line, axis=0)]
    for k in np.unique(line):
        on_line = np.nonzero(line == k)[0]
        chain = [segments[k, 0], *(len(points) + close[on_line[np.argsort(place[on_line])]]), segments[k, 1]]
        pieces.append(np.c_[chain[:-1], chain[1:]])
    return np.concatenate(pieces), extra
