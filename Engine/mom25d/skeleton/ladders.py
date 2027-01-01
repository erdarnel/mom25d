"""Ladders: where the nodes of a conductor go, before it is triangulated.

A conductor is meshed like a ladder. Its two edges are the rails, and rungs
run across the metal from one rail to the other.

Nodes and rungs
    Nodes are set along every edge of the outline, close together at ends,
    branches and vias and far apart elsewhere. From every node a rung goes
    straight across the metal to the opposite edge and sets the matching node
    there. Both sides therefore have the same division by construction, and
    no cell has to make up for a different number of nodes on its two sides.
    At a bend the rung is a mitre from the inner to the outer corner.
Points on the rungs
    Every rung carries a point at the distance of the edge cell from either
    end. Corresponding points of neighbouring rungs are joined lengthwise.
    This gives rectangles, or trapezoids at bends, and the triangulation only
    adds their diagonals. What remains at branches is filled from the points
    that exist, without extra ones.
Why three cells across
    The current crowds at the edges of the metal. The error of the
    characteristic impedance comes almost only from the width of the edge
    cell (2.7 % with 2 um, 0.7 % with 0.6 um) and hardly from the number of
    cells across. So there is one narrow cell at each edge and normally one
    wide cell between them. The cells may be long: along the conductor the
    current changes slowly, so their length is not tied to the width of the
    edge cell, and a narrower edge cell hardly costs additional unknowns. Only
    a conductor narrower than two edge cells has a single cell across.

`conductor_plan` makes the plan of one signal conductor, `plan_segments`
turns a plan into points and segments for a constrained triangulation. A
`LadderPlan` is also the basis of the ground planes in `groundmesh`, where
the outline of the signals above takes the place of the metal edges.

All lengths are in micrometres. Every edge has the metal on its left.
"""

from typing import NamedTuple

import numba as nb
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

DEGREES = 180 / np.pi

# Kinds of edges
CONDUCTOR = "conductor"  # edge of a signal conductor
INNER = "inner"          # ground plane: outline of the signals, seen from below them
OUTER = "outer"          # ground plane: the same outline, seen from beside them
BORDER = "border"        # ground plane: edge of the plane itself

# What a ray meets first
NOTHING, EDGE, RUNG, CORNER = range(4)

LONGEST_RUNG = 400.0  # a rung across a conductor is never longer than this
SNAP = 0.45           # a rung ends at an existing node that is closer than this share of the cell length

# Corners closer than this to the line past them are left out. The smaller values are for metal so small or
# narrow that the area would otherwise change by more than `area_error` or that outlines would cross.
TOLERANCES = (0.02, 0.01, 0.005, 0.002, 0.001, 0.0)


# ---------------------------------------------------------------- small geometry
def parts(geometry):
    """The polygons of a geometry; lines, points and polygons without area are left out."""
    if hasattr(geometry, "geoms"):
        return [piece for member in geometry.geoms for piece in parts(member)]
    return [geometry] if geometry.geom_type == "Polygon" and geometry.area > 1e-6 else []


def rings(polygon):
    """Corners (n, 2) of the outline and of every hole of a polygon, with the metal on the left."""
    polygon = orient(polygon, 1.0)
    return [np.array(ring.coords)[:-1, :2] for ring in [polygon.exterior, *polygon.interiors]]


def clean_rings(polygon):
    """Rings of a polygon without needless corners, see `clean_ring`."""
    original = rings(polygon)
    for tolerance in TOLERANCES:
        cleaned = [clean_ring(list(ring), tolerance) for ring in original]
        if same_shape([cleaned], [polygon]):
            return cleaned
    return [clean_ring(list(ring), TOLERANCES[0]) for ring in original]


def area_error(polygons):
    """Largest permitted change of the area: a thousandth, or as much as a shift of the outline by 5 nm."""
    return max(1e-3 * sum(polygon.area for polygon in polygons),
               5e-3 * sum(polygon.length for polygon in polygons))


def same_shape(outlines, polygons):
    """True if the rings, one list per polygon, do not cross and enclose the same area as the polygons."""
    if any(len(ring) < 3 for piece_rings in outlines for ring in piece_rings):
        return False
    shapes = [Polygon(piece_rings[0], piece_rings[1:]) for piece_rings in outlines if piece_rings]
    change = sum(shape.area for shape in shapes) - sum(polygon.area for polygon in polygons)
    return abs(change) < area_error(polygons) and all(shape.is_valid for shape in shapes)


def clean_ring(ring, tolerance):
    """Ring without repeated corners, corners on an edge that simply goes on and tiny steps.

    No corner that is left out is further than `tolerance` from the edge that takes its place, however
    many there are: a finely divided curve stays a curve.
    """
    ring = [corner for i, corner in enumerate(ring) if np.hypot(*(corner - ring[i - 1])) > 1e-3]
    passed = [[] for _ in ring]  # corners left out on the edge that ends at each corner
    i = 0
    while i < len(ring) and len(ring) > 3:
        n = len(ring)
        k = (i + 1) % n
        if _is_needless(ring[i - 2], ring[i - 1], ring[i], ring[k], ring[(i + 2) % n], tolerance):
            left_out = [*passed[i], ring[i], *passed[k]]
            if len(left_out) == 1 or largest_offset(left_out, ring[i - 1], ring[k]) < tolerance:
                passed[k] = left_out
                ring.pop(i)
                passed.pop(i)
                i = 0 if i == n - 1 else max(i - 2, 0)  # nothing has changed for the corners before
                continue
        i += 1
    return np.array(ring)


def _is_needless(earlier, before, corner, after, following, tolerance):
    """True if the outline can go straight from `before` to `after` and leave out the corner between them.

    earlier, following: the corners next to these two.
    """
    t, u, v, w = before - earlier, corner - before, after - corner, following - after
    chord = after - before
    length = np.hypot(*chord)
    if length < 1e-9:
        return True
    turn = u[0] * v[1] - u[1] * v[0]
    if abs(turn) / length >= tolerance:
        return False
    if chord @ w < -0.98 * length * np.hypot(*w) or chord @ t < -0.98 * length * np.hypot(*t):
        return False  # the end of a narrow slot or finger would become a point
    is_step = np.hypot(*v) < tolerance and turn * (v[0] * w[1] - v[1] * w[0]) < 0
    return u @ v > 0 or is_step


def largest_offset(corners, a, b):
    """Largest distance of corners from the straight line through a and b."""
    chord = b - a
    step = np.array(corners) - a
    return abs(step[:, 0] * chord[1] - step[:, 1] * chord[0]).max() / max(np.hypot(*chord), 1e-9)


# The kernels below keep the error model of Python: a segment without length raises ZeroDivisionError,
# and quad_mesh then takes its fallback mesh instead of going on with invalid numbers.
@nb.njit(cache=True)
def _segments_meet(ax, ay, bx, by, cx, cy, dx, dy, margin):
    """True if the segments a-b and c-d cross or touch within `margin`."""
    if (max(cx, dx) < min(ax, bx) - margin or min(cx, dx) > max(ax, bx) + margin
            or max(cy, dy) < min(ay, by) - margin or min(cy, dy) > max(ay, by) + margin):
        return False
    length1 = np.hypot(bx - ax, by - ay)
    length2 = np.hypot(dx - cx, dy - cy)
    # signed distances of the end points of each segment from the line of the other one
    c_off = ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / length1
    d_off = ((bx - ax) * (dy - ay) - (by - ay) * (dx - ax)) / length1
    a_off = ((dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)) / length2
    b_off = ((dx - cx) * (by - cy) - (dy - cy) * (bx - cx)) / length2
    return not (min(c_off, d_off) > margin or max(c_off, d_off) < -margin
                or min(a_off, b_off) > margin or max(a_off, b_off) < -margin)


@nb.njit(cache=True)
def _is_free(points, v, w, accepted, count, eps):
    """True if the segment v-w neither crosses nor covers one of the first `count` accepted segments."""
    for k in range(count):
        c, d = accepted[k, 0], accepted[k, 1]
        if (c == v and d == w) or (c == w and d == v):
            return False
        if c == v or c == w or d == v or d == w:
            # a common end is allowed unless the two segments lie on top of each other
            common = c if (c == v or c == w) else d
            old = d if common == c else c
            new = w if common == v else v
            x1, y1 = points[old, 0] - points[common, 0], points[old, 1] - points[common, 1]
            x2, y2 = points[new, 0] - points[common, 0], points[new, 1] - points[common, 1]
            shorter = min(np.hypot(x1, y1), np.hypot(x2, y2))
            if x1 * x2 + y1 * y2 > 0 and abs(x1 * y2 - y1 * x2) < eps * shorter:
                return False
            continue
        if _segments_meet(points[v, 0], points[v, 1], points[w, 0], points[w, 1],
                          points[c, 0], points[c, 1], points[d, 0], points[d, 1], 0.5 * eps):
            return False
    return True


@nb.njit(cache=True)
def accept_segments(points, start, end, reach, eps):
    """Accept segments one after the other, so that earlier ones take precedence.

    A segment is first divided at all points closer to it than its `reach`. A piece that crosses an
    accepted segment is dropped. Returns the accepted pieces (k, 2).
    """
    n = len(points)
    accepted = np.empty((8 * len(start) + 16, 2), np.int64)
    count = 0
    on_segment = np.empty(n, np.int64)
    place = np.empty(n)
    for s in range(len(start)):
        a, b = start[s], end[s]
        if a == b:
            continue
        ax, ay = points[a, 0], points[a, 1]
        ux, uy = points[b, 0] - ax, points[b, 1] - ay
        length = np.hypot(ux, uy)
        ux /= length
        uy /= length
        found = 0
        for c in range(n):
            if c == a or c == b:
                continue
            qx, qy = points[c, 0] - ax, points[c, 1] - ay
            if abs(qx * uy - qy * ux) < reach[s]:
                t = qx * ux + qy * uy
                if eps < t < length - eps:
                    on_segment[found] = c
                    place[found] = t
                    found += 1
        order = np.argsort(place[:found])
        v = a
        for q in range(found + 1):
            w = on_segment[order[q]] if q < found else b
            if _is_free(points, v, w, accepted, count, eps):
                if count == len(accepted):  # few segments with very many points on them
                    larger = np.empty((2 * count, 2), np.int64)
                    larger[:count] = accepted
                    accepted = larger
                accepted[count, 0] = v
                accepted[count, 1] = w
                count += 1
            v = w
    return accepted[:count]


@nb.njit(cache=True)
def _first_hit(px, py, dx, dy, start, along, length, inward, corner, skip, rung_start, rung_end, n_rungs,
               tolerance):
    """What the ray p + t d meets first: (t, kind, number, place along the edge or rung).

    Only edges that the ray leaves the metal through count; edge `skip` is ignored. Edges with
    `corner` = True begin at a corner that catches rays passing close by; the number of such a hit is
    the number of this edge.
    """
    best_t, kind, number, place, best_facing = 1e30, NOTHING, -1, 0.0, 2.0
    for i in range(len(start)):
        facing = inward[i, 0] * dx + inward[i, 1] * dy
        det = dx * along[i, 1] - dy * along[i, 0]
        if i == skip or facing > -1e-9 or abs(det) < 1e-9:
            continue
        qx = start[i, 0] - px
        qy = start[i, 1] - py
        t = (qx * along[i, 1] - qy * along[i, 0]) / det
        r = (qx * dy - qy * dx) / det
        if t < 1e-4 or r < -1e-4 or r > length[i] + 1e-4:
            continue
        # at a corner two edges are hit at once: take the one that faces the ray
        if t < best_t - 1e-4 or (t < best_t + 1e-4 and facing < best_facing):
            best_t, kind, number, best_facing = t, EDGE, i, facing
            place = min(max(r, 0.0), length[i])
    for j in range(n_rungs):
        wx = rung_end[j, 0] - rung_start[j, 0]
        wy = rung_end[j, 1] - rung_start[j, 1]
        rung_length = np.hypot(wx, wy)
        wx /= rung_length
        wy /= rung_length
        det = dx * wy - dy * wx
        if abs(det) < 1e-6:
            continue
        qx = rung_start[j, 0] - px
        qy = rung_start[j, 1] - py
        t = (qx * wy - qy * wx) / det
        r = (qx * dy - qy * dx) / det
        if t > 1e-3 and -1e-3 < r < rung_length + 1e-3 and t < best_t - 1e-3:
            best_t, kind, number, place = t, RUNG, j, r
    for i in range(len(start)):
        if not corner[i]:
            continue
        qx = start[i, 0] - px
        qy = start[i, 1] - py
        t = qx * dx + qy * dy
        off = abs(qx * dy - qy * dx)
        if t > 1e-3 and off < max(0.02, min(tolerance, 0.12 * t)) and t < best_t + 0.5 * tolerance + 1e-3:
            best_t, kind, number, place = t, CORNER, i, 0.0
    return best_t, kind, number, place


# ---------------------------------------------------------------- nodes and rungs
class Hit(NamedTuple):
    """Result of `LadderPlan.ray`, see `_first_hit`."""
    distance: float
    kind: int
    number: int
    place: float


class EdgeNode:
    """A node on an edge of the outline, or the end of a rung on another rung or on the end of a conductor."""
    __slots__ = ("point", "edge", "place", "inward", "cell_length", "depths", "depth_points", "n_rungs",
                 "on_rung", "shadow")

    def __init__(self, point, edge, place, inward):
        self.point = point          # number of the point
        self.edge = edge            # number of the edge, -1 if the node belongs to no edge
        self.place = place          # distance from the start of the edge
        self.inward = np.asarray(inward, float)  # step into the metal per unit of perpendicular distance
        self.cell_length = np.inf   # wanted length of the cells here (inf: no wish)
        self.depths = None          # perpendicular distances of the points on the rung of this node
        self.depth_points = []      # and the numbers of these points
        self.n_rungs = 0            # number of rungs that begin or end here
        self.on_rung = -1           # number of the rung on which the node lies
        self.shadow = 0.0           # length beside an outer corner that has no metal straight across


class LadderPlan:
    """Edges with the metal on their left, the nodes on them and the rungs between the nodes.

    Fill it with `add_ring`, then call `finish_edges`; nodes and rungs follow.
    """

    def __init__(self, growth):
        self.growth = growth                  # increase of the cell length per unit of distance
        self.longest_outside = LONGEST_RUNG   # longest rung from an edge that carries no ladder
        self.merge_distance = 0.1             # points on rungs closer to another point than this move onto it
        self.size_field = None                # function of the place: largest cell length on BORDER edges
        # points and edges; an edge runs from point first[i] to point last[i]
        self.points = []
        self._point_numbers = {}
        self.first, self.last = [], []
        self.previous, self.following = [], []   # neighbouring edges along the ring
        self.kind = []
        self.nodes = []                       # per edge its nodes, sorted by place
        self.twin = {}                        # edge -> the same edge seen from the metal on its other side
        self.windows = {}                     # edge -> [(from, to)]: stretches that hold one cell for a via
        # rungs as pairs of nodes and, for the search, the places of their two ends
        self.rungs = []
        self.middle_points = []               # per rung the points between the depths of its two nodes
        self._rung_start, self._rung_end = np.zeros((4096, 2)), np.zeros((4096, 2))
        self._known_rungs = set()
        self._waiting = []                    # nodes made by their twin that have not sent out a rung yet

    # ---- points and edges
    def point(self, place):
        """Number of the point at `place`; places that agree within about 1 nm are the same point."""
        x, y = round(float(place[0]) * 1000), round(float(place[1]) * 1000)
        for i in (0, 1, -1):
            for j in (0, 1, -1):
                if (x + i, y + j) in self._point_numbers:
                    return self._point_numbers[(x + i, y + j)]
        self._point_numbers[(x, y)] = len(self.points)
        self.points.append((float(place[0]), float(place[1])))
        return len(self.points) - 1

    def position(self, number):
        """Coordinates of a point as an array."""
        return np.array(self.points[number])

    def add_ring(self, ring, kind):
        """Add the edges of a closed ring of corners."""
        numbers = [self.point(corner) for corner in ring]
        numbers = [number for k, number in enumerate(numbers) if number != numbers[k - 1]]
        offset, n = len(self.first), len(numbers)
        if n < 3:
            return
        for k in range(n):
            self.first.append(numbers[k])
            self.last.append(numbers[(k + 1) % n])
            self.previous.append(offset + (k - 1) % n)
            self.following.append(offset + (k + 1) % n)
            self.nodes.append([])
            self.kind.append(kind)

    def finish_edges(self):
        """Derive the geometry of all edges once they are complete."""
        points = np.array(self.points)
        self.start, self.end = points[self.first], points[self.last]
        edge = self.end - self.start
        self.length = np.hypot(*edge.T)
        self.along = edge / self.length[:, None]
        self.inward = np.c_[-self.along[:, 1], self.along[:, 0]]
        before = self.along[self.previous]
        sine = before[:, 0] * self.along[:, 1] - before[:, 1] * self.along[:, 0]
        # turn at the start of the edge in degrees: positive at outer, negative at re-entrant corners
        self.turn = DEGREES * np.arctan2(sine, (before * self.along).sum(1))
        self.reentrant = self.turn < -8.0
        self.has_ladder = np.array([kind in (CONDUCTOR, INNER) for kind in self.kind])
        n = len(self.length)
        self.is_end = np.zeros(n, bool)       # short edge that closes a conductor, see find_ends
        self.edge_cell = np.zeros(n)          # width of the edge cell
        self.first_node, self.last_node = [None] * n, [None] * n   # nodes at the two corners of an edge

    # ---- nodes
    def add_node(self, edge, place, inward=None, point=None):
        """New node on an edge.

        inward: direction of its rung if it is not perpendicular to the edge; point: number of the point
        if it exists already, as at corners. On an edge with a twin the node appears on both sides; the
        one of the twin waits for `cast_waiting` to send out its rung.
        """
        known = point is not None
        if not known:
            point = self.point(self.start[edge] + self.along[edge] * place)
        node = EdgeNode(point, edge, place, self.inward[edge] if inward is None else inward)
        self._insert(node)
        if edge in self.twin and not known:
            other = self.twin[edge]
            mirror = EdgeNode(point, other, self.length[edge] - place, self.inward[other])
            self._insert(mirror)
            self._waiting.append(mirror)
        return node

    def _insert(self, node):
        """Put a node into the sorted list of its edge."""
        nodes = self.nodes[node.edge]
        k = 0
        while k < len(nodes) and nodes[k].place < node.place:
            k += 1
        nodes.insert(k, node)

    def nearest_node(self, edge, place):
        """The node of an edge that is closest to `place`."""
        return min(self.nodes[edge], key=lambda node: abs(node.place - place))

    def inner_side(self, edge, place):
        """The same place seen from below the signal, if the edge is the outer side of its outline."""
        if self.kind[edge] == OUTER:
            return self.twin[edge], self.length[edge] - place
        return edge, place

    def wanted_length(self, edge, place, longest):
        """Wanted cell length at a place: the wishes of all nodes of the edge, growing with the distance."""
        edge, place = self.inner_side(edge, place)
        wanted = longest
        if self.size_field is not None and self.kind[edge] == BORDER:
            wanted = min(longest, float(self.size_field(self.start[edge] + self.along[edge] * place)))
        for node in self.nodes[edge]:
            if node.cell_length < np.inf:
                wanted = min(wanted, node.cell_length + self.growth * abs(place - node.place))
        return wanted

    def divisions(self, node1, node2, longest):
        """Places of new nodes between two neighbouring nodes of an edge.

        The integral of 1 / (wanted cell length) counts the cells; equal steps of it give the places.
        """
        edge = node1.edge
        start, end = node1.place + node1.shadow, node2.place - node2.shadow
        if end - start <= 0.3:
            return []
        x = np.linspace(start, end, max(60, min(2000, int((end - start) * 3))))
        wanted = np.full(len(x), float(longest))
        if self.size_field is not None and self.kind[edge] == BORDER:
            places = self.start[edge] + np.outer(x, self.along[edge])
            wanted = np.minimum(wanted, self.size_field(places))
        for node in self.nodes[edge]:
            if node.cell_length < np.inf:
                wanted = np.minimum(wanted, node.cell_length + self.growth * abs(x - node.place))
        running = np.r_[0, np.cumsum((1 / wanted[1:] + 1 / wanted[:-1]) / 2 * np.diff(x))]
        n = max(1, int(np.ceil(running[-1] - 0.2)))
        return list(np.interp(np.arange(1, n) * running[-1] / n, running, x))

    # ---- rays and rungs
    def ray(self, place, direction, skip=-1, rungs=True, tolerance=0.0):
        """First thing that a ray through the metal meets, as a `Hit`.

        skip: number of an edge to ignore, usually the one where the ray starts; rungs: whether rungs
        stop the ray; tolerance: how far beside the ray a re-entrant corner may lie to catch it.
        """
        same_side = self.has_ladder if skip < 0 or self.has_ladder[skip] else ~self.has_ladder
        return Hit(*_first_hit(place[0], place[1], direction[0], direction[1], self.start, self.along,
                               self.length, self.inward, self.reentrant & same_side, skip,
                               self._rung_start, self._rung_end, len(self.rungs) if rungs else 0,
                               tolerance))

    def metal_across(self, edge, place):
        """Distance from a place on an edge straight across the metal to the opposite edge."""
        start = self.start[edge] + self.along[edge] * place
        return self.ray(start, self.inward[edge], edge, False).distance

    def is_served(self, edge, place, longest):
        """True if a node with a rung lies opposite so close that another rung would only be slanted."""
        hit = self.ray(self.start[edge] + self.along[edge] * place, self.inward[edge], edge, True, 0.6)
        if hit.kind != EDGE or self.is_end[hit.number] or not self.nodes[hit.number]:
            return False
        node = self.nearest_node(hit.number, hit.place)
        limit = SNAP * self.wanted_length(hit.number, hit.place, longest)
        return node.n_rungs > 0 and abs(node.place - hit.place) < limit

    def add_rung(self, node1, node2):
        """Rung between two nodes, unless their points coincide or are connected already."""
        ends = min(node1.point, node2.point), max(node1.point, node2.point)
        if node1.point == node2.point or ends in self._known_rungs:
            return
        n = len(self.rungs)
        if n >= len(self._rung_start):
            self._rung_start = np.r_[self._rung_start, 0 * self._rung_start]
            self._rung_end = np.r_[self._rung_end, 0 * self._rung_end]
        self._rung_start[n], self._rung_end[n] = self.position(node1.point), self.position(node2.point)
        self._known_rungs.add(ends)
        self.rungs.append((node1, node2))
        node1.n_rungs += 1
        node2.n_rungs += 1

    def window_at(self, edge, place):
        """The via window that holds a place of an edge, None if there is none."""
        edge, place = self.inner_side(edge, place)
        for start, end in self.windows.get(edge, ()):
            margin = 0.08 * (end - start)
            if start + margin < place < end - margin:
                return start, end
        return None

    def cast(self, node, firm, longest):
        """Send a rung from a node across the metal and set the node opposite.

        firm: the rung has to stay where it is, as at corners and vias; it accepts an existing node
        opposite only within a small distance and asks for cells of half its own length. Other rungs
        move to a node within `SNAP` cell lengths. longest: largest cell length on the opposite edge.
        Returns the length of the ray, None if no rung is possible.
        """
        direction = node.inward / np.hypot(*node.inward)
        hit = self.ray(self.position(node.point), direction, node.edge, True, 0.6 if firm else 1.0)
        limit = LONGEST_RUNG if self.has_ladder[node.edge] else self.longest_outside
        if hit.kind == NOTHING or hit.distance > limit:
            return None
        if hit.kind == CORNER:
            opposite = self._node_at_corner(hit, direction, firm)
        elif hit.kind == RUNG:
            opposite = self._node_on_rung(hit, direction)
        else:
            opposite = self._node_on_edge(hit, direction, firm, longest)
        if opposite is None:
            return None
        self.add_rung(node, opposite)
        return hit.distance

    def _node_at_corner(self, hit, direction, firm):
        """End of a ray at a re-entrant corner: that one of its two nodes that looks towards the ray."""
        candidates = self.last_node[self.previous[hit.number]], self.first_node[hit.number]
        node = min(candidates, key=lambda x: 1 if x is None else x.inward @ direction)
        if node is not None and firm:
            node.cell_length = min(node.cell_length, 0.5 * hit.distance)
        return node

    def _node_on_rung(self, hit, direction):
        """End of a ray on another rung, moved onto the line of its edge cell if that is close."""
        node1, node2 = self.rungs[hit.number]
        start = self._rung_start[hit.number]
        rung = self._rung_end[hit.number] - start
        length = np.hypot(*rung)
        rung = rung / length
        if abs(direction[0] * rung[1] - direction[1] * rung[0]) < 0.6:
            return None
        place = hit.place
        if node1.edge >= 0 and hit.place < 1.7 * self.edge_cell[node1.edge]:
            place = self.edge_cell[node1.edge]
        if node2.edge >= 0 and length - hit.place < 1.7 * self.edge_cell[node2.edge]:
            place = length - self.edge_cell[node2.edge]
        if place < 0.4 or place > length - 0.4:
            return None
        node = EdgeNode(self.point(start + rung * place), -1, place, (0, 0))
        node.on_rung = hit.number
        return node

    def _node_on_edge(self, hit, direction, firm, longest):
        """End of a ray on an edge: a node nearby, or a new one."""
        edge, place = hit.number, hit.place
        if self.inward[edge] @ direction > -0.6:
            return None  # the ray meets the edge at too small an angle
        window = self.window_at(edge, place)
        if window:  # no node inside the cell of a via: move to the nearer end of the window
            start, end = window
            if self.kind[edge] == OUTER:
                start, end = self.length[edge] - end, self.length[edge] - start
            nearer = start if place - start < end - place else end
            if firm and abs(nearer - place) > 0.35 * (end - start):
                return None
            place = min(max(nearer, 0.0), self.length[edge])
        if self.is_end[edge]:  # lengthwise onto the end of a conductor: a point there, but no edge node
            return EdgeNode(self.point(self.start[edge] + self.along[edge] * place), -1, place, (0, 0))
        node = self.nearest_node(edge, place)
        if firm:
            tolerance = max(0.3, min(1.5, 0.15 * hit.distance))
        else:
            tolerance = SNAP * self.wanted_length(edge, place, longest)
        if abs(node.place - place) > tolerance:
            node = self.add_node(edge, place)
        if firm:
            node.cell_length = min(node.cell_length, 0.5 * hit.distance)
        return node

    def cast_waiting(self, longest):
        """Send out the rungs of the nodes that were made on the other side of an edge."""
        while self._waiting:
            self.cast(self._waiting.pop(0), False, longest)

    # ---- ends and corners
    def find_ends(self):
        """Mark the ends of conductors: outer corners on both sides and enough metal behind the edge."""
        for i in np.argsort(self.length, kind="stable"):
            j = self.following[i]
            if (not self.has_ladder[i] or self.turn[i] < 60 or self.turn[j] < 60
                    or self.turn[i] + self.turn[j] > 240 or self.is_end[self.previous[i]] or self.is_end[j]):
                continue
            middle = (self.start[i] + self.end[i]) / 2
            if self.ray(middle, self.inward[i], i, False).distance >= 0.98 * self.length[i]:
                self.is_end[i] = True

    def set_corners(self, bend):
        """Nodes at all corners, rungs at the ends of conductors and mitres at bends.

        bend: wanted cell length at 45-degree bends in widths of the conductor, 0 for no refinement.
        Re-entrant corners without a mitre stay in `open_corners` for `cast_from_corners`.
        """
        bisector = self.inward[self.previous] + self.inward
        size = np.hypot(*bisector.T)
        bisector = bisector / np.maximum(size, 1e-9)[:, None]
        # step along the bisector that gains one unit of distance from both edges, limited at sharp corners
        mitre = bisector * np.minimum(2 / np.maximum(size, 0.7), 2.5)[:, None]
        partners = self._mitre_partners(bisector)
        for i in range(len(self.length)):
            j = self.previous[i]
            point = self.first[i]
            if self.is_end[i]:  # the rung along the end belongs to the side edges
                inward = self.along[i] / max(0.5, self.along[i] @ self.inward[j])
                self.last_node[j] = self.add_node(j, self.length[j], inward, point)
            elif self.is_end[j]:
                inward = -self.along[j] / max(0.5, -self.along[j] @ self.inward[i])
                self.first_node[i] = self.add_node(i, 0.0, inward, point)
            else:
                straight = self.turn[i] <= -60 and i not in partners and self.has_ladder[i]
                self.last_node[j] = self.add_node(j, self.length[j], self.inward[j] if straight else mitre[i],
                                                  point)
                self.first_node[i] = self.add_node(i, 0.0, self.inward[i] if straight else mitre[i], point)
        for i in np.nonzero(self.is_end)[0]:
            self.add_rung(self.last_node[self.previous[i]], self.first_node[self.following[i]])
        for inner, outer in partners.items():
            self._add_mitre(inner, outer, bend)
        self.open_corners = [i for i in np.nonzero(self.reentrant & self.has_ladder)[0] if i not in partners]

    def _mitre_partners(self, bisector):
        """For re-entrant corners of 20 to 110 degrees the outer corner at the other end of the mitre.

        It is the closest free one with the same angle that lies on the bisector of both corners and that
        no other metal edge hides. Returns {re-entrant corner: outer corner}; a corner has the number of
        the edge that starts there.
        """
        corners = self.start
        near_end = self.is_end | self.is_end[self.previous]
        partners, taken = {}, set()
        for i in np.nonzero((self.turn < -20) & (self.turn > -110) & self.has_ladder)[0]:
            step = corners - corners[i]
            distance = np.hypot(*step.T)
            width = min(self.ray(corners[i], self.inward[k], -1, False).distance
                        for k in (self.previous[i], i))
            reach = 1.5 / np.cos(np.radians(self.turn[i] / 2)) * width
            direction = step / np.maximum(distance, 1e-9)[:, None]
            suitable = (self.has_ladder & ~near_end & (abs(self.turn + self.turn[i]) < 20)
                        & (distance > 1e-3) & (distance < min(LONGEST_RUNG, reach))
                        & (direction @ bisector[i] > 0.88) & (-(direction * bisector).sum(1) > 0.88))
            for k in np.argsort(np.where(suitable, distance, np.inf)):
                if not suitable[k]:
                    break
                if k in taken:
                    continue
                if self.ray(corners[i], direction[k], -1, False).distance > distance[k] - 1e-2:
                    partners[i] = k
                    taken.add(k)
                    break
        return partners

    def _add_mitre(self, inner, outer, bend):
        """Rung from a re-entrant to an outer corner, with the wanted cell lengths around it."""
        half_turn = self.turn[inner] / 2
        width = np.hypot(*(self.start[outer] - self.start[inner])) * np.cos(np.radians(half_turn))
        if self.turn[inner] < -60:
            wanted = 0.5 * width
        else:
            wanted = bend * width if bend else np.inf
        self.add_rung(self.first_node[inner], self.first_node[outer])
        inner_nodes = self.first_node[inner], self.last_node[self.previous[inner]]
        outer_nodes = self.first_node[outer], self.last_node[self.previous[outer]]
        for node in inner_nodes + outer_nodes:
            node.cell_length = min(node.cell_length, wanted)
        for node in outer_nodes:  # straight across from here lies the next straight piece: do not divide
            node.shadow = width * np.tan(np.radians(-half_turn))

    def cast_from_corners(self, longest):
        """Rungs from the re-entrant corners without a mitre, as at branches."""
        for i in self.open_corners:
            before = self.previous[i]
            corner = self.start[i]
            widths = [self.ray(corner, self.inward[k], -1, False).distance for k in (before, i)]
            bisector = self.inward[before] + self.inward[i]
            diagonal = self.ray(corner, bisector / np.hypot(*bisector), -1, False).distance
            narrowest = min(*widths, diagonal)
            sharp = self.turn[i] <= -60  # one rung per edge; at a flat corner one along the bisector
            if sharp:
                rays = zip((self.last_node[before], self.first_node[i]), widths)
            else:
                rays = [(self.first_node[i], min(widths))]
            for node, width in rays:
                if width > max(2.5 * narrowest, 15.0):
                    continue  # it would run along the conductor instead of across
                direction = node.inward / np.hypot(*node.inward)
                if not sharp and self.ray(corner, direction, -1, False).distance > 1.6 * width:
                    continue
                length = self.cast(node, True, longest)
                if length is not None:
                    node.cell_length = min(node.cell_length, 0.5 * length)


# ---------------------------------------------------------------- vias
def _set_via_windows(plan, vias):
    """Reserve one cell, centred on the via, for every via or row of port vias.

    A centred cell takes up the via current without a sideways step. The window is a stretch of the
    nearest side edge with firm nodes at its ends and no node between them. Returns the new nodes.
    """
    new_nodes = []
    for x, y, diameter in vias:
        centre = np.array([x, y])
        edge = _side_edge(plan, centre)
        if edge is None:
            continue
        place = ((centre - plan.start) * plan.along).sum(1)[edge]
        half = max(0.8 * diameter, 0.55)
        free = min(plan.ray(centre, sign * plan.along[edge], -1, False).distance for sign in (1, -1))
        if free < 2.2 * half:  # close to an end: up to the end
            half = max(free, 0.5)
        window = (place - half, place + half)
        existing = plan.windows.get(edge, ())
        if any(abs(window[0] - start) + abs(window[1] - end) < 0.4 for start, end in existing):
            continue  # another via of the same row
        if any(window[0] < end - 0.1 and window[1] > start + 0.1 for start, end in existing):
            continue
        plan.windows.setdefault(edge, []).append(window)
        opposite = plan.ray(centre, plan.inward[edge], -1, False)
        if opposite.kind == EDGE and plan.inward[opposite.number] @ plan.inward[edge] < -0.9:
            other_window = (opposite.place - half, opposite.place + half)
            plan.windows.setdefault(opposite.number, []).append(other_window)
        for border in window:
            node = plan.nearest_node(edge, border)
            inside = 0.3 < border < plan.length[edge] - 0.3
            if inside and abs(node.place - border) > 0.25 * half:
                node = plan.add_node(edge, border)
                new_nodes.append(node)
            node.cell_length = min(node.cell_length, 2 * half)
    return new_nodes


def _side_edge(plan, centre):
    """Number of the nearest side edge beside a via that is not hidden by other edges, or None."""
    depth = ((centre - plan.start) * plan.inward).sum(1)
    place = ((centre - plan.start) * plan.along).sum(1)
    suitable = (~plan.is_end & (depth > 0) & (depth < LONGEST_RUNG)
                & (place > -0.05) & (place < plan.length + 0.05))
    for i in np.argsort(np.where(suitable, depth, np.inf))[:6]:
        if not suitable[i]:
            break
        seen = plan.ray(centre, -plan.inward[i], -1, False).number
        if seen in (i, plan.previous[i], plan.following[i]):
            return int(i)
    return None


# ---------------------------------------------------------------- the ladder
def build_ladders(plan, vias, options, end_length):
    """Set the nodes and rungs on all edges that carry a ladder.

    The order matters, because later rungs give way to earlier ones: ends and mitres, vias, branches,
    then the divisions between them. end_length: cell length at an open end.
    """
    plan.find_ends()
    plan.set_corners(options.bend)
    via_nodes = _set_via_windows(plan, vias)
    for i in np.nonzero(plan.is_end)[0]:
        for node in (plan.last_node[plan.previous[i]], plan.first_node[plan.following[i]]):
            at_end = [end - start for start, end in plan.windows.get(node.edge, ())
                      if start < node.place + 0.3 and end > node.place - 0.3]
            if at_end:
                node.cell_length = min(node.cell_length, at_end[0])
            elif node.cell_length == np.inf:
                node.cell_length = end_length
    plan.cast_from_corners(options.length)
    for node in via_nodes:
        plan.cast(node, True, options.length)
    plan.cast_waiting(options.length)
    # short edges first: at a bend this is the inner side, whose rungs always arrive on the outer side
    for i in np.argsort(plan.length, kind="stable"):
        if plan.has_ladder[i] and not plan.is_end[i]:
            _divide_side(plan, i, options)


def _divide_side(plan, edge, options):
    """Nodes and rungs between the fixed nodes of one side edge."""
    width = plan.metal_across(edge, plan.length[edge] * 0.5)
    longest = min(options.length, max(4.0, options.aspect * width))
    nodes = plan.nodes[edge]
    places = []
    for node1, node2 in zip(nodes, nodes[1:]):
        if _is_window(plan, edge, node1, node2):
            continue
        for place in plan.divisions(node1, node2, longest):
            start = plan.start[edge] + plan.along[edge] * place
            opposite = plan.ray(start, plan.inward[edge], edge, True, 0.6)
            if opposite.kind == RUNG and node2.place - node1.place < 1.5 * options.core:
                continue  # another conductor joins opposite: do not divide its mouth
            places.append(place)
    for place in places:
        nearest = plan.nearest_node(edge, place)
        if abs(nearest.place - place) < 0.2 or plan.is_served(edge, place, longest):
            continue
        plan.cast(plan.add_node(edge, place), False, longest)
        plan.cast_waiting(options.length)


def _is_window(plan, edge, node1, node2):
    """True if the two nodes are the ends of a via window."""
    for start, end in plan.windows.get(edge, ()):
        tolerance = 0.3 * (end - start)
        if abs(start - node1.place) < tolerance and abs(end - node2.place) < tolerance:
            return True
    return False


# ---------------------------------------------------------------- points on the rungs
def set_depths(plan, law, core, core_outside=None, allowed=None):
    """Put points on all rungs and in front of all nodes without a rung.

    law(node, width, opposite): distances of the points from the edge of `node`, where `width` is the
        extent of the metal across (inf if unknown) and `opposite` the node at the other end or None.
    core, core_outside: largest cell between the outermost of these points, on rungs of a ladder and on
        other rungs (None: the same).
    allowed(places, depths): tells for points in front of nodes without a rung whether they are free.
    """
    _choose_depths(plan, law, allowed)
    for nodes in plan.nodes:
        for node in nodes:
            place = plan.position(node.point)
            node.depth_points = [plan.point(place + depth * node.inward) for depth in node.depths]
    plan.middle_points = []
    for node1, node2 in plan.rungs:
        start = plan.position(node1.depth_points[-1] if node1.depth_points else node1.point)
        end = plan.position(node2.depth_points[-1] if node2.depth_points else node2.point)
        length = np.hypot(*(end - start))
        on_ladder = core_outside is None or plan.has_ladder[max(node1.edge, node2.edge)]
        largest = core if on_ladder else core_outside
        n = max(1, int(np.ceil(length / _slant(node1, node2) / largest - 0.1)))
        plan.middle_points.append([plan.point(start + (end - start) * k / n) for k in range(1, n)])
    _move_onto_rungs(plan)


def _slant(node1, node2):
    """Length of a rung per unit of perpendicular distance between its edges."""
    return max(np.hypot(*node.inward) if node.edge >= 0 else 1.0 for node in (node1, node2))


def _choose_depths(plan, law, allowed):
    """Set `depths` of all nodes; a node with several rungs takes the fewest and smallest depths."""
    width_at = {}  # point -> width of the metal there
    for node1, node2 in plan.rungs:
        length = np.hypot(*(plan.position(node1.point) - plan.position(node2.point)))
        width = length / _slant(node1, node2)
        for node, opposite in ((node1, node2), (node2, node1)):
            if node.edge < 0:
                node.depths = []
                continue
            if opposite.edge >= 0:
                width_at[node.point] = min(width, width_at.get(node.point, np.inf))
            # a rung that ends inside the metal has no second edge cell: room as in twice the width
            depths = law(node, width if opposite.edge >= 0 else 2 * width, opposite)
            old = node.depths
            if old is None or len(depths) < len(old) or (depths and old and depths[0] < old[0]):
                node.depths = depths
    without_rung = []
    for nodes in plan.nodes:
        for node in nodes:
            if node.depths is not None:
                continue
            if node.n_rungs:
                node.depths = []
                continue
            width = width_at.get(node.point, np.inf) if plan.has_ladder[node.edge] else np.inf
            node.depths = law(node, width, None)
            without_rung.append(node)
    if allowed is None or not any(node.depths for node in without_rung):
        return
    places = np.array([plan.position(node.point) + depth * node.inward
                       for node in without_rung for depth in node.depths])
    free = allowed(places, np.array([depth for node in without_rung for depth in node.depths]))
    first = 0
    for node in without_rung:  # keep the depths up to the first one that is not free
        own = free[first:first + len(node.depths)]
        first += len(own)
        if not own.all():
            node.depths = node.depths[:int(np.argmin(own))]


def _move_onto_rungs(plan):
    """Move rung ends that lie on another rung onto its line, which its points may have bent slightly."""
    for pair in plan.rungs:
        for node in pair:
            if node.edge >= 0 or node.on_rung < 0:
                continue
            node1, node2 = plan.rungs[node.on_rung]
            chain = [node1.point, *node1.depth_points, *plan.middle_points[node.on_rung],
                     *node2.depth_points[::-1], node2.point]
            corners = np.array([plan.points[number] for number in chain])
            place = plan.position(node.point)
            step = np.diff(corners, axis=0)
            length2 = np.maximum((step * step).sum(1), 1e-12)
            t = np.clip(((place - corners[:-1]) * step).sum(1) / length2, 0, 1)
            foot = corners[:-1] + t[:, None] * step
            nearest = foot[int(np.argmin(np.hypot(*(foot - place).T)))]
            to_corner = np.hypot(*(corners - nearest).T)
            if to_corner.min() < 0.45:
                node.point = chain[int(np.argmin(to_corner))]
            else:
                node.point = plan.point(nearest)


# ---------------------------------------------------------------- signal conductor
NARROW_WIDTH = 0.6  # [um] a conductor narrower than this has a single cell across


def conductor_plan(polygon, vias, options, level_edges):
    """Plan of one signal conductor.

    polygon: a single polygon; vias: (x, y, diameter) of its vias; options: see `quadmesh.mesh_options`;
    level_edges: start points and end points of all metal edges of the level, for the gaps between
    conductors.
    """
    plan = LadderPlan(options.growth)
    for ring in clean_rings(polygon):
        plan.add_ring(ring, CONDUCTOR)
    plan.finish_edges()
    gap = np.full(len(plan.length), np.inf)
    for i in range(len(gap)):
        distances = [_gap_at(plan.start[i] + plan.along[i] * t * plan.length[i], -plan.inward[i], level_edges)
                     for t in (0.15, 0.3, 0.5, 0.7, 0.85)]
        gap[i] = np.sort(distances)[1]  # not the smallest: a single place says little about the edge
        # the charge crowds more where a neighbour is close
        plan.edge_cell[i] = min(options.edge, max(0.5, 0.3 * gap[i]))
    plan.merge_distance = 0.4 * plan.edge_cell.min()
    build_ladders(plan, vias, options, end_length=max(options.edge, 0.6))

    def law(node, width, opposite):
        """Depths on a conductor, with a second line where the options ask for it."""
        second = options.second_line
        if not second and width < np.inf and gap[node.edge] < options.narrow_gap * width:
            second = options.gap_line
        return _conductor_depths(plan.edge_cell[node.edge], width, second)

    set_depths(plan, law, options.core)
    return plan


def _gap_at(place, direction, level_edges):
    """Width of the gap in front of an edge: distance to the next metal edge of the same level."""
    start, end = level_edges
    edge = end - start
    length = np.hypot(*edge.T)
    q = start - place
    with np.errstate(divide="ignore", invalid="ignore"):  # parallel edges and repeated corners
        along = edge / length[:, None]
        det = direction[0] * along[:, 1] - direction[1] * along[:, 0]
        t = (q[:, 0] * along[:, 1] - q[:, 1] * along[:, 0]) / det
        r = (q[:, 0] * direction[1] - q[:, 1] * direction[0]) / det
        hit = (abs(det) > 1e-9) & (t > 1e-3) & (r > -1e-6) & (r < length + 1e-6)
    return float(np.where(hit, t, np.inf).min())


def _conductor_depths(edge_cell, width, second=0.0):
    """Distances of the points from one edge of a conductor of the given width.

    None on a narrow conductor, which has a single cell across; else the edge cell and, if it fits, a
    second line at `second` edge cells. Below `NARROW_WIDTH` (1.3 um until decision 120) a conductor had one cell
    across whatever `edge`: two lines 1 um wide 0.24 um apart gave 84 pF/m between them for 141.
    """
    if width < 2.0 * edge_cell or width < NARROW_WIDTH:
        return []
    if second and second * edge_cell < 0.4 * width:
        return [edge_cell, second * edge_cell]
    return [min(edge_cell, width / 3)]


# ---------------------------------------------------------------- from the plan to segments
def plan_segments(plan):
    """Points (n, 2) and segments (m, 2) of a plan for the constrained triangulation.

    The segments are accepted in the order of their importance: outline, rungs, lines along the edges,
    lines through the middle, and at last the short pieces in front of nodes without a rung. Segments
    that cross earlier ones are dropped.
    """
    edge_nodes = [node for nodes in plan.nodes for node in nodes]
    segments = list(zip(plan.first, plan.last))
    n_outline = len(segments)
    for (node1, node2), middle in zip(plan.rungs, plan.middle_points):
        segments += _chain([node1.point, *node1.depth_points, *middle, *node2.depth_points[::-1],
                            node2.point])
    for nodes in plan.nodes:
        for level in range(max((len(node.depth_points) for node in nodes), default=0)):
            segments += _chain([node.depth_points[level] for node in nodes
                                if len(node.depth_points) > level])
    segments += _middle_lines(plan)
    for node in edge_nodes:
        segments += _chain([node.point, *node.depth_points])
    segments = np.array(segments, np.int64)
    points = np.array(plan.points)
    target = _merged_numbers(points, plan)
    reach = np.where(np.arange(len(segments)) < n_outline, 2e-3, 0.3 * plan.merge_distance)
    segments = target[segments]
    keep = (segments >= 0).all(1) & (segments[:, 0] != segments[:, 1])
    segments, reach = segments[keep], reach[keep]
    used = np.union1d(segments.ravel(), [node.point for node in edge_nodes])
    points, segments = points[used], np.searchsorted(used, segments)
    return points, accept_segments(points, segments[:, 0], segments[:, 1], reach, 2e-3)


def _chain(numbers):
    """Segments between consecutive points."""
    return list(zip(numbers, numbers[1:]))


def _middle_lines(plan):
    """Segments that join the middle points of neighbouring rungs between the same two edges."""
    groups = {}
    for (node1, node2), middle in zip(plan.rungs, plan.middle_points):
        if not middle or node1.edge < 0 or node2.edge < 0:
            continue
        lower, upper = min(node1.edge, node2.edge), max(node1.edge, node2.edge)
        if node1.edge == lower:
            entry = (node1.place, middle)
        else:
            entry = (node2.place, middle[::-1])
        groups.setdefault((lower, upper, len(middle)), []).append(entry)
    segments = []
    for group in groups.values():
        group.sort(key=lambda entry: entry[0])
        for (_, middle1), (_, middle2) in zip(group, group[1:]):
            segments += list(zip(middle1, middle2))
    return segments


def _merged_numbers(points, plan):
    """New number of every point after points that nearly coincide have been merged.

    A point inside the metal moves onto the closest point within `merge_distance` that has precedence:
    corners before edge nodes before inner points. An inner point that lies almost but not exactly on an
    edge would leave a sliver there; it gets the number -1.
    """
    n = len(points)
    corner, edge_node, inner = 0, 1, 2
    rank = np.full(n, inner)
    rank[[node.point for nodes in plan.nodes for node in nodes]] = edge_node
    rank[plan.first] = corner
    order = np.lexsort((np.arange(n), rank))
    position = np.empty(n, int)
    position[order] = np.arange(n)
    target = np.arange(n)
    close = cKDTree(points).query_ball_point(points, plan.merge_distance)
    for i in order:
        if rank[i] < inner:
            continue
        candidates = [k for k in close[i] if k != i and target[k] == k and position[k] < position[i]]
        if candidates:
            target[i] = min(candidates, key=lambda k: np.hypot(*(points[k] - points[i])))
    kept = np.nonzero((rank == inner) & (target == np.arange(n)))[0]
    rows = max(1, 500000 // len(plan.length))  # in blocks: the table of all distances can take gigabytes
    for block in (kept[k:k + rows] for k in range(0, len(kept), rows)):
        step = points[block][:, None] - plan.start[None]
        t = np.clip((step * plan.along[None]).sum(2), 0, plan.length)
        off = step - t[..., None] * plan.along[None]
        distance = np.hypot(*np.moveaxis(off, 2, 0)).min(1)
        target[block[(distance < 0.6 * plan.merge_distance) & (distance > 2e-3)]] = -1
    return target
