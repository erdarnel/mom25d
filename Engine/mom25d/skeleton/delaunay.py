"""Constrained Delaunay triangulation: given points and line segments, no points added.

The points are inserted one after the other into a large triangle around all of
them. After every insertion the edges near the new point are flipped until no
triangle has another point inside its circle. A segment that is not an edge
yet becomes one by flipping the edges that it crosses; afterwards the flips go
on wherever no segment is in the way. What lies outside of the outline or in a
hole is found by walking from triangle to triangle up to the segments.

Coordinates are rounded to a grid of 2**27 steps along the longer side of the
region (15 pm for 2 mm). With integers it is exact on which side of a line a
point lies, so rounding errors can never make triangles overlap. The circle
test uses floating-point numbers with a bound of their error: an edge is only
flipped if the test is certain, and hence the flips come to an end.
"""

import numba as nb
import numpy as np

STEPS = 2 ** 27  # with the triangle around all points, products of two distances still fit into 64 bits
AROUND = np.array([[-2, -2], [8, -2], [-2, 8]]) * STEPS  # this triangle
CERTAIN = 1.2e-15  # relative error bound of the circle test in double precision

DONE, CROSSING, LOST = range(3)


def triangulate(points, segments, holes=()):
    """Triangles (m, 3) of the region enclosed by segments.

    points   : (n, 2), all of them become corners if they lie in the region
    segments : (k, 2) point numbers. Those of the outline and of the holes must be closed; others may lie anywhere.
               A segment is divided at the points that lie on it. Two segments must not cross.
    holes    : a place (x, y) inside every hole

    Returns the triangles, anticlockwise, and the segments as edges of these triangles (l, 2). ValueError if two
    segments cross.
    """
    points = np.asarray(points, float)
    low = points.min(0)
    unit = max(np.ptp(points, axis=0).max(), 1e-300) / STEPS
    grid = np.concatenate([np.rint((points - low) / unit).astype(np.int64), AROUND])
    mesh = _Triangles(grid)
    number = np.arange(len(grid))
    _insert(grid, _snake(grid[:-3]), number, *mesh)
    segments = number[np.asarray(segments, np.int64).reshape(-1, 2)]
    state, at = _add_segments(grid, segments, *mesh)
    if state == CROSSING:
        ends = ", ".join(f"({x:.4g}, {y:.4g})" for x, y in points[segments[at]])
        raise ValueError(f"the segment between {ends} crosses another one")
    if state == LOST:
        raise ValueError("the triangulation failed")
    places = np.rint((np.asarray(holes, float).reshape(-1, 2) - low) / unit)
    keep = _inside(grid, places, *mesh)
    corner, fixed = mesh.corner[:mesh.count[0]][keep], mesh.fixed[:mesh.count[0]][keep]
    edges = np.concatenate([corner[:, [k - 2, k - 1]][fixed[:, k]] for k in range(3)])
    return corner, np.unique(np.sort(edges, 1), axis=0)


class _Triangles(tuple):
    """The arrays of a triangulation of up to n points: the triangle around all points at the start.

    corner : (m, 3) points of every triangle, anticlockwise
    across : (m, 3) neighbour at the side opposite to each corner, -1 if there is none
    fixed  : (m, 3) True if this side is a segment
    home   : (n,) one of the triangles at each point
    count  : (1,) number of triangles in use
    """

    corner, across, fixed, home, count = (property(lambda self, k=k: self[k]) for k in range(5))

    def __new__(cls, grid):
        n = len(grid)
        corner = np.zeros((2 * n, 3), np.int64)
        corner[0] = n - 3, n - 2, n - 1
        return super().__new__(cls, (corner, np.full((2 * n, 3), -1, np.int64),
                                     np.zeros((2 * n, 3), bool), np.zeros(n, np.int64), np.ones(1, np.int64)))


def _snake(grid):
    """Order of the points along rows of squares, in turn from left to right and back: neighbours in the order are
    neighbours in the plane, so the search for the triangle of the next point is short."""
    n = max(1, round(np.sqrt(len(grid) / 3)))
    column, row = np.minimum(grid * n // STEPS, n - 1).T
    return np.argsort(row * n + np.where(row % 2, n - 1 - column, column), kind="stable")


# ---------------------------------------------------------------- tests
@nb.njit(cache=True)
def _side(p, a, b, c):
    """Positive if c lies on the left of the line from a to b, zero if it lies on it."""
    return (p[b, 0] - p[a, 0]) * (p[c, 1] - p[a, 1]) - (p[b, 1] - p[a, 1]) * (p[c, 0] - p[a, 0])


@nb.njit(cache=True)
def _in_circle(p, a, b, c, d):
    """True if d certainly lies inside the circle through a, b and c, which are anticlockwise."""
    ax, ay = float(p[a, 0] - p[d, 0]), float(p[a, 1] - p[d, 1])
    bx, by = float(p[b, 0] - p[d, 0]), float(p[b, 1] - p[d, 1])
    cx, cy = float(p[c, 0] - p[d, 0]), float(p[c, 1] - p[d, 1])
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    det = a2 * (bx * cy - by * cx) + b2 * (cx * ay - cy * ax) + c2 * (ax * by - ay * bx)
    size = (a2 * (abs(bx * cy) + abs(by * cx)) + b2 * (abs(cx * ay) + abs(cy * ax))
            + c2 * (abs(ax * by) + abs(ay * bx)))
    return det > CERTAIN * size


# ---------------------------------------------------------------- triangles and flips
@nb.njit(cache=True)
def _slot(row, value):
    """Place of a value among the three of a triangle."""
    return 0 if row[0] == value else 1 if row[1] == value else 2


@nb.njit(cache=True)
def _set(t, a, b, c, na, nb_, nc, fa, fb, fc, corner, across, fixed, home):
    """Write triangle t with its corners, its neighbours opposite to them and the segments."""
    corner[t, 0], corner[t, 1], corner[t, 2] = a, b, c
    across[t, 0], across[t, 1], across[t, 2] = na, nb_, nc
    fixed[t, 0], fixed[t, 1], fixed[t, 2] = fa, fb, fc
    home[a] = home[b] = home[c] = t


@nb.njit(cache=True)
def _flip(t, k, corner, across, fixed, home):
    """Exchange the side of triangle t opposite to corner k for the other diagonal of the two triangles there. The
    corner k is then corner 0 of both of them, the opposite point corner 2 of t and corner 1 of the other."""
    a, b, c = corner[t, k], corner[t, (k + 1) % 3], corner[t, (k + 2) % 3]
    u = across[t, k]
    j = _slot(across[u], t)
    d = corner[u, j]
    ca, ab = across[t, (k + 1) % 3], across[t, (k + 2) % 3]
    f_ca, f_ab = fixed[t, (k + 1) % 3], fixed[t, (k + 2) % 3]
    bd, dc = across[u, (j + 1) % 3], across[u, (j + 2) % 3]  # u has the corners d, c, b
    f_bd, f_dc = fixed[u, (j + 1) % 3], fixed[u, (j + 2) % 3]
    _set(t, a, b, d, bd, u, ab, f_bd, False, f_ab, corner, across, fixed, home)
    _set(u, a, d, c, dc, ca, t, f_dc, f_ca, False, corner, across, fixed, home)
    if bd >= 0:
        across[bd, _slot(across[bd], u)] = t
    if ca >= 0:
        across[ca, _slot(across[ca], t)] = u


@nb.njit(cache=True)
def _insert(p, order, number, corner, across, fixed, home, count):
    """Insert the points in the given order. A point at the place of an earlier one gets its number."""
    stack = np.empty(len(corner), np.int64)
    t = 0
    for new in order:
        # walk towards the point
        turn = 0
        while True:
            turn += 1
            for i in range(3):
                k = (i + turn) % 3
                if _side(p, corner[t, (k + 1) % 3], corner[t, (k + 2) % 3], new) < 0:
                    t = across[t, k]
                    break
            else:
                break
        a, b, c = corner[t, 0], corner[t, 1], corner[t, 2]
        same = -1
        for q in (a, b, c):
            if p[q, 0] == p[new, 0] and p[q, 1] == p[new, 1]:
                same = q
        if same >= 0:
            number[new] = same
            continue
        # divide the triangle into three; if the point lies on a side, one of them is flat until the next flip
        u, v = count[0], count[0] + 1
        count[0] += 2
        na, nb_, nc = across[t, 0], across[t, 1], across[t, 2]
        _set(t, new, a, b, nc, u, v, False, False, False, corner, across, fixed, home)
        _set(u, new, b, c, na, v, t, False, False, False, corner, across, fixed, home)
        _set(v, new, c, a, nb_, t, u, False, False, False, corner, across, fixed, home)
        if na >= 0:
            across[na, _slot(across[na], t)] = u
        if nb_ >= 0:
            across[nb_, _slot(across[nb_], t)] = v
        stack[0], stack[1], stack[2] = t, u, v
        n = 3
        while n:
            n -= 1
            s = stack[n]
            k = _slot(corner[s], new)
            other = across[s, k]
            if other < 0:
                continue
            b, c = corner[s, (k + 1) % 3], corner[s, (k + 2) % 3]
            d = corner[other, _slot(across[other], s)]
            if _side(p, b, c, new) == 0 or _in_circle(p, new, b, c, d):
                _flip(s, k, corner, across, fixed, home)
                stack[n], stack[n + 1] = s, other
                n += 2


# ---------------------------------------------------------------- segments
@nb.njit(cache=True)
def _find_edge(a, b, corner, across, home):
    """(triangle, corner opposite to the side) of the side between two points, (-1, -1) if there is none."""
    if a >= len(home) - 3:  # a corner of the large triangle: the triangles do not go all the way round it
        a, b = b, a
    t = start = home[a]
    while True:
        k = _slot(corner[t], a)
        if corner[t, (k + 1) % 3] == b:
            return t, (k + 2) % 3
        if corner[t, (k + 2) % 3] == b:
            return t, (k + 1) % 3
        t = across[t, (k + 1) % 3]
        if t < 0 or t == start:
            return -1, -1


@nb.njit(cache=True)
def _add_segments(p, segments, corner, across, fixed, home, count):
    """Make every segment an edge. Returns the state and the number of the segment that failed."""
    crossed = np.empty((len(corner), 2), np.int64)
    for number in range(len(segments)):
        a, end = segments[number, 0], segments[number, 1]
        while a != end:
            state, a = _add_piece(p, a, end, crossed, corner, across, fixed, home)
            if state != DONE:
                return state, number
    # the circle criterion again wherever no segment is in the way
    stack = np.empty(3 * len(corner), np.int64)
    waiting = np.zeros(3 * len(corner), np.bool_)
    n = 0
    for side in range(3 * count[0]):
        stack[n] = side
        waiting[side] = True
        n += 1
    while n:
        n -= 1
        t, k = divmod(stack[n], 3)
        waiting[stack[n]] = False
        u = across[t, k]
        if u < 0 or fixed[t, k]:
            continue
        a, b, c = corner[t, k], corner[t, (k + 1) % 3], corner[t, (k + 2) % 3]
        d = corner[u, _slot(across[u], t)]
        if _side(p, a, d, b) < 0 < _side(p, a, d, c) and _in_circle(p, a, b, c, d):
            _flip(t, k, corner, across, fixed, home)
            for side in (3 * t, 3 * t + 1, 3 * t + 2, 3 * u, 3 * u + 1, 3 * u + 2):
                if not waiting[side]:
                    waiting[side] = True
                    stack[n] = side
                    n += 1
    return DONE, -1


@nb.njit(cache=True)
def _add_piece(p, a, end, crossed, corner, across, fixed, home):
    """Make the segment from a towards `end` an edge as far as the first point on it. Returns the state and this
    point."""
    # the triangle at a through which the segment leaves
    t = start = home[a]
    while True:
        k = _slot(corner[t], a)
        right, left = corner[t, (k + 1) % 3], corner[t, (k + 2) % 3]
        side_right, side_left = _side(p, a, end, right), _side(p, a, end, left)
        ahead = ((p[right, 0] - p[a, 0]) * (p[end, 0] - p[a, 0])
                 + (p[right, 1] - p[a, 1]) * (p[end, 1] - p[a, 1])) > 0
        if side_right == 0 and ahead:
            slot = (k + 2) % 3
            fixed[t, slot] = True
            u = across[t, slot]
            if u >= 0:
                fixed[u, _slot(across[u], t)] = True
            return DONE, right
        if side_right < 0 < side_left:
            break
        t = across[t, (k + 1) % 3]
        if t < 0 or t == start:
            return LOST, a
    # all edges that it crosses, up to the first point on it
    n = 0
    b = -1
    while b < 0:
        if fixed[t, k]:
            return CROSSING, a
        crossed[n, 0], crossed[n, 1] = right, left
        n += 1
        u = across[t, k]
        far = corner[u, _slot(across[u], t)]
        side = _side(p, a, end, far)
        if side == 0:
            b = far
        elif side > 0:
            k = _slot(corner[u], left)
            left = far
        else:
            k = _slot(corner[u], right)
            right = far
        t = u
    # flip them until none is left; an edge in a quadrilateral that is not convex has to wait for the others
    first, waits = 0, 0
    while n:
        c, d = crossed[first, 0], crossed[first, 1]
        t, k = _find_edge(c, d, corner, across, home)
        u = across[t, k]
        near, far = corner[t, k], corner[u, _slot(across[u], t)]
        first = (first + 1) % len(crossed)
        n -= 1
        s1, s2 = _side(p, near, far, c), _side(p, near, far, d)
        if (s1 > 0 > s2) or (s1 < 0 < s2):
            _flip(t, k, corner, across, fixed, home)
            waits = 0
            s1, s2 = _side(p, a, b, near), _side(p, a, b, far)
            if not ((s1 > 0 > s2) or (s1 < 0 < s2)):
                continue
            c, d = near, far
        else:
            waits += 1
            if waits > n + 1:
                return LOST, a
        last = (first + n) % len(crossed)
        crossed[last, 0], crossed[last, 1] = c, d
        n += 1
    t, k = _find_edge(a, b, corner, across, home)
    if t < 0:
        return LOST, a
    fixed[t, k] = True
    u = across[t, k]
    fixed[u, _slot(across[u], t)] = True
    return DONE, b


# ---------------------------------------------------------------- outline
@nb.njit(cache=True)
def _inside(p, holes, corner, across, fixed, home, count):
    """Which triangles lie neither outside of the outline nor in a hole."""
    n_triangles = count[0]
    keep = np.ones(n_triangles, np.bool_)
    stack = np.empty(n_triangles, np.int64)
    n = 0
    for t in range(n_triangles):
        if corner[t].max() >= len(p) - 3:
            keep[t] = False
            stack[n] = t
            n += 1
    for h in range(len(holes)):
        x, y = holes[h, 0], holes[h, 1]
        for t in range(n_triangles):
            within = True
            for k in range(3):
                a, b = corner[t, k], corner[t, (k + 1) % 3]
                ax, ay = float(p[a, 0]), float(p[a, 1])
                if (p[b, 0] - ax) * (y - ay) - (p[b, 1] - ay) * (x - ax) < 0:
                    within = False
                    break
            if within:
                if keep[t]:
                    keep[t] = False
                    stack[n] = t
                    n += 1
                break
    while n:
        n -= 1
        t = stack[n]
        for k in range(3):
            u = across[t, k]
            if u >= 0 and not fixed[t, k] and keep[u]:
                keep[u] = False
                stack[n] = u
                n += 1
    return keep
