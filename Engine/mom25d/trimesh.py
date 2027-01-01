"""Unstructured triangular meshing of a Layout (constrained Delaunay, via
Shewchuk's Triangle where the `triangle` package is installed, else mesher.py, which
needs numba; needs shapely).

Per metal layer:
- every port feed line gets a structured strip in its own coordinates (s
  along the feed, t across; any direction): lines at the copper edges,
  `edge_cell` inside them and in between; transverse cuts at most `s_edge`
  apart, incl. the reference plane, gap and open end. Cells are split into
  triangles with alternating diagonals like the tensor grid. Port cuts are
  therefore mesh edges and `PortModel` works unchanged.
- every other copper edge gets a constraint line `edge_cell` inside it
  (edge-current singularity). Edges and these lines are divided every
  s_edge = min(max_cell, max_aspect * edge_cell).
- the thin edge band between them is triangulated from those points only
  (no refinement), so its cells keep the aspect ratio <= ~max_aspect along
  straight edges -- like the tensor grid's edge strips, but bounded.
- the interior (exact polygons: rectangles, shapely polygons, pours, round
  pads; via holes as constraint circles) is refined to a smallest angle of
  `min_angle` and a largest area of max_cell^2 / 2.
- all parts share their boundary nodes (no Steiner points on segments), so
  the mesh is conforming; a check refuses free edges inside copper.
"""

import numpy as np
from scipy.spatial import cKDTree


def _fill(lines, step):
    """Sorted unique coordinates with every gap subdivided to <= step."""
    lines = np.unique(np.asarray(lines, float))
    out = [lines[:1]]
    for a, b in zip(lines[:-1], lines[1:]):
        n = max(int(np.ceil((b - a) / step - 1e-9)), 1)
        out.append(a + (b - a) * np.arange(1, n + 1) / n)
    return np.concatenate(out)


def _dedupe(vals, keep, d):
    """Values not within d of `keep` or of an earlier kept value."""
    out = list(keep)
    for v in sorted(vals):
        if not out or np.min(np.abs(np.asarray(out) - v)) >= d:
            out.append(v)
    return out[len(keep):]


def _drop_close(lines, keep, d):
    """Drop entries of `lines` closer than d to any of `keep`."""
    keep = np.asarray(keep, float)
    if not keep.size:
        return list(lines)
    return [c for c in lines if np.min(np.abs(keep - c)) >= d]


def _on_feed_boundary(pts, port, tol):
    """Points on the boundary of a port's feed rectangle (any direction)."""
    s, t = port.local(pts)
    W2, L = port.width / 2, port.length
    ends = ((np.abs(s) < tol) | (np.abs(s - L) < tol)) & (np.abs(t) < W2 + tol)
    sides = (np.abs(np.abs(t) - W2) < tol) & (s > -tol) & (s < L + tol)
    return ends | sides


class _Feed:
    """Structured strip of one port feed line."""

    def __init__(self, port, e, s_edge, max_cell, r_max, extra_s=(), extra_t=(), d_merge=0.0):
        self.port = port
        W, L = port.width, port.length
        base = [0.0, port.s_gap, L]
        self.s = _fill(base + _dedupe(extra_s, base, d_merge), s_edge)
        extra_t = _dedupe(extra_t, [-W / 2, W / 2], d_merge)
        t = [-W / 2, W / 2, *extra_t]
        if e and W > 3 * e:
            t += _drop_close([-W / 2 + e, W / 2 - e], extra_t, 0.5 * e)
        step = min(max_cell, r_max * float(np.min(np.diff(self.s))))
        self.t = _fill(t, step)
        S, T = np.meshgrid(self.s, self.t, indexing="ij")
        self.nodes = port.point(S.ravel(), T.ravel())
        ns, nt = len(self.s), len(self.t)
        ii, jj = np.meshgrid(np.arange(ns - 1), np.arange(nt - 1), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        nid = lambda i, j: i * nt + j  # noqa: E731
        p, q, r, u = nid(ii, jj), nid(ii + 1, jj), nid(ii + 1, jj + 1), nid(ii, jj + 1)
        flip = (ii + jj) % 2 == 1
        t1 = np.where(flip[:, None], np.stack([p, q, u], 1), np.stack([p, q, r], 1))
        t2 = np.where(flip[:, None], np.stack([q, r, u], 1), np.stack([p, r, u], 1))
        self.tris = np.concatenate([t1, t2])
        on = np.zeros((ns, nt), bool)  # boundary nodes, shared with the rest
        on[[0, -1], :] = True
        on[:, [0, -1]] = True
        self.boundary = self.nodes[on.ravel()]


def _densify(coords, step, fixed, ports, tol, closed):
    """Points along a polyline: segments on a feed boundary use exactly the
    feed's nodes on them, all others are divided to <= step."""
    c = np.asarray(coords, float)[:, :2]
    pts = []
    for p, q in zip(c[:-1], c[1:]):
        d = q - p
        L = float(np.hypot(*d))
        if L < tol:
            continue
        pts.append(p)
        mid = 0.5 * (p + q)[None]
        if any(_on_feed_boundary(mid, pt, tol)[0] for pt in ports):
            if fixed.size:
                t = (fixed - p) @ d / L**2
                perp = np.abs((fixed[:, 0] - p[0]) * d[1] - (fixed[:, 1] - p[1]) * d[0]) / L
                on = (perp < tol) & (t * L > tol) & ((1 - t) * L > tol)
                pts.extend(fixed[on][np.argsort(t[on])])
            continue
        n = int(np.ceil(L / step - 1e-9))
        pts.extend(p + d * k / n for k in range(1, n))
    if not closed:
        pts.append(c[-1])
    return pts


def _segments(geom):
    """(start points, end points) of all outline segments of a (multi)polygon."""
    import shapely

    parts = shapely.get_parts(geom)
    c, ring = shapely.get_coordinates(shapely.get_rings(parts[shapely.get_type_id(parts) == 3]), return_index=True)
    k = np.nonzero(ring[1:] == ring[:-1])[0]
    k = k[np.any(c[k] != c[k + 1], 1)]
    return c[k], c[k + 1]


def _near(pts, a, b, d):
    """Points within d of any of the segments a-b."""
    import shapely

    hit = shapely.STRtree(shapely.linestrings(np.stack([a, b], 1))).query(shapely.points(pts), predicate="dwithin", distance=d)[0]
    return np.isin(np.arange(len(pts)), hit)


def _offset(geom, d):
    """geom.buffer(d) with mitred corners, checked: GEOS (seen with 3.13.1) now and then loses a copper piece or fills a
    clearance, in about 1 of 1000 random layouts (decision 56). Points just beyond the offset outline tell; then the strip
    along every outline segment is added or cut one by one, which gives the same shape but with round corners."""
    import shapely

    if geom.is_empty:
        return geom
    out = geom.buffer(d, join_style="mitre")
    a, b = _segments(geom)
    n = np.stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0]], 1)
    n *= 1.001 * abs(d) / np.hypot(*n.T)[:, None]
    p = np.concatenate([a + t * (b - a) + s * n for t in (0.1, 0.3, 0.5, 0.7, 0.9) for s in (1, -1)])
    p = p[~_near(p, a, b, 1.0005 * abs(d))]
    p = p[shapely.contains_xy(out, p[:, 0], p[:, 1]) != shapely.contains_xy(geom, p[:, 0], p[:, 1])]
    # near the new outline or a corner sharper than 80 degrees that is only the tip of a mitred corner
    if len(p) and not out.is_empty:
        p = p[~_near(p, *_segments(out), 0.5 * abs(d))]
    if len(p):
        first = np.r_[True, np.any(a[1:] != b[:-1], 1)]  # of each ring
        start = np.nonzero(first)[0]
        prev = np.arange(len(a)) - 1
        prev[start] = np.r_[start[1:], len(a)] - 1
        u = (b - a) / np.hypot(*(b - a).T)[:, None]
        sharp = a[np.sum(u * u[prev], 1) < -np.cos(np.radians(80))]
        if len(sharp):
            p = p[cKDTree(sharp).query(p)[0] > 6 * abs(d)]
    if not len(p):
        return out
    strips = shapely.union_all(shapely.buffer(shapely.linestrings(np.stack([a, b], 1)), abs(d), quad_segs=4))
    return geom.union(strips) if d > 0 else geom.difference(strips)


def _split_at_nodes(V, S, tol):
    """Segments S with every segment split at the vertices of V lying on it (within tol). A clearance that touches the middle of
    a board edge gives such a vertex; left in, rounding makes the segments cross and Triangle can crash."""
    import shapely

    tree = shapely.STRtree(shapely.linestrings(V[S]))
    v, s = tree.query(shapely.points(V), predicate="dwithin", distance=tol)
    on = (S[s, 0] != v) & (S[s, 1] != v) & np.isin(v, S)
    if not on.any():
        return S
    v, s = v[on], s[on]
    new = [np.delete(S, np.unique(s), 0)]
    for k in np.unique(s):
        a, b = S[k]
        m = v[s == k]
        m = m[np.argsort((V[m] - V[a]) @ (V[b] - V[a]))]
        c = np.r_[a, m, b]
        new.append(np.stack([c[:-1], c[1:]], 1))
    return np.unique(np.sort(np.concatenate(new), 1), axis=0)


def _faces(V, S, parts, tol, shift):
    """(one point inside, index into `parts`, or -1 for none) of every face enclosed by the segments of the graph V, S.

    parts : the areas (geometries or None) to mesh separately; a face belongs to the one that covers most of it. Vertices of
            the graph can lie up to `shift` from the outline of the parts, so only faces whose point is further away than
            that are decided by the point alone, the others by the areas."""
    import shapely

    lines = shapely.union_all(shapely.linestrings(V[S]))  # splits crossing segments, as Triangle does
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
    faces = faces[2 * shapely.area(faces) > 1e-6 * tol * shapely.length(faces)]
    pts = shapely.point_on_surface(faces)
    # it can lie on the outline (GEOS 3.13.1, round coordinates), where Triangle overlooks it: then the deepest point
    edge = shapely.distance(shapely.boundary(faces), pts) < 1e-3 * shapely.area(faces) / shapely.length(faces)
    for i in np.nonzero(edge)[0]:
        pts[i] = shapely.get_point(shapely.maximum_inscribed_circle(faces[i], 0.01 * faces[i].area / faces[i].length), 0)
    share = np.zeros((len(faces), len(parts)))
    for i, g in enumerate(parts):
        if g is None or g.is_empty:
            continue
        near = shapely.dwithin(g.boundary, pts, shift)
        share[~near, i] = shapely.intersects(g, pts[~near])
        share[near, i] = shapely.area(shapely.intersection(faces[near], g)) / shapely.area(faces[near])
    best = np.argmax(share, 1) if len(faces) else np.zeros(0, int)
    top = share[np.arange(len(faces)), best]
    return shapely.get_coordinates(pts).reshape(-1, 2), np.where(top > 1 - share.sum(1), best, -1)


def _fixed(x):
    """A positive number in plain decimal notation for Triangle's switches: Triangle reads only digits and '.', so
    exponent notation ('a1.125000e-08') ended the area switch at 1.125 and the rest became other switches -- the
    area bound never applied to SI-unit meshes (decision 37)."""
    s = f"{x:.20f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def _refine_to_size(out, size, amax, min_angle, rounds=6):
    """Refine a Triangle result until every triangle's area is below 0.5 size(centroid)^2 (and amax): Triangle's
    'r' + per-triangle area bounds, no Steiner points on segments (YY), so the edge band's nodes stay shared."""
    import triangle

    for _ in range(rounds):
        V, T = out["vertices"], out["triangles"]
        P = V[T]
        area = 0.5 * np.abs((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1])
                            - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1]))
        target = np.minimum(0.5 * np.asarray(size(P.mean(1)), float) ** 2, amax)
        if np.all(area <= 1.05 * target):
            break
        src = dict(vertices=V, triangles=T, triangle_max_area=target)
        if "segments" in out:
            src["segments"] = out["segments"]
        out = triangle.triangulate(src, f"rpq{min_angle:g}aYYQ")
    return out


def graded_size(fine, fine_cell, max_cell, slope=0.3):
    """Cell size field for `size=`: fine_cell [m] within / at the geometry `fine` (shapely, metres; e.g. the signal
    copper and port lines), growing by `slope` metres per metre of distance, capped at max_cell."""
    import shapely

    def f(pts):
        d = shapely.distance(shapely.points(pts), fine)
        return np.minimum(fine_cell + slope * d, max_cell)
    return f


WALL_POINTS = 16  # corners of the two polygons along the wall of a via that passes an antipad: two per filament of the barrel (decision 67)


SHORTS = 2  # copper with at most this many vias to ground: each of them carries its current
SHORT_LENGTH = 5.0  # and that reaches at least this far from the via, in drills: a line, not a pad


def find_shorts(layout):
    """Set `Via.auto_wall` of the vias that short a line or the end of a stub to ground (decision 116): their inductance shows
    directly in S, while that of a fence or of stitched copper is shared by many vias. Not for ports."""
    from shapely.geometry import Point

    todo = [v for v in layout.vias if v.wall is None]
    for v in layout.vias:
        v.auto_wall = False
    if not todo:
        return
    ports = {q["via"] for q in layout.internal_ports if q["kind"] == "via"}
    ground = {"gnd", *layout.planes}
    every = layout.all_vias()
    for name in {v.top for v in todo} | {v.bottom for v in todo}:
        if name in ground or name not in layout.layer_names():
            continue
        here = [v for v in every if name in (v.top, v.bottom) and (ground & {v.top, v.bottom, *v.connect})]
        if not here:
            continue
        for copper in _copper_pieces(layout, name, every):
            inside = [v for v in here if copper.distance(Point(v.xy)) < 0.5 * v.drill]
            if not 0 < len(inside) <= SHORTS:
                continue
            corners = np.asarray(copper.exterior.coords)
            for v in inside:
                if v.wall is None and not any(v is layout.vias[k] for k in ports):
                    v.auto_wall = bool(np.hypot(*(corners - v.xy).T).max() > SHORT_LENGTH * v.drill)


def _copper_pieces(layout, name, vias):
    """Connected pieces of the copper on one layer, with pads and feed lines but without the bridges under lumped components and gap
    ports."""
    import shapely
    from shapely.geometry import Point, Polygon, box

    bridges = {q.shape for q in layout.lumped}
    cu = [box(*r) for k, (r, n) in enumerate(zip(layout.rects, layout.rect_layers)) if n == name and ("rects", k) not in bridges]
    cu += [g for k, (g, n) in enumerate(zip(layout.polys, layout.poly_layers)) if n == name and ("polys", k) not in bridges]
    cu += [g for (g, _), p in zip(layout.resolved_pours(), layout.pours) if p.layer == name]
    cu += [Point(v.xy).buffer(v.pad / 2, quad_segs=8) for v in vias if name in v.pad_layers()]
    cu += [Polygon(p.corners()) for p in layout.ports if p.layer == name]
    u = shapely.union_all(cu).buffer(1e-7)
    return [p for p in getattr(u, "geoms", [u]) if not p.is_empty]


def _passes_opening(layout, v):
    """The via runs through an antipad or a meshed opening of a plane, or is to be resolved (`wall`): it needs the rings below."""
    from shapely.geometry import Point

    return v.resolved or v.has_antipad or any(lo == hi and lo not in v.connect and region.contains(Point(v.xy))
                                for lo, hi, region, *_ in getattr(layout, "apertures", []))


def _wall_rings(v, vias, copper):
    """Radii of the two polygons between which the current of a split barrel enters the copper; () where they do not fit. On a
    pad with little copper round the hole only the inner one: the edge of the pad is the other."""
    from shapely.geometry import Point

    a = 0.5 * v.drill
    if not _alone(v, vias):
        return ()
    if copper.contains(Point(v.xy).buffer(1.25 * a, quad_segs=16)):
        return 0.87 * a, 1.13 * a
    return (0.87 * a,) if copper.contains(Point(v.xy).buffer(0.97 * a, quad_segs=16)) else ()


def _alone(v, vias, clear=1.3):
    return not any(0 < np.hypot(w.xy[0] - v.xy[0], w.xy[1] - v.xy[1]) < clear * 0.5 * (v.drill + w.drill) for w in vias)


SQUARES = 1.25, 1.0  # half diagonals of the square a via is meshed as, in radii: the first with room for it (decision 107)


def _square(v, r):
    """Corners of the square, closed; the filaments of the barrel sit over the middles of its four quarters."""
    a = np.arange(5) * np.pi / 2
    return np.c_[v.xy[0] + 0.5 * v.drill * r * np.cos(a), v.xy[1] + 0.5 * v.drill * r * np.sin(a)]


def _square_size(v, vias, copper):
    """Half diagonal of the via's square in radii; 0: no room."""
    from shapely.geometry import Point

    return next((r for r in SQUARES if _alone(v, vias, r) and copper.contains(Point(v.xy).buffer(1.05 * r * v.drill / 2))), 0.0)


def _ring(v, r):
    t = np.arange(WALL_POINTS + 1) * 2 * np.pi / WALL_POINTS
    return np.c_[v.xy[0] + r * np.cos(t), v.xy[1] + r * np.sin(t)]


def triangulate_layout(layout, max_cell, edge_cell=None, min_angle=20.0, max_aspect=5.0, size=None):
    """(nodes, tris, tri_layer, layer_names, port_cuts) for Mesh.

    size : optional graded interior: a callable mapping points (n, 2) [m] to the largest cell size there [m]
           (capped by max_cell), e.g. `graded_size` -- fine near the signal copper, coarse in the far pour."""
    import shapely
    from shapely.geometry import Point, Polygon, box

    from . import mesher

    own = mesher.backend() == "own"
    if not own:
        import triangle

    if not 0 < min_angle <= 30:
        raise ValueError("min_angle must be in (0, 30] degrees (Triangle may not terminate above)")
    if max_aspect < 1:
        raise ValueError("max_aspect must be >= 1")
    e = edge_cell
    r_max = 1 / np.tan(np.radians(min_angle))
    s_edge = min(max_cell, max_aspect * e) if e else max_cell
    # Copper is snapped to a grid of `snap`: CAD details below it (near-
    # duplicate arc points, micron steps at joins) would force slivers on a
    # boundary that may not be refined. Geometric tests use tol >= the
    # snapping error (<= snap / sqrt 2); feed lines and region vertices
    # closer than d_merge are merged.
    lref = min(e or max_cell, s_edge)
    snap = 0.05 * lref
    x0, y0, x1, y1 = layout.bbox()
    tol = max(1e-9 * max(x1 - x0, y1 - y0), snap)
    d_merge = 0.15 * lref
    amax = 0.5 * max_cell**2
    names = layout.layer_names() or ["top"]
    vias = layout.all_vias()

    nodes, tris, tl, cuts = [], [], [], {}
    off = 0
    for li, name in enumerate(names):
        cu = [box(*r) for r, n in zip(layout.rects, layout.rect_layers) if n == name]
        u = layout._poly_union(name)
        if u is not None:
            cu.append(u)
        cu += [Point(v.xy).buffer(v.pad / 2, quad_segs=8) for v in vias if name in v.pad_layers()]
        copper = shapely.set_precision(shapely.union_all(cu).simplify(snap), snap)
        # keep the snapped coordinates but drop the precision model: with it,
        # every later operation runs on the snap grid (cut vertices off the
        # feed boundary; buffer(-snap) of an oblique strip returned empty)
        copper = shapely.set_precision(copper, 0)
        ports = [p for p in list(layout.ports) + list(getattr(layout, "lumped", [])) if p.layer == name]
        feeds_geom = shapely.union_all([Polygon(p.corners()) for p in ports]) if ports else None
        region = copper
        if feeds_geom is not None:
            # cut the feeds out of the snapped copper (cut vertices lie exactly on
            # the feed boundary), then drop slivers < 2 snap wide along the feeds
            region = copper.difference(feeds_geom)
            region = _offset(_offset(region, -snap), snap)
        polys = [p for p in getattr(region, "geoms", [region])
                 if p.geom_type == "Polygon" and p.area > tol * max_cell]
        reg = shapely.union_all(polys) if polys else None

        # edge band (between the copper edge and the line edge_cell inside)
        # and interior of the non-feed copper
        offset_lines, band, interior = [], None, reg
        wall = {k: r for k, v in enumerate(vias) if reg is not None and _passes_opening(layout, v) and (r := _wall_rings(v, vias, reg))}
        square = {k: _square_size(v, vias, reg) for k, v in enumerate(vias) if k not in wall} if reg is not None else {}
        if e and polys:
            inner = _offset(copper, -e)
            # the edge band of a small pad leaves the wall of the barrel free (decision 105)
            eaten = [Polygon(_ring(vias[k], r[-1])) for k, r in wall.items()]
            # and leaves room for the square of every other via
            eaten += [Polygon(_square(vias[k], r)) for k, r in square.items() if r]
            eaten = [q for q in eaten if not inner.contains(q)]
            if eaten:
                inner = shapely.union_all([inner.simplify(0.05 * e), *eaten])
            interior = reg.intersection(inner)
            band = reg.difference(inner)
            lines = inner.boundary.intersection(reg)
            if not eaten:
                lines = lines.simplify(0.05 * e)
            offset_lines = [np.asarray(ln.coords) for ln in getattr(lines, "geoms", [lines])
                            if ln.geom_type == "LineString" and ln.length > tol]

        # feed strips, with extra lines where region corners / offset lines meet them
        rv = [c for p in polys for r in [p.exterior, *p.interiors] for c in r.coords]
        rv += [c for ln in offset_lines for c in (ln[0], ln[-1])]
        rv = np.array(rv, float).reshape(-1, 2)
        feeds = []
        for p in ports:
            es, et = [], []
            if rv.size:
                hit = rv[_on_feed_boundary(rv, p, tol)]
                s, t = p.local(hit)
                side = np.abs(np.abs(t) - p.width / 2) < tol
                es = s[side & (s > tol) & (s < p.length - tol)]
                et = t[~side]
            f = _Feed(p, e, s_edge, max_cell, r_max, es, et, d_merge)
            feeds.append(f)
            cuts[p.name] = f.s
        fixed = np.concatenate([f.boundary for f in feeds]) if feeds else np.zeros((0, 2))
        ftree = cKDTree(fixed) if feeds else None

        def snap_to_feeds(c):
            """Move points lying on a feed boundary onto its nearest node."""
            c = np.array(c, float)[:, :2]
            if ftree is None:
                return c
            on = np.zeros(len(c), bool)
            for pt in ports:
                on |= _on_feed_boundary(c, pt, tol)
            if on.any():
                d, k = ftree.query(c[on])
                ok = d < 1.001 * d_merge  # same rule as _dedupe, whatever the rounding
                idx = np.nonzero(on)[0][ok]
                c[idx] = fixed[k[ok]]
            return c

        # PSLG of the non-feed copper
        P, S = [], []

        def add(pts, closed):
            n0 = len(P)
            P.extend(pts)
            k = np.arange(n0, len(P))
            S.extend(zip(k, np.roll(k, -1)) if closed else zip(k[:-1], k[1:]))

        for p in polys:
            for r in [p.exterior, *p.interiors]:
                add(_densify(snap_to_feeds(r.coords), s_edge, fixed, ports, tol, True), True)
        for ln in offset_lines:
            add(_densify(snap_to_feeds(ln), s_edge, fixed[:0], [], tol, False), False)
        for k, v in enumerate(vias):
            rings = wall.get(k, ())
            for r in rings:
                add(_ring(v, r), False)
            if square.get(k):  # four triangles in the hole, one per filament of the barrel
                q = _square(v, square[k])
                add(q, False)
                for p in q[:4]:
                    add(np.array([v.xy, p]), False)

        lay_nodes, lay_tris = [], []
        if P:
            P = np.asarray(P, float)
            grp = _merge(P, tol)  # merge coincident input points
            uniq, inv = np.unique(grp, return_inverse=True)
            S = np.unique(np.sort(inv[np.asarray(S)], 1), axis=0)
            S = S[S[:, 0] != S[:, 1]]
            V = P[uniq]
            # pass 1: edge band from its points only (anisotropic, no refinement);
            # pass 2: interior, refined to min_angle. No Steiner points on any
            # segment (YY), so both passes and the feeds share their nodes.
            # Triangle fills everything the segments enclose, so every face that does
            # not belong to the pass gets a hole point. The faces are those of the
            # segments themselves: a clearance can also be shut in by several copper
            # pieces that touch in points only (decision 56).
            S = _split_at_nodes(V, S, 0.01 * tol)
            parts = [band, interior]
            fp, part = _faces(V, S, parts, tol, tol + d_merge)
            for i, opts in enumerate(["pYYQ", f"pq{min_angle:g}a{_fixed(amax)}YYQ"]):
                keep = parts[i]
                if keep is None or keep.is_empty or not np.any(part == i):
                    continue
                hp = fp[part != i]
                pslg = dict(vertices=V, segments=S)
                if len(hp):
                    pslg["holes"] = hp
                if own:
                    area = amax if size is None else (lambda c: np.minimum(0.5 * np.asarray(size(c), float) ** 2, amax))
                    out = mesher.triangulate(pslg, min_angle, area) if keep is interior else mesher.triangulate(pslg)
                else:
                    out = triangle.triangulate(pslg, opts)
                    if size is not None and keep is interior and "triangles" in out and len(out["triangles"]):
                        out = _refine_to_size(out, size, amax, min_angle)
                if "triangles" in out and len(out["triangles"]):
                    lay_nodes.append(out["vertices"])
                    lay_tris.append(out["triangles"] + sum(len(n) for n in lay_nodes[:-1]))
        base = sum(len(n) for n in lay_nodes)
        for f in feeds:
            lay_nodes.append(f.nodes)
            lay_tris.append(f.tris + base)
            base += len(f.nodes)
        if not lay_nodes:
            continue
        N = np.concatenate(lay_nodes)
        T = np.concatenate(lay_tris)
        grp = _merge(N, tol)
        uniq, inv = np.unique(grp, return_inverse=True)
        N, T = N[uniq], inv[T]
        T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
        _check_conforming(N, T, copper if feeds_geom is None else copper.union(feeds_geom), tol, name)
        nodes.append(N)
        tris.append(T + off)
        tl.append(np.full(len(T), li))
        off += len(N)
    if not nodes:  # no copper at all (e.g. only plane openings and vias, decision 91)
        return np.zeros((0, 2)), np.zeros((0, 3), int), np.zeros(0, int), [], cuts
    return (np.concatenate(nodes), np.concatenate(tris), np.concatenate(tl), names, cuts)


def _merge(P, tol):
    """Index of the representative (smallest index) of each point's
    cluster of points closer than tol."""
    grp = np.arange(len(P))
    for i, j in sorted(cKDTree(P).query_pairs(tol)):
        a, b = grp[i], grp[j]
        while grp[a] != a:
            a = grp[a]
        while grp[b] != b:
            b = grp[b]
        grp[max(a, b)] = min(a, b)
    for i in range(len(P)):  # flatten
        r = i
        while grp[r] != r:
            r = grp[r]
        grp[i] = r
    return grp


def _check_conforming(N, T, copper, tol, name):
    """Free edges (one triangle) must lie on the copper boundary, and no
    edge may be shared by more than two triangles (overlapping passes); no
    triangle may lie outside the copper (a filled clearance) and no copper
    piece may be missing."""
    import shapely

    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    if np.any(cnt > 2):
        x, y = N[u[cnt > 2][0]].mean(0) * 1e3
        raise ValueError(f"layer {name}: overlapping triangles near ({x:.4g}, {y:.4g}) mm")
    cen = N[T].mean(1)
    a, b = _segments(copper)
    out = ~shapely.contains_xy(copper, cen[:, 0], cen[:, 1])
    out[out] = ~_near(cen[out], a, b, 10 * tol)
    if np.any(out):
        x, y = cen[np.argmax(out)] * 1e3
        raise ValueError(f"layer {name}: triangles outside the copper near ({x:.4g}, {y:.4g}) mm")
    # every copper piece must be meshed (free edges alone do not show a piece left out)
    u1, u2 = N[T[:, 1]] - N[T[:, 0]], N[T[:, 2]] - N[T[:, 0]]
    pieces = shapely.get_parts(copper)
    pieces = pieces[shapely.area(pieces) > 5 * tol * shapely.length(pieces)]  # wider than 10 tol
    t, k = shapely.STRtree(pieces).query(shapely.points(cen), predicate="intersects")
    got = np.bincount(k, 0.5 * np.abs(u1[t, 0] * u2[t, 1] - u1[t, 1] * u2[t, 0]), len(pieces))
    if np.any(got < 0.5 * shapely.area(pieces)):
        x, y = shapely.get_coordinates(pieces[np.argmax(got < 0.5 * shapely.area(pieces))].representative_point())[0] * 1e3
        raise ValueError(f"layer {name}: copper left out near ({x:.4g}, {y:.4g}) mm")
    free = u[cnt == 1]
    mid = N[free].mean(1)
    inside = shapely.contains_xy(copper, mid[:, 0], mid[:, 1])
    inside[inside] = ~_near(mid[inside], a, b, 10 * tol)
    if np.any(inside):
        x, y = mid[np.argmax(inside)] * 1e3
        raise ValueError(f"layer {name}: non-conforming triangulation (hanging node near "
                         f"({x:.4g}, {y:.4g}) mm)")
