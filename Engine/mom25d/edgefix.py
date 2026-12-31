"""Edge correction (decision 68): the outline of the meshed copper is moved outwards by a fixed fraction of its edge cells.

The surface charge and the current along an edge grow like 1 / sqrt(distance). Basis functions that are constant across a cell cannot follow that:
capacitances come out too low and inductances too high by the same factor (the propagation constant is right, the line impedance too high), and the
error falls only linearly with the edge cell. To first order in the cell it is the same as copper that is too narrow by EDGE_GROWTH x (edge cell)
at every edge, whatever the shape. A 2-D static solution with constant charge cells gives 0.117-0.14 for single strips, coupled strips and coplanar
grounds with two or more cells across, edge cells from 1/20 to 1/2 of the width and gaps down to half an edge cell; for a strip of one cell half the
cell counts. The triangles of the solver do slightly better: the factor that makes Z0 exact is 0.10-0.13 for most lines.
Thick metal of thickness t (Layout.add_thickness(t=)): the side walls carry no charge, which is worth another 0.10-0.12 x t per edge."""

import numpy as np

EDGE_GROWTH = 0.11  # also the default of Layout.mesh(edge_growth=)
CONCAVE = 3.0  # inner corners (bends, tees, steps) move this many times further than the mitre of their edges


def _run_lengths(a, b, n, L, N):
    """Length of the straight piece of outline that each edge a -> b (normal n, length L) belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(a)
    ins, outs = np.full(N, -1), np.full(N, -1)
    ins[b], outs[a] = np.arange(m), np.arange(m)
    k = np.nonzero((ins >= 0) & (outs >= 0))[0]
    k = k[np.sum(n[ins[k]] * n[outs[k]], 1) > 0.98]
    _, run = connected_components(coo_matrix((np.ones(len(k)), (ins[k], outs[k])), shape=(m, m)), directed=False)
    return np.bincount(run, L)[run]


def grow_edges(nodes, tris, tri_layer, layout=None, tol=0.0, factor=None):
    """Nodes with every copper edge moved outwards by `factor` (default EDGE_GROWTH) x the height of its edge cells.

    Not moved: nodes on a box wall away from it (they slide along it), nodes of a feed or bridge along it (its cuts stay
    straight; the open end of a feed does move), nodes where copper pieces touch in a point. Where other copper is near, by
    at most a quarter of the gap. tol: distance that counts as "on" a wall or feed line."""
    import shapely

    factor = EDGE_GROWTH if factor is None else factor
    nodes, tris = np.array(nodes, float), np.asarray(tris, int)
    if not factor or not len(tris):
        return nodes
    v = nodes[tris]
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    ccw = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] > 0
    T = np.where(ccw[:, None], tris, tris[:, [0, 2, 1]])
    a, b, c = np.concatenate([T, T[:, [1, 2, 0]], T[:, [2, 0, 1]]]).T  # edge a -> b, copper on its left, c opposite
    _, inv, cnt = np.unique(np.sort(np.stack([a, b], 1), 1), axis=0, return_inverse=True, return_counts=True)
    rim = cnt[inv.ravel()] == 1
    t = np.tile(np.arange(len(T)), 3)[rim]
    a, b, c = a[rim], b[rim], c[rim]
    d = nodes[b] - nodes[a]
    L = np.hypot(*d.T)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / L[:, None]  # outward normal
    h = np.abs(np.einsum("ij,ij->i", nodes[c] - nodes[a], n))
    on_rim = np.zeros(len(nodes), bool)
    on_rim[a] = True
    one_cell = on_rim[c] & (np.bincount(t, minlength=len(T))[t] == 1)  # copper one cell wide here
    # no more than the length of the straight edge itself: the end of a line one long cell wide needs 0.11 x its width, not x the cell
    h = np.minimum(h, _run_lengths(a, b, n, L, len(nodes)))
    names = [] if layout is None else (layout.layer_names() or ["top"])
    wall = getattr(layout, "thick_t", {})  # thick metal: the side walls that the two sheets leave out
    extra = np.array([wall.get(q, 0.0) for q in names])[np.asarray(tri_layer, int)[t]] if wall else 0.0
    g = factor * (np.where(one_cell, 0.5, 1.0) * h + extra)

    # node displacement: mitre of the two edges at the node, the growth averaged over them by length
    N = len(nodes)
    deg = np.bincount(a, minlength=N) + np.bincount(b, minlength=N)
    ins, outs = np.full(N, -1), np.full(N, -1)
    ins[b], outs[a] = np.arange(len(a)), np.arange(len(a))
    k = np.nonzero((deg == 2) & (ins >= 0) & (outs >= 0))[0]
    n1, n2 = n[ins[k]], n[outs[k]]
    straight = np.sum(n1 * n2, 1) > 0.98  # same edge of the copper: one common value
    gm = (g[ins[k]] * L[ins[k]] + g[outs[k]] * L[outs[k]]) / (L[ins[k]] + L[outs[k]])
    g1, g2 = np.where(straight, gm, g[ins[k]]), np.where(straight, gm, g[outs[k]])
    # u with u.n1 = g1, u.n2 = g2; nearly parallel edges: along the mean normal
    det = n1[:, 0] * n2[:, 1] - n1[:, 1] * n2[:, 0]
    mean = n1 + n2
    mean /= np.maximum(np.hypot(*mean.T), 1e-9)[:, None]
    u = mean * gm[:, None]
    q = np.abs(det) > 0.2
    u[q] = np.stack([g1[q] * n2[q, 1] - g2[q] * n1[q, 1], g2[q] * n1[q, 0] - g1[q] * n2[q, 0]], 1) / det[q, None]
    size = np.hypot(*u.T)
    top = 2 * np.maximum(g1, g2)
    u *= (np.minimum(size, top) / np.maximum(size, 1e-300))[:, None]
    turn = 1.0 - np.sum(n1 * n2, 1)  # 1 - cos(turning angle): 1 at a right angle
    u *= np.where((det < -0.2), 1.0 + (CONCAVE - 1.0) * np.minimum(turn, 1.0), 1.0)[:, None]

    # other copper of the layer in the way: at most a quarter of the gap
    size = np.hypot(*u.T)
    lay = np.zeros(N, int)
    lay[tris.ravel()] = np.repeat(np.asarray(tri_layer, int), 3)
    m = size > 0
    for li in np.unique(lay[k]):
        E = np.nonzero(lay[a] == li)[0]
        S = shapely.linestrings(np.stack([nodes[a[E]], nodes[b[E]]], 1))
        w = np.nonzero(m & (lay[k] == li))[0]
        if not len(w):
            continue
        P = nodes[k[w]]
        ray = shapely.linestrings(np.stack([P + 1e-3 * u[w], P + 4 * u[w]], 1))
        i, j = shapely.STRtree(S).query(ray, predicate="intersects")
        if len(i):
            r = np.full(len(w), np.inf)
            np.minimum.at(r, i, shapely.distance(shapely.points(P[i]), shapely.intersection(ray[i], S[j])))
            u[w] *= np.minimum(1.0, 0.25 * r / size[w])[:, None]

    for (x, y), r in getattr(layout, "barrel_rims", []):  # the wall of a via goes on above and below: no edge there
        u[np.hypot(nodes[k, 0] - x, nodes[k, 1] - y) < 1.01 * r] = 0.0
    if layout is not None:
        for p in list(layout.ports) + list(getattr(layout, "lumped", [])):
            s, w = p.local(nodes[k])
            on = (s > -tol) & (s < p.length + tol) & (np.abs(w) < p.width / 2 + tol) & (lay[k] == names.index(p.layer))
            if p in layout.ports:
                on &= s < p.length - tol
            u[on] -= (u[on] @ p.u)[:, None] * p.u
        if getattr(layout, "box", None) is not None:
            for ax, w in ((0, layout.box[0]), (1, layout.box[1]), (0, layout.box[2]), (1, layout.box[3])):
                gap = np.abs(nodes[k, ax] - w)
                u[:, ax] = np.where(gap <= max(tol, 1e-9), 0.0, np.clip(u[:, ax], -0.25 * gap, 0.25 * gap))
    nodes[k] += u
    return nodes
