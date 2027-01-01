"""Mesh of a `Structure`: a `mom25d.Mesh` whose vias may stand anywhere in a cell."""

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from ..mesh import Mesh


class ChipMesh(Mesh):
    """`Mesh` in which the current of a via enters every level with its centre on the via axis.

    `Mesh` spreads it evenly over the triangles in the hole or over the one that contains the axis. The centre of these
    triangles may be half a cell beside the axis, and elsewhere on the next level. Between two such points the current
    would jump without any inductance. That is harmless for a via with a meshed pad of its own, but the barrels that
    join the sheets of a metal have none, and they would short-circuit part of the conductor. Here the current is spread
    over neighbouring triangles as well.

    via_share : per via {level: share of the current of each triangle in via_attach}, sum 1
    """

    def _vias(self, vias, whole=None):
        self.vias = list(vias)
        before = getattr(self, "via_share", None)  # of the whole barrels, if split_barrels calls
        if whole is None:
            self.whole_vias = self.vias
        attach, shares = [], []
        for k, via in enumerate(self.vias):
            att, share = {}, {}
            for number, name in enumerate(self.layer_names):
                tris, part = self.attach(via, number)
                if tris.size:
                    att[name], share[name] = tris, part
            if whole is not None and att.keys() != whole[k].keys():
                # a filament beside the copper of a level: like the whole barrel, on all levels to stay on one axis
                att, share = whole[k], before[self.barrels[k][0]]
            missing = [name for name in via.pad_layers() if name in self.layer_names and name not in att]
            if missing:
                x, y = via.xy
                raise ValueError(f"via at ({x * 1e3:.4g}, {y * 1e3:.4g}) mm: no meshed copper on layer {missing[0]}")
            attach.append(att)
            shares.append(share)
        self.via_attach, self.via_share = attach, shares
        self.assign_levels(self.layer_names + self.planes)

    def attach(self, via, level):
        """(triangles, shares): where the current of a via enters metal level number `level`."""
        near = self._triangles_near(*via.xy, via.drill / 2)
        near = near[self.tri_layer[near] == level]
        distance = np.linalg.norm(self.centroid[near] - via.xy, axis=1)
        tris = near[distance < via.drill / 2]
        axis = near[self._contain(near, via.xy)]
        if not tris.size:
            tris = axis
        elif axis.size:
            tris = self._connected(tris, axis)
        if not tris.size:
            return tris, np.zeros(0)
        best = None
        for _ in range(6):  # rings of neighbours are added until the centre can be reached
            share, miss = _centred_shares(self.centroid[tris], self.area[tris], np.array(via.xy, float))
            if best is None or miss < 0.98 * best[2]:
                best = tris, share, miss
            if miss < 1e-3 * np.sqrt(self.area[tris].mean()):
                break
            beside = self._neighbours()[tris]
            tris = np.unique(np.r_[tris, beside[beside >= 0]])
        tris, share, _ = best
        keep = share > 1e-6
        return tris[keep], share[keep] / share[keep].sum()

    def _connected(self, tris, start):
        """Those of the triangles that are joined to the triangles `start`: a barrel next to a narrow gap must not take
        in the neighbouring conductor."""
        reached = np.intersect1d(start, tris)
        if not reached.size:
            reached = start
        while True:
            beside = self._neighbours()[reached]
            more = np.union1d(reached, np.intersect1d(beside[beside >= 0], tris))
            if more.size == reached.size:
                return more
            reached = more

    def _contain(self, tris, point):
        """True for those of the triangles that contain the point."""
        side = self.verts[tris] - np.asarray(point)
        nxt = np.roll(side, -1, axis=1)
        return np.all(side[..., 0] * nxt[..., 1] - side[..., 1] * nxt[..., 0] >= -1e-18, axis=1)

    def _triangles_near(self, x, y, radius):
        """Sorted numbers of all triangles that contain (x, y) or have their centroid within `radius` of it, and of
        others close by. Spares the search through the whole mesh for every via."""
        if getattr(self, "_near", None) is None:
            reach = np.linalg.norm(self.verts - self.centroid[:, None], axis=2).max(initial=0.0)
            self._near = cKDTree(self.centroid), 1.01 * reach
        tree, reach = self._near
        return np.array(sorted(tree.query_ball_point((x, y), max(reach, radius))), int)

    def _neighbours(self):
        """(Nt, 3) triangle across each edge, -1 at the rim. Other conductors are never reached."""
        if getattr(self, "_across", None) is None:
            ends = np.sort(self.tris[:, [[1, 2], [2, 0], [0, 1]]], axis=-1).reshape(-1, 2)
            key = ends[:, 0] * (len(self.nodes) + 1) + ends[:, 1]
            order = np.argsort(key, kind="stable")
            first = np.nonzero(key[order][1:] == key[order][:-1])[0]
            across = -np.ones(key.size, int)
            across[order[first]], across[order[first + 1]] = order[first + 1] // 3, order[first] // 3
            self._across = across.reshape(-1, 3)
        return self._across


def _centred_shares(centre, area, point):
    """Shares >= 0 (sum 1) of triangles whose common centre is `point`, as even per area as possible, and the distance
    of the centre reached from the point."""
    size = np.sqrt(area.mean())
    A = np.vstack([np.ones(len(area)), (centre - point).T / size, 1e-3 * np.diag(np.sqrt(area.mean() / area))])
    share, _ = nnls(A, np.r_[1.0, np.zeros(len(area) + 2)])
    share /= share.sum()
    return share, float(np.hypot(*(share @ centre - point)))
