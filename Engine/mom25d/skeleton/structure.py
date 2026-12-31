"""Chip structures: metals of finite thickness, via fields and ports between metals, turned into one mesh.

    um, GHz = 1e-6, 1e9
    chip = Structure([Slab(280 * um, 11.9, sigma=2.0), Slab(15 * um, 4.1)])
    chip.add_metal("M1", z=281 * um, t=0.5 * um, sigma=2.3e7, ground=True)
    chip.add_metal("TOP", z=289 * um, t=3 * um, sigma=3.0e7, sheets=4)
    chip.add_polygon("M1", shapely.box(-50 * um, -50 * um, 250 * um, 50 * um))
    chip.add_polygon("TOP", shapely.box(0, -5 * um, 200 * um, 5 * um))
    chip.add_port("P1", "TOP", "M1", line=((0, -5 * um), (0, 5 * um)))
    chip.add_port("P2", "TOP", "M1", line=((200 * um, -5 * um), (200 * um, 5 * um)))
    result = chip.sweep(np.linspace(1, 200, 200) * GHz)
    result.write_touchstone("line.s2p")

Thick metal. The metals of a chip are about as thick as the gaps between
them are wide, so that one sheet per conductor is not enough: current crowds
at the faces and corners, and the side walls carry charge. A conductor is
therefore represented by several sheets at different heights:

* The metal is cut into laminae, thinner towards its faces. Each becomes one
  sheet with the surface impedance of its own thickness. The outer sheets lie
  on the faces of the metal, where the charge is.
* The side wall is open between the sheets and the field leaks in, so that
  the stack acts narrower than the solid metal. A row of parallel plate edges
  with spacing d acts like a wall set back by d ln 2 / pi (conformal
  mapping). Every sheet is wider than the metal by that much, and its lamina
  is taken thinner by the same ratio, which keeps the cross-section and the
  resistance at low frequencies.
* The sheets carry copies of one mesh, hence their cells lie exactly above
  each other, and thin vertical barrels about every 5 um join them.

Via fields. A field of many small vias becomes a few wide barrels with the
resistance of all its vias. Ports are rows of barrels as well: each has a gap
at the lower metal, all gaps of a port have the same voltage. For the barrels
the metal is extended a little beyond the port line. If another conductor lies
close in front of the line, the barrels move inwards instead.

The default sizes (cells, barrels, joints) fit chips with metals of some
0.3 um to 4 um. For circuit boards mesh the layout with `Layout.mesh` and give
the mesh to `SkeletonSolver`.
"""

import warnings
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from ..constants import EPS0, MU0
from ..layered import Dielectric, Stackup
from ..mesh import Layout, Via
from ..solver import Solver
from .chipmesh import ChipMesh
from .ladders import parts
from .quadmesh import hole_points, pair_triangles, quad_mesh, triangle_sides, triangulate
from .solver import PortSource, SkeletonSolver

UM = 1e-6

SETBACK = np.log(2) / np.pi  # side wall of a stack of sheets: set back by this fraction of their spacing
SAME_HEIGHT = 2e-9  # [m] layer boundaries closer than this are one

# all in um
SMALLEST_GAP = 0.1  # smaller gaps within one metal are closed
PORT_PITCH = 1.8  # distance of the barrels of a port
PORT_DRILL = 2.0  # their largest diameter
PORT_MARGIN = 0.15  # metal that is added at a port line beyond the barrels
PORT_ROOM = 4.0  # with a conductor in front of the port line nearer than this times the extension, no metal is added
FIELD_GAP = 1.6  # vias closer than this belong to one field
FIELD_PITCH = 4.5, 7.0  # distance of the barrels of a via field, small and large fields
LARGE_FIELD = 14.0  # side length from which on a field is large
FIELD_DRILL = 3.6  # largest barrel diameter in a via field
JOINT_DRILL = 1.0  # diameter of the joints between the sheets of a metal
THIN = 0.2  # a single sheet is good for metal up to this thickness, in units of the gap to the metal below
JOINT_CLEARANCE = 5.0  # a barrel belongs to a metal if it is closer than this to one of its cells
FILM_GAP = 0.5  # metals closer than this share one mesh where they lie on top of each other; 0: never
FILM_ON_LINE = 0.03  # a node of a neighbouring mesh lies on the outline of the shared part within this
FILM_DUST = 0.01  # parts narrower than twice this are dropped when metals are cut along each other


def _require(what, **numbers):
    """ValueError for numbers that are not positive."""
    for name, value in numbers.items():
        if not value > 0:
            raise ValueError(f"{what}: {name} = {value} must be positive")


@dataclass(frozen=True)
class Slab:
    """A dielectric layer: thickness [m], relative permittivity, loss tangent and conductivity [S/m]."""

    t: float
    eps_r: float
    tand: float = 0.0
    sigma: float = 0.0

    def __post_init__(self):
        _require("a dielectric layer", t=self.t, eps_r=self.eps_r)

    def at(self, freq, t):
        """The same material as a layer of thickness t at one frequency."""
        tand = self.tand + self.sigma / (2 * np.pi * freq * EPS0 * self.eps_r)
        return Dielectric(t, self.eps_r, tand)


@dataclass
class Metal:
    """A conductor of finite thickness, see `Structure.add_metal`."""

    name: str
    z: float
    t: float
    sigma: float
    sheets: int
    ground: bool
    polygons: list = field(default_factory=list)

    def _faces(self):
        """Heights of the lamina boundaries above the lower face."""
        return (1 - np.cos(np.pi * np.arange(self.sheets + 1) / self.sheets)) / 2 * self.t

    @property
    def thicknesses(self):
        """Thickness of the lamina that each sheet stands for."""
        return np.diff(self._faces())

    @property
    def heights(self):
        """Heights of the sheets above the bottom of the stack; a single sheet lies on the upper face."""
        if self.sheets == 1:
            return np.array([self.z + self.t])
        faces = self._faces()
        middle = (faces[1:] + faces[:-1]) / 2
        return self.z + (middle - middle[0]) / (middle[-1] - middle[0]) * self.t

    @property
    def widening(self):
        """How far the outline of each sheet lies outside that of the metal: SETBACK times its mean distance to the
        neighbours."""
        if self.sheets == 1:
            return np.zeros(1)
        gap = np.diff(self.heights)
        return SETBACK * np.r_[gap[0], (gap[1:] + gap[:-1]) / 2, gap[-1]]

    @property
    def levels(self):
        """Names of the sheets as metal levels, from bottom to top."""
        return [self.name] if self.sheets == 1 else [f"{self.name}.{k}" for k in range(self.sheets)]


class _ViaLayer(NamedTuple):
    """Vias between two metals."""

    lower: str  # or "gnd"
    upper: str
    sigma: float
    polygons: list


class _Port(NamedTuple):
    name: str
    plus: str
    minus: str
    line: np.ndarray  # (2, 2) um, on the plus metal
    minus_line: np.ndarray  # None, or the line on the minus metal
    z_ref: float


class _Barrel(NamedTuple):
    """Vertical connection from the upper sheet of the metal `upper` down to the metal `lower` (the same one: a barrel
    through its sheets). It ends on the lowest sheet of `lower`, or on the upper sheet if it has the gap of a port."""

    x: float  # um
    y: float
    drill: float
    upper: str
    lower: str
    gap: bool = False


def slab_impedance(freq, sigma, t):
    """Surface impedance [ohm] of a conductor of thickness t with the field on one side: 1 / (sigma t) at low frequency,
    (1 + j) / (sigma skin depth) at high frequency."""
    if np.isinf(sigma):
        return 0j
    k = np.sqrt(2j * np.pi * freq * MU0 * sigma)
    return k / sigma / np.tanh(k * t)


def _cross(a, b):
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _area(nodes, tris):
    v = nodes[tris]
    return abs(_cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])).sum() / 2


def _polygons(shape):
    """The polygons of a shape; lines and points, which intersections can leave behind, are dropped."""
    return [part for part in getattr(shape, "geoms", [shape]) if part.area > 0]


def _n_holes(shape):
    return sum(len(polygon.interiors) for polygon in _polygons(shape))


def _clean(polygons):
    """Union without gaps below SMALLEST_GAP and without needless corners (um)."""
    joined = unary_union([p.buffer(0) for p in polygons])
    half = SMALLEST_GAP / 2
    return joined.buffer(half, join_style=2).buffer(-half, join_style=2).simplify(0.02)


def _outward(nodes, tris):
    """Shift of every node for an outline that moves outwards by 1: along the mitre at the outline, zero inside."""
    v = nodes[tris]
    ccw = _cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]) > 0
    tris = np.where(ccw[:, None], tris, tris[:, [0, 2, 1]])
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = edges.min(1) * len(nodes) + edges.max(1)
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    outline = edges[first[count == 1]]  # edges of one triangle only, the metal is on their left
    along = nodes[outline[:, 1]] - nodes[outline[:, 0]]
    normal = np.c_[along[:, 1], -along[:, 0]] / np.hypot(*along.T)[:, None]
    leaving, arriving = np.zeros_like(nodes), np.zeros_like(nodes)
    leaving[outline[:, 0]] = normal
    arriving[outline[:, 1]] = normal
    simple = np.bincount(outline.ravel(), minlength=len(nodes)) == 2  # not where two corners touch
    shift = np.zeros_like(nodes)
    # the mitre is limited at sharp corners
    stretch = np.maximum(1 + (leaving[simple] * arriving[simple]).sum(1), 0.35)
    shift[simple] = (leaving[simple] + arriving[simple]) / stretch[:, None]
    return shift


def _cell_centres(nodes, tris, cell):
    v = nodes[tris]
    area = abs(_cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
    centroid = v.mean(1)
    return np.c_[np.bincount(cell, area * centroid[:, 0]), np.bincount(cell, area * centroid[:, 1])] \
        / np.bincount(cell, area)[:, None]


def _joint_places(centres, taken, spacing):
    """Cell centres for the joints between the sheets of a metal: one after the other where the next joint or barrel is
    farthest away, until every cell has one within `spacing`."""
    places = []
    distance = np.full(len(centres), 1e9)
    for xy in taken:
        d = np.hypot(*(centres - xy).T)
        if d.min() < JOINT_CLEARANCE:
            distance = np.minimum(distance, d)
    while distance.max() >= spacing:
        k = int(np.argmax(distance))
        places.append(centres[k])
        distance = np.minimum(distance, np.hypot(*(centres - centres[k]).T))
    return places


def _open_sides(xy, tri):
    """Sides of one triangle only: the outline of a mesh."""
    sides, count = np.unique(triangle_sides(tri), axis=0, return_counts=True)
    return sides[count == 1]


def _without_dust(shape):
    """A shape without parts narrower than 2 FILM_DUST, which cuts along another metal leave behind."""
    opened = shape.buffer(-FILM_DUST, join_style=2).buffer(FILM_DUST, join_style=2)
    return unary_union(parts(opened.intersection(shape)))


def _shared_mesh(piece, borders, cell):
    """Mesh of a part that two metals share, with the nodes that the meshes beside it have on its outline.

    piece   : shapely polygon in um
    borders : (n, 2, 2) sides of the neighbouring meshes that lie on the outline of the piece. They become sides of
              this mesh as they are; the rest of the outline, which has no mesh beside it, is divided anew.
    Returns nodes, triangles and the cell number of every triangle.
    """
    def key(xy):
        return round(float(xy[0]), 5), round(float(xy[1]), 5)

    points, number, segments = [], {}, []

    def node(xy):
        if key(xy) not in number:
            number[key(xy)] = len(points)
            points.append(np.asarray(xy, float))
        return number[key(xy)]

    free = piece.boundary
    if len(borders):
        segments += [(node(a), node(b)) for a, b in borders]
        free = free.difference(shapely.union_all(shapely.linestrings(borders)).buffer(FILM_ON_LINE))
    taken = np.array(points).reshape(-1, 2)
    for line in shapely.get_parts(shapely.line_merge(free)):
        if line.is_empty or (line.length < 4 * FILM_ON_LINE and not line.is_ring):
            continue  # what the neighbours' sides miss of the outline by rounding
        corners = np.array(line.coords)[:, :2]
        if len(taken) and not line.is_ring:
            for end in (0, -1):  # the free part begins at a node of a neighbour
                distance = np.hypot(*(taken - corners[end]).T)
                if distance.min() < 3 * FILM_ON_LINE:
                    corners[end] = taken[distance.argmin()]
        for a, b in zip(corners, corners[1:]):
            n = max(1, int(np.ceil(np.hypot(*(b - a)) / cell)))
            chain = [a + (b - a) * k / n for k in range(n)] + [b]
            segments += [(node(p), node(q)) for p, q in zip(chain, chain[1:]) if key(p) != key(q)]
    segments = np.array(segments)
    if (np.bincount(segments.ravel()) % 2).any():
        raise ValueError("the outline of the shared part is not closed")
    x0, y0, x1, y1 = piece.bounds
    nx, ny = max(1, round((x1 - x0) / cell)), max(1, round((y1 - y0) / cell))
    x, y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx, y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny)
    grid = np.c_[x.ravel(), y.ravel()]
    grid = grid[shapely.contains_xy(piece.buffer(-0.4 * cell), *grid.T)]
    holes = hole_points([np.array(ring.coords)[:-1, :2] for ring in piece.interiors])
    xy, tri, lines = triangulate(np.array(points), segments, holes, grid)
    return xy, tri, pair_triangles(xy, tri, lines)


def _mesh_fault(shape, xy, tri):
    """Reason why a joined mesh does not fit its metal, an empty string if it does."""
    v = xy[tri]
    area = abs(_cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])) / 2
    if abs(area.sum() - shape.area) > max(1e-3 * shape.area, 5e-3 * shape.length):
        return f"it covers {area.sum():.6g} um^2 instead of {shape.area:.6g} um^2"
    if area.min() < 1e-7:
        return "a triangle has no area"
    sides, count = np.unique(triangle_sides(tri), axis=0, return_counts=True)
    if count.max() > 2:
        return "more than two triangles share a side"
    inside = shapely.distance(shapely.points(xy[sides[count == 1]].mean(1)), shape.boundary).max()
    if inside > 0.05:
        return f"it has an open side {inside:.3g} um inside the metal"
    return ""


def _join_meshes(meshes):
    """One mesh of several that have nodes at the same places on their common outlines."""
    nodes, tris, cells, number = [], [], [], {}
    n_cells = 0
    for xy, tri, cell in meshes:
        own = np.empty(len(xy), np.int64)
        for k, place in enumerate(xy):
            name = (round(float(place[0]), 5), round(float(place[1]), 5))
            if name not in number:
                number[name] = len(nodes)
                nodes.append(place)
            own[k] = number[name]
        tris.append(own[tri])
        cells.append(cell + n_cells)
        n_cells += cell.max() + 1
    return np.array(nodes), np.concatenate(tris), np.concatenate(cells)


class Structure:
    """Layered dielectrics with metals of finite thickness.

    slabs  : [Slab, ...] from bottom to top. Heights are measured from the lower face of the first one.
    bottom : "air" (open, the ground is one of the metals) or "gnd" (ideal ground plane at height 0, which ports and via
             layers can name as "gnd")

    All lengths are in metres. Add metals, via layers, polygons and ports, then call `sweep`, or `mesh` and `solver`.
    """

    def __init__(self, slabs, bottom="air"):
        self.slabs = list(slabs)
        self.bottom = bottom
        self.metals = {}
        self.via_layers = {}
        self.ports = []

    def add_metal(self, name, z, t, sigma, sheets=None, ground=False):
        """A metal with its lower face at height z, thickness t and conductivity sigma [S/m] (np.inf: ideal).

        sheets : number of sheets that represent the metal, default 2, or 1 for a ground plane. 4 are better for metal
                 of 2 um to 3 um with gaps of about the same size. A single sheet lies on the upper face; it is good
                 only for metal much thinner than its distance to the metal below and than its conductors are wide.
                 Otherwise the capacitance to that metal comes out too small and the inductance too large.
        ground : a ground plane; it gets fine cells only below the other metals
        """
        if name in self.metals or name in self.via_layers or name == "gnd":
            raise ValueError(f"layer name {name!r} already used")
        sheets = (1 if ground else 2) if sheets is None else sheets
        _require(f"metal {name!r}", t=t, sigma=sigma, sheets=int(sheets))
        metal = Metal(name, float(z), float(t), float(sigma), int(sheets), bool(ground))
        if metal.sheets > 1 and np.diff(metal.heights).min() < 2 * SAME_HEIGHT:
            raise ValueError(f"metal {name!r} is too thin for {metal.sheets} sheets")
        self.metals[name] = metal

    def add_via_layer(self, name, lower, upper, sigma):
        """Vias of conductivity sigma [S/m] between the metals `lower` and `upper`; `lower` can be "gnd"."""
        if name in self.metals or name in self.via_layers or name == "gnd":
            raise ValueError(f"layer name {name!r} already used")
        for metal in (lower, upper):
            self._check_metal(metal)
        if lower == upper:
            raise ValueError(f"via layer {name!r} needs two different metals")
        _require(f"via layer {name!r}", sigma=sigma)
        lower, upper = sorted((lower, upper), key=self._height)
        self.via_layers[name] = _ViaLayer(lower, upper, float(sigma), [])

    def add_polygon(self, layer, polygon):
        """A shapely polygon, or a list of points, on a metal or via layer. Overlapping polygons are joined."""
        if layer not in self.metals and layer not in self.via_layers:
            raise ValueError(f"unknown layer {layer!r}")
        shape = polygon if hasattr(polygon, "geom_type") else Polygon(polygon)
        shape = affinity.scale(shape, 1 / UM, 1 / UM, origin=(0, 0))
        target = self.metals[layer] if layer in self.metals else self.via_layers[layer]
        target.polygons.extend(_polygons(shape))

    def add_port(self, name, plus, minus, line, minus_line=None, z_ref=50.0):
        """A port between the metals `plus` and `minus`, along the line ((x0, y0), (x1, y1)).

        Usually the line is the end of a conductor and the two metals lie above each other there. With `minus_line` the
        port is between two places instead: `line` on `plus` and `minus_line` on `minus`, which must be the same metal
        (the two ends of a coil). z_ref : reference impedance [ohm].
        """
        if any(name == port.name for port in self.ports):
            raise ValueError(f"port name {name!r} already used")
        for metal in (plus, minus):
            self._check_metal(metal)
        if (plus == minus) != (minus_line is not None):
            raise ValueError("minus_line is needed for a port within one metal, and only there")
        if plus == minus == "gnd":
            raise ValueError(f"port {name!r} needs a metal")
        _require(f"port {name!r}", z_ref=z_ref)
        line = np.array(line, float) / UM
        minus_line = None if minus_line is None else np.array(minus_line, float) / UM
        for ends in (line,) if minus_line is None else (line, minus_line):
            _require(f"port {name!r}", length=np.hypot(*(ends[1] - ends[0])))
        self.ports.append(_Port(name, plus, minus, line, minus_line, float(z_ref)))

    def _check_metal(self, name):
        if name not in self.metals and not (name == "gnd" and self.bottom == "gnd"):
            raise ValueError(f"unknown metal {name!r}")

    # ---------------------------------------------------------------- stack and conductors
    def _used_metals(self):
        return [metal for metal in self.metals.values() if metal.polygons]

    def stack(self, freq):
        """Stackup at one frequency: the slabs, cut at the height of every sheet."""
        heights = {}
        for metal in self._used_metals():
            heights.update(zip(metal.levels, metal.heights))
        faces = np.r_[0, np.cumsum([slab.t for slab in self.slabs])]
        cuts = np.unique(np.r_[faces, list(heights.values())])
        cuts = np.r_[cuts[0], cuts[1:][np.diff(cuts) > SAME_HEIGHT]]
        if min(heights.values()) < SAME_HEIGHT or max(heights.values()) > faces[-1] + SAME_HEIGHT:
            raise ValueError("metal outside of the dielectric stack")
        middle = (cuts[1:] + cuts[:-1]) / 2
        slab = np.searchsorted(faces, middle) - 1
        layers = [self.slabs[k].at(freq, t) for k, t in zip(slab, np.diff(cuts))]
        levels = {name: int(np.argmin(abs(cuts - z))) for name, z in heights.items()}
        return Stackup(layers, levels, "air", sigma=None, ground_loss=False, bottom=self.bottom)

    def impedance(self, freq, thickness):
        """(surface impedance of every metal level, wall impedance of the barrels) in ohm. thickness: of the lamina that
        each level stands for (`Mesh.thickness`). The barrels take the impedance of the thickest metal."""
        metals = self._used_metals()
        sigma = [metal.sigma for metal in metals for _ in metal.levels]
        thickest = max(metals, key=lambda metal: metal.t)
        return (np.array([slab_impedance(freq, *pair) for pair in zip(sigma, thickness)]),
                slab_impedance(freq, thickest.sigma, thickest.t))

    def _height(self, metal):
        return -1.0 if metal == "gnd" else self.metals[metal].z

    # ---------------------------------------------------------------- barrels
    @staticmethod
    def _add_barrel(barrels, barrel, shapes):
        """Append a barrel, on the axis of an earlier one if the two nearly coincide (stacked vias) and both its metals
        reach there. Returns its number."""
        for other in barrels:
            if np.hypot(other.x - barrel.x, other.y - barrel.y) < 0.6 * max(other.drill, barrel.drill):
                moved = barrel._replace(x=other.x, y=other.y, drill=other.drill)
                disc = Point(moved.x, moved.y).buffer(moved.drill / 2 - SMALLEST_GAP)
                if all(shapes[metal].covers(disc) for metal in {barrel.upper, barrel.lower} - {"gnd"}):
                    barrel = moved
                    break
        barrels.append(barrel)
        return len(barrels) - 1

    def _between(self, lower, upper, shapes):
        """The metals that lie between two others."""
        return [metal for metal in shapes if self._height(lower) < self._height(metal) < self._height(upper)]

    @staticmethod
    def _port_row(port, clean, shapes, metals, line, n=None):
        """Places of the barrels along a port line and their diameter.

        Barrels centred on the line need metal all around, so the metals are extended there (in `shapes`). Not so if
        another conductor, or another part of the same one, lies close in front of the line: the added metal would
        narrow or close the gap. Then the barrels move inwards. clean : the metals as they were drawn."""
        width = np.hypot(*(line[1] - line[0]))
        n = n or max(1, round(width / PORT_PITCH))
        drill = min(PORT_DRILL, 0.6 * width / n)
        reach = drill / 2 + PORT_MARGIN
        along = (line[1] - line[0]) / width
        across = np.array([-along[1], along[0]])

        def strip(near, far):
            """Rectangle along the line between two distances from it."""
            return Polygon([line[0] + near * across, line[1] + near * across, line[1] + far * across,
                            line[0] + far * across])

        metals = [metal for metal in metals if metal != "gnd"]
        inwards = set()
        for metal in metals:
            shape = clean[metal]
            if not shape.buffer(SMALLEST_GAP).covers(LineString(line)):
                raise ValueError(f"port {port!r}: the line does not lie on the metal {metal!r}")
            covered = {side: shape.intersection(strip(0, side * reach)).area / (reach * width) for side in (1, -1)}
            free = min(covered, key=covered.get)
            ahead = shape.intersection(strip(0, free * PORT_ROOM * reach))
            if any(part.distance(LineString(line)) > SMALLEST_GAP / 2 for part in _polygons(ahead)):
                inwards.add(-free)
        if len(inwards) > 1:
            raise ValueError(f"port {port!r}: no room for its barrels between the conductors at the line")
        for side in inwards:
            line = line + side * reach * across
        bar = strip(-reach, reach)
        for metal in metals:
            joined = shapes[metal].union(bar)
            if len(_polygons(joined)) < len(_polygons(shapes[metal])) or _n_holes(joined) > _n_holes(shapes[metal]):
                raise ValueError(f"port {port!r}: the metal added at the line would join two conductors of {metal!r}")
            shapes[metal] = joined
        return [line[0] + along * width * (k + 0.5) / n for k in range(n)], drill

    def _port_barrels(self, shapes, barrels):
        """Barrels of all ports; extends the metals in `shapes`. Returns the numbers of the barrels per port: one list
        with the gaps, or two lists (plus side, minus side) for a port within one metal."""
        rows = []
        clean = dict(shapes)
        for port in self.ports:
            if port.minus_line is None:
                lower, upper = sorted((port.plus, port.minus), key=self._height)
                places, drill = self._port_row(port.name, clean, shapes, (lower, upper), port.line)
                row = [_Barrel(*xy, drill, upper, lower, gap=True) for xy in places]
                rows.append([self._add_barrel(barrels, barrel, shapes) for barrel in row])
                if lower != "gnd" and self.metals[lower].sheets > 1:
                    for xy in places:
                        self._add_barrel(barrels, _Barrel(*xy, drill, lower, lower), shapes)
            else:
                sides = []
                for line in (port.line, port.minus_line):
                    n = len(sides[0]) if sides else None
                    places, drill = self._port_row(port.name, clean, shapes, (port.plus,), line, n)
                    row = [_Barrel(*xy, drill, port.plus, port.plus) for xy in places]
                    sides.append([self._add_barrel(barrels, barrel, shapes) for barrel in row])
                rows.append(sides)
        for port, row in zip(self.ports, rows):
            if port.minus_line is None:  # a barrel connects all metals that it passes
                row = [barrels[k] for k in row]
                for metal in self._between(row[0].lower, row[0].upper, shapes):
                    if any(shapes[metal].distance(Point(b.x, b.y)) < b.drill / 2 for b in row):
                        raise ValueError(f"port {port.name!r}: the metal {metal!r} lies between {port.plus!r} and "
                                         f"{port.minus!r} at the line")
        return rows

    def _field_barrels(self, shapes, barrels):
        """Barrels of all via fields. Returns {number of the barrel: resistance in ohm}."""
        resistance = {}
        half = FIELD_GAP / 2
        for name, layer in self.via_layers.items():
            if not layer.polygons:
                continue
            both, bottom = shapes[layer.upper], 0.0
            if layer.lower != "gnd":
                both = both.intersection(shapes[layer.lower])
                bottom = self.metals[layer.lower].z + self.metals[layer.lower].t
            length = self.metals[layer.upper].z - bottom
            drawn = unary_union(layer.polygons)
            for metal in self._between(layer.lower, layer.upper, shapes):
                if shapes[metal].intersects(drawn):
                    raise ValueError(f"via layer {name!r}: its vias pass through the metal {metal!r}; every via layer "
                                     "must connect neighbouring metals")
            vias = np.array(_polygons(drawn))
            x, y = shapely.get_coordinates(shapely.point_on_surface(vias)).T
            lost = np.ones(len(vias), bool)
            for conductor in _polygons(both):  # vias of different conductors never share a barrel
                own = shapely.contains_xy(conductor.buffer(0.05), x, y)
                lost &= ~own
                if not own.any():
                    continue
                grown = unary_union([via.buffer(half, join_style=2) for via in vias[own]])
                for area in _polygons(grown.buffer(-half, join_style=2)):
                    places, drill = self._field_places(area)
                    metal = shapely.area(vias[own & shapely.contains_xy(area.buffer(0.1), x, y)]).sum() * UM**2
                    for xy in places:
                        k = self._add_barrel(barrels, _Barrel(*xy, drill, layer.upper, layer.lower), shapes)
                        resistance[k] = length / (layer.sigma * metal) * len(places)
            if lost.any():
                k = int(np.argmax(lost))
                raise ValueError(f"via layer {name!r}: the via at ({x[k]:.2f}, {y[k]:.2f}) um does not lie on both "
                                 f"{layer.lower!r} and {layer.upper!r}")
        return resistance

    @staticmethod
    def _field_places(area):
        """Regular grid of barrels that fills a via field, and their diameter."""
        x0, y0, x1, y1 = area.bounds
        nx, ny = (max(1, round(side / FIELD_PITCH[side >= LARGE_FIELD])) for side in (x1 - x0, y1 - y0))
        dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
        drill = min(FIELD_DRILL, 0.62 * min(dx, dy))
        grid = [(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy) for i in range(nx) for j in range(ny)]
        around = area.buffer(0.2)
        inside = [xy for xy in grid if around.contains(Point(xy).buffer(drill / 2))]
        return inside or [area.representative_point().coords[0]], drill

    # ---------------------------------------------------------------- mesh and solution
    def _check_layers(self, shapes):
        """ValueError for metals and connections that cannot be meshed, warning for a single sheet that is too thick."""
        if not self.ports:
            raise ValueError("the structure has no ports")
        ends = [(f"port {port.name!r}", metal) for port in self.ports for metal in (port.plus, port.minus)]
        ends += [(f"via layer {name!r}", metal) for name, layer in self.via_layers.items() if layer.polygons
                 for metal in layer[:2]]
        for what, metal in ends:
            if metal != "gnd" and metal not in shapes:
                raise ValueError(f"{what}: the metal {metal!r} has no polygons")
        metals = sorted(self._used_metals(), key=lambda metal: metal.z)
        for k, upper in enumerate(metals):
            gaps = {"gnd": upper.z} if self.bottom == "gnd" else {}
            for lower in metals[:k]:
                gap = upper.z - lower.z - lower.t
                joined = any({port.plus, port.minus} == {lower.name, upper.name} for port in self.ports)
                if gap < SAME_HEIGHT and (joined or shapes[lower.name].intersects(shapes[upper.name])):
                    raise ValueError(f"the metals {lower.name!r} and {upper.name!r} touch or overlap in height; what "
                                     "belongs together must be drawn as one metal, and a port between conductors at "
                                     "the same height needs one metal and minus_line")
                if gap > 0 and shapes[lower.name].intersects(shapes[upper.name]):
                    gaps[lower.name] = gap
            if gaps and upper.sheets == 1:
                below = min(gaps, key=gaps.get)
                if upper.t > THIN * gaps[below]:
                    warnings.warn(f"metal {upper.name!r} is {upper.t / UM:.3g} um thick and only "
                                  f"{gaps[below] / UM:.3g} um above {below!r}, but a single sheet on its upper face: "
                                  "the capacitance between them comes out too small, use sheets=2", stacklevel=3)

    def _signature(self):
        """What a mesh depends on; the materials of layers and metals can change afterwards."""
        def size(polygons):
            return len(polygons), sum(polygon.area for polygon in polygons)

        metals = [(metal.name, metal.z, metal.t, metal.sheets, *size(metal.polygons)) for metal in self._used_metals()]
        vias = [(name, *layer[:3], *size(layer.polygons)) for name, layer in self.via_layers.items()]
        ports = [(*port[:3], port.line.tolist(), None if port.minus_line is None else port.minus_line.tolist(),
                  port.z_ref) for port in self.ports]
        return self.bottom, metals, vias, ports

    def _check_mesh(self, mesh):
        if getattr(mesh, "signature", None) != self._signature():
            raise ValueError("the mesh belongs to another structure, or the structure was changed after `mesh`")

    def mesh(self, edge=0.3 * UM, cell=8 * UM, ground_cell=None, largest=20 * UM, aspect=30.0, joints=5 * UM):
        """Mesh of all metals, made of quadrilaterals (`Mesh.cell`).

        edge        : width of the cells along the metal edges. Coils below some 50 GHz need only 2 um.
        cell        : size of the cells across the conductors
        ground_cell : size of the cells of a ground plane below the conductors, default `cell`
        largest     : largest cell, along the conductors and in the ground plane away from them
        aspect      : largest cell length along a conductor, in widths of the conductor
        joints      : largest distance between the barrels that join the sheets of a metal

        The mesh also carries what `solver` needs: `thickness` per metal level, `resistance` per via segment and the
        port `sources`.
        """
        metals = self._used_metals()
        shapes = {metal.name: _clean(metal.polygons) for metal in metals}
        self._check_layers(shapes)
        barrels = []
        rows = self._port_barrels(shapes, barrels)
        resistance = self._field_barrels(shapes, barrels)
        signal = unary_union([shapes[metal.name] for metal in metals if not metal.ground])

        layout = Layout()
        via_number = {}
        for k, barrel in enumerate(barrels):
            top = self.metals[barrel.upper].levels[-1]
            bottom = "gnd" if barrel.lower == "gnd" else self.metals[barrel.lower].levels[-1 if barrel.gap else 0]
            if top != bottom:
                via_number[k] = len(layout.vias)
                layout.add_via(barrel.x * UM, barrel.y * UM, drill=barrel.drill * UM, pad=1.04 * barrel.drill * UM,
                               top=top, bottom=bottom)

        nodes, tris, level, cells, names, extra = [], [], [], [], [], []
        thickness = []

        def plain_mesh(metal, shape):
            ends = [(b.x, b.y, b.drill) for b in barrels if metal.name in (b.upper, b.lower)]
            size = ground_cell if metal.ground and ground_cell else cell
            return quad_mesh(shape, ends, edge=edge / UM, cell=size / UM,
                             largest=largest / UM, aspect=aspect, ground=metal.ground, signal=signal)

        shared = self._film_meshes(metals, shapes, plain_mesh, cell / UM)
        for metal in metals:
            size = ground_cell if metal.ground and ground_cell else cell
            xy, tri, number = shared[metal.name] if metal.name in shared else plain_mesh(metal, shapes[metal.name])
            number = np.unique(number, return_inverse=True)[1].ravel()
            longest = np.linalg.norm(xy[tri] - xy[np.roll(tri, 1, 1)], axis=2).max()
            if longest > 3 * max(largest / UM, size / UM):
                warnings.warn(f"metal {metal.name!r} has cells up to {longest:.0f} um long, more than `largest`: the "
                              "mesher puts few points into metal that is hundreds of micrometres wide. If it carries "
                              "the return current of other metals, mesh it with ground=True", stacklevel=2)
            shift = _outward(xy, tri)
            for name, widening, t in zip(metal.levels, metal.widening, metal.thicknesses):
                wide = xy * UM + widening * shift
                thickness.append(t * _area(xy * UM, tri) / _area(wide, tri))
                cells.append(number + (cells[-1].max() + 1 if cells else 0))
                tris.append(tri + sum(map(len, nodes)))
                nodes.append(wide)
                level.append(np.full(len(tri), len(names)))
                names.append(name)
            if metal.sheets > 1:
                taken = [(barrel.x, barrel.y) for barrel in barrels]
                for x, y in _joint_places(_cell_centres(xy, tri, number), taken, joints / UM):
                    extra.append(Via((x * UM, y * UM), drill=JOINT_DRILL * UM, pad=1.1 * JOINT_DRILL * UM,
                                     top=metal.levels[-1], bottom=metal.levels[0]))

        mesh = ChipMesh(np.concatenate(nodes), np.concatenate(tris), tri_layer=np.concatenate(level), layer_names=names)
        mesh.cell = np.concatenate(cells)
        mesh.thickness = np.array(thickness)
        mesh.metal = np.repeat(np.arange(len(metals)), [metal.sheets for metal in metals])
        mesh.layout = layout
        mesh._vias(layout.all_vias() + extra)
        height = {name: z for metal in metals for name, z in zip(metal.levels, metal.heights)}
        mesh.assign_levels(sorted(names, key=height.get))

        segment = {(s["via"], s["top"]): i for i, s in enumerate(mesh.via_segments)}
        mesh.resistance = np.zeros(len(mesh.via_segments))
        for k, ohm in resistance.items():  # in the piece between the two metals
            mesh.resistance[segment[via_number[k], self.metals[barrels[k].upper].levels[0]]] = ohm
        mesh.sources = [self._source(mesh, port, row, barrels, via_number) for port, row in zip(self.ports, rows)]
        mesh.signature = self._signature()
        return mesh

    def _film_meshes(self, metals, shapes, plain_mesh, cell):
        """Meshes of the metals that face another metal across a thin film: both get the same cells where they lie
        on top of each other. Only then do the errors of their two large potentials cancel in the small difference
        that is the capacitance of the film; with cells of their own it comes out too small, however fine they are.

        The part that both share is meshed once, the rest of each metal as before, and the shared part takes the
        nodes that the rest has on the common outline. Returns {metal name: (nodes, triangles, cells)}.
        """
        meshes, taken = {}, set()
        ordered = sorted(metals, key=lambda metal: metal.z)
        for k, upper in enumerate(ordered):
            for lower in ordered[:k]:
                gap = (upper.z - lower.z - lower.t) / UM
                if not SAME_HEIGHT / UM <= gap < FILM_GAP:
                    continue
                both = shapes[lower.name].intersection(shapes[upper.name])
                for between in ordered[:k]:  # a metal between the two screens them from each other
                    if between.z > lower.z:
                        both = both.difference(shapes[between.name])
                both = _without_dust(both)
                if not parts(both):
                    continue
                if _without_dust(shapes[lower.name].difference(both)).is_empty \
                        and _without_dust(shapes[upper.name].difference(both)).is_empty:
                    continue  # the same outline: the same mesh anyway
                if {lower.name, upper.name} & taken:
                    warnings.warn(f"the metals {lower.name!r} and {upper.name!r} face each other across a film of "
                                  f"{gap:.3g} um, but one of them shares its cells with another metal already: "
                                  "the capacitance between them comes out too small", stacklevel=3)
                    continue
                taken |= {lower.name, upper.name}
                try:
                    rest, borders, joined = {}, [], {}
                    for metal in (lower, upper):
                        left = _without_dust(shapes[metal.name].difference(both))
                        if parts(left):
                            xy, tri, number = rest[metal.name] = plain_mesh(metal, left)
                            sides = xy[_open_sides(xy, tri)]
                            borders.append(sides[shapely.distance(shapely.points(sides.mean(1)), both) < FILM_ON_LINE])
                    borders = np.concatenate(borders) if borders else np.zeros((0, 2, 2))
                    common = [_shared_mesh(piece, borders[shapely.distance(shapely.points(borders.mean(1)), piece)
                                                          < FILM_ON_LINE], cell) for piece in parts(both)]
                    for metal in (lower, upper):
                        joined[metal.name] = _join_meshes(([rest[metal.name]] if metal.name in rest else []) + common)
                        fault = _mesh_fault(shapes[metal.name], *joined[metal.name][:2])
                        if fault:
                            raise ValueError(f"the mesh of {metal.name!r} is not valid: {fault}")
                except Exception as error:  # the metals then get meshes of their own, as before
                    taken -= {lower.name, upper.name}
                    warnings.warn(f"the metals {lower.name!r} and {upper.name!r} face each other across a film of "
                                  f"{gap:.3g} um, but could not be given the same cells where they overlap "
                                  f"({error}): the capacitance between them comes out too small", stacklevel=3)
                else:
                    meshes.update(joined)
        return meshes

    def _source(self, mesh, port, row, barrels, via_number):
        """PortSource of a port from the numbers of its barrels."""
        if port.minus_line is not None:
            top = mesh.layer_names.index(self.metals[port.plus].levels[-1])
            sides = [[mesh.attach(Via((barrels[k].x * UM, barrels[k].y * UM), drill=barrels[k].drill * UM), top)
                      for k in side] for side in row]
            return PortSource(port.name, port.z_ref, [], -1, list(zip(*sides)))
        vias = [via_number[k] for k in row]
        ends = {(s["via"], s["bottom"]): i for i, s in enumerate(mesh.via_segments)}
        for j, k in enumerate(vias):  # the dense Solver can take the mesh as well: every barrel is a port there
            name = port.name if len(vias) == 1 else f"{port.name}.{j}"
            mesh.layout.add_via_port(name, k, port.z_ref)
        sign = -1 if self._height(port.plus) > self._height(port.minus) else 1
        return PortSource(port.name, port.z_ref, [ends[k, mesh.vias[k].bottom] for k in vias], sign, [])

    def solver(self, mesh=None, **options):
        """SkeletonSolver of this structure; mesh : from `mesh` (default: with its default sizes)."""
        mesh = self.mesh() if mesh is None else mesh
        self._check_mesh(mesh)
        return SkeletonSolver(mesh, self.stack, impedance=lambda freq: self.impedance(freq, mesh.thickness),
                              resistance=mesh.resistance, ports=mesh.sources, **options)

    def sweep(self, freqs, accuracy=1e-3, mesh=None, **options):
        """S-parameters at the frequencies `freqs` [Hz], see `SkeletonSolver.sweep`."""
        return self.solver(mesh, **options).sweep(freqs, accuracy)

    def solve_dense(self, mesh, freqs, vias="quasi-static"):
        """S (F, P, P) from `mom25d.Solver` with the full matrix of the same mesh, to check `SkeletonSolver`.

        vias : "quasi-static" are those of `SkeletonSolver`; "full" shows what a full-wave model changes.
        Every barrel of a port is a port of its own there; they are put in parallel afterwards. Ports within one metal
        and via layers (their resistance) are not possible.
        """
        self._check_mesh(mesh)
        if mesh.resistance.any() or any(source.lateral for source in mesh.sources):
            raise NotImplementedError("solve_dense knows neither via layers nor ports within one metal")
        group = np.repeat(np.arange(len(mesh.sources)), [len(source.segments) for source in mesh.sources])
        # which port a barrel belongs to, and in which direction the port current flows through it
        joined = (group[:, None] == np.arange(len(mesh.sources))) * np.array([source.sign for source in mesh.sources])
        root = np.sqrt([source.z_ref for source in mesh.sources])
        S = []
        for freq in np.atleast_1d(np.asarray(freqs, float)):
            solver = Solver(mesh, self.stack(freq), verbose=False, method="dense", vias=vias)
            sheets, wall = self.impedance(freq, mesh.thickness)
            solver._zs = lambda _, on_edges=sheets[mesh.edge_layer], wall=wall: (on_edges, wall)
            barrels = solver.sweep([freq]).renormalize(1.0)[0]
            one = np.eye(len(barrels))
            y = root[:, None] * (joined.T @ np.linalg.solve(one + barrels, one - barrels) @ joined) * root
            one = np.eye(len(y))
            S.append(np.linalg.solve(one + y, one - y))
        return np.array(S)
