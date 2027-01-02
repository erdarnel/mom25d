"""Manhattan layouts on one or more metal layers, ports, vias, copper pours
and structured triangular meshing with RWG edges.

Every feature lives on a named metal layer (default "top"; the names are
the metal levels of the Stackup, "gnd" is the ground plane). Layouts are
unions of axis-aligned rectangles (plus shapely polygons, via pads and
copper pours). One tensor-product grid is shared by all layers; it is built
from all rectangle / port coordinates (plus optional edge refinement), every
grid cell whose centre lies inside the layout is split into two triangles,
and every interior edge becomes one RWG basis function.

Keeping transverse cuts of feed lines on grid lines makes the total current
through a cut simply the sum of the RWG coefficients (times edge lengths) of
the edges lying on it, which is what port de-embedding uses.
"""

import warnings
from dataclasses import dataclass, field

import numpy as np

from .edgefix import EDGE_GROWTH, grow_edges

_DIRS = {"+x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "-y": (0, -1)}
SOURCES = ("auto", "sheet", "delta")  # how a lumped component or gap port drives its bridge (Layout.add_lumped)
BARREL_SEGMENTS = 3  # edges per quarter of a barrel that is cut out of a plane's opening (Mesh.cut_barrels)
FRILL_RINGS = 8  # radial potential basis functions per antipad (antipad.py)
FRILL_UNEVEN = (2, 1, 4)  # uneven field in an antipad (uneven.py): highest cos/sin(m phi), radial shapes "e", "h"; None: off


@dataclass
class CoplanarGround:
    """Side grounds of a grounded coplanar (GCPW) port feed.

    gap, width : gap between the line and the ground strip, and the strip's
                 width [m]; a number for both sides or (left, right), where
                 left is +t (the feed's normal n = direction rotated +90 deg).
                 None (or a 0 width) leaves that side without ground.
    via_pitch  : fence vias along each strip centre (None: no vias -- the
                 strips must then be grounded by other copper)
    via_drill, via_pad : fence via drill / pad diameter [m] (pad default
                 min(2 drill, 0.9 width))
    via_to     : layer the fence vias go to (default the ground plane)
    via_connect : inner planes the fence vias connect to on the way (as
                 Via.connect, e.g. an inner ground under the feed grounds)
    """

    gap: object
    width: object
    via_pitch: float = None
    via_drill: float = 0.3e-3
    via_pad: float = None
    via_to: str = "gnd"
    via_connect: tuple = ()

    def sides(self):
        """[(sign of t, gap, width), ...] for the sides that have ground."""
        g = self.gap if isinstance(self.gap, (tuple, list)) else (self.gap, self.gap)
        w = self.width if isinstance(self.width, (tuple, list)) else (self.width, self.width)
        return [(sg, float(gi), float(wi)) for sg, gi, wi in zip((1, -1), g, w)
                if gi is not None and wi]

    def key(self, scale):
        """Hashable description, lengths divided by `scale` (port grouping)."""
        return tuple((sg, round(gi / scale, 6), round(wi / scale, 6)) for sg, gi, wi in self.sides())


@dataclass
class Port:
    """A microstrip feed line with a delta-gap source, de-embedded to `ref`.

    ref        : (x, y) centre of the line at the reference plane [m]
    direction  : '+x', '-x', '+y' or '-y' -- points AWAY from the circuit,
                 i.e. along the feed line from the reference plane to its end;
                 or any direction as an angle [deg from +x] or a vector
                 (oblique feeds need the triangular mesh, kind="tri")
    width      : line width [m]
    length     : feed line length from reference plane to open end [m]
    gap_from_end : position of the delta-gap measured from the open end
    margin     : distance kept free of near fields when fitting standing waves
                 (from the reference plane and from the gap)
    layer      : metal layer of the feed line
    ground     : CoplanarGround -> a GCPW feed: side ground strips (and fence
                 vias) along the whole feed, from the reference plane on
    z0_from    : "voltage" (default): the port's line impedance comes from its
                 sampled line voltage; "reciprocity": only from reciprocity
                 with the "voltage" ports (Solver._reciprocal_z0) -- for feeds
                 whose line voltage (-Int E_z down to the plane below) is not
                 the voltage of the line, e.g. a strip whose return plane is
                 ABOVE it (an inverted outer layer over a dummy ground)
    """

    name: str
    ref: tuple
    direction: object
    width: float
    length: float
    gap_from_end: float = None
    margin: float = None
    layer: str = "top"
    ground: CoplanarGround = None
    z0_from: str = "voltage"

    def __post_init__(self):
        if self.z0_from not in ("voltage", "reciprocity"):
            raise ValueError("z0_from must be 'voltage' or 'reciprocity'")
        d = self.direction
        if isinstance(d, str):
            if d not in _DIRS:
                raise ValueError(f"direction must be one of {list(_DIRS)}, an angle or a vector")
            u = np.array(_DIRS[d], float)
        else:
            u = np.atleast_1d(np.asarray(d, float))
            if u.size == 1:
                a = np.radians(u[0])
                u = np.array([np.cos(a), np.sin(a)])
            u = u / np.linalg.norm(u)
            for k, v in _DIRS.items():  # axis-aligned after all: use the name
                if np.allclose(u, v, atol=1e-12):
                    self.direction, u = k, np.array(v, float)
        self.u = u  # outward unit vector along the feed
        self.n = np.array([-u[1], u[0]])  # unit normal (t axis)
        self.ref = (float(self.ref[0]), float(self.ref[1]))
        if self.gap_from_end is None:
            self.gap_from_end = self.width
        self.aligned = isinstance(self.direction, str)
        if self.aligned:
            self.axis = 0 if self.direction[1] == "x" else 1
            self.sgn = _DIRS[self.direction][self.axis]
        else:
            self.axis = self.sgn = None

    @property
    def s_gap(self):
        return self.length - self.gap_from_end

    def coord(self, s):
        """Grid coordinate (along the port axis) at outward distance s."""
        return self.ref[self.axis] + self.sgn * s

    def point(self, s, t=0.0):
        """(x, y) at outward distance s along the feed, t across it."""
        s, t = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float))
        return np.asarray(self.ref) + s[..., None] * self.u + t[..., None] * self.n

    def local(self, xy):
        """(s, t) feed coordinates of points (..., 2)."""
        d = np.asarray(xy, float) - np.asarray(self.ref)
        return d @ self.u, d @ self.n

    def corners(self):
        """Feed rectangle corners (any direction)."""
        W2 = self.width / 2
        return [tuple(self.point(s, t)) for s, t in
                ((0, -W2), (self.length, -W2), (self.length, W2), (0, W2))]

    def ground_strips(self):
        """Corner lists of the GCPW side-ground strips (empty for microstrip)."""
        if self.ground is None:
            return []
        out = []
        for sg, g, w in self.ground.sides():
            t0, t1 = sorted((sg * (self.width / 2 + g), sg * (self.width / 2 + g + w)))
            out.append([tuple(self.point(s, t)) for s, t in
                        ((0, t0), (self.length, t0), (self.length, t1), (0, t1))])
        return out

    def ground_vias(self):
        """Fence vias of the GCPW side grounds: Via objects."""
        G = self.ground
        if G is None or not G.via_pitch:
            return []
        n = int(np.floor(self.length / G.via_pitch))
        s = (np.arange(n) + 0.5) * G.via_pitch
        out = []
        for sg, g, w in G.sides():
            pad = min(G.via_pad or 2 * G.via_drill, 0.9 * w)
            if pad < G.via_drill:
                raise ValueError(f"port {self.name}: ground strip {w * 1e3:.3g} mm too narrow "
                                 f"for {G.via_drill * 1e3:.3g} mm fence vias")
            t = sg * (self.width / 2 + g + w / 2)
            out += [Via(tuple(self.point(si, t)), G.via_drill, pad, top=self.layer, bottom=G.via_to,
                        connect=tuple(G.via_connect))
                    for si in s[s <= self.length - pad / 2]]
        return out

    def rect(self):
        if not self.aligned:
            raise ValueError(f"port {self.name}: oblique feed has no axis-aligned rectangle")
        a = self.axis
        c0, c1 = sorted((self.ref[a], self.coord(self.length)))
        t = self.ref[1 - a]
        lo, hi = t - self.width / 2, t + self.width / 2
        return (c0, lo, c1, hi) if a == 0 else (lo, c0, hi, c1)


@dataclass
class Via:
    """Plated via between two metal layers of the stackup.

    xy     : centre [m]
    drill  : finished hole diameter [m] (the current flows on its wall)
    pad    : pad diameter [m]; a pad is added on the `top` layer and on the
             `bottom` layer (unless that is the ground plane)
    top, bottom : layers the via connects ("gnd" = ground plane, or an
             inner plane declared with Layout.add_plane). On layers in
             between it also connects wherever there is copper at its
             position (cut an antipad into that copper to pass through)
    connect : inner planes between top and bottom the via is connected to;
             it passes all other planes through an antipad
    antipad : clearance diameter [m] in the planes it passes; None: the
             hole is treated as negligibly small (plane solid around the via);
             or {plane: diameter} per plane (planes not listed: no hole)
    The via current enters the triangles inside the hole on each connected
    layer (at least the mesh cell containing the centre).
    """

    xy: tuple
    drill: float
    pad: float = None
    name: str = None
    top: str = "top"
    bottom: str = "gnd"
    connect: tuple = ()
    antipad: float = None
    port_hole: float = None  # diameter [m] of the hole of a port at its end (Layout.add_via_port)
    wall: bool = None  # mesh the copper along the wall and split the barrel into 8 filaments (Layout.add_via); None: see `resolved`
    auto_wall: bool = field(default=False, repr=False, compare=False)  # set by Layout.mesh: the via shorts a line or a stub

    def __post_init__(self):
        self.xy = (float(self.xy[0]), float(self.xy[1]))
        self.connect = tuple(self.connect)
        aps = self.antipad.values() if isinstance(self.antipad, dict) else [self.antipad]
        if any(d is not None and d <= self.drill for d in aps):
            raise ValueError("via antipad must be larger than its drill")
        if self.pad is None:
            self.pad = 2 * self.drill
        if self.pad < self.drill:
            raise ValueError("via pad smaller than its drill")
        if self.top == self.bottom:
            raise ValueError("via top and bottom layer are the same")

    def pad_layers(self):
        return [n for n in (self.top, self.bottom) if n != "gnd"]

    @property
    def resolved(self):
        """The barrel's wall is resolved: as asked for with `wall`, or because the via shorts a line or a stub."""
        return self.auto_wall if self.wall is None else self.wall

    def antipad_at(self, plane):
        """Clearance diameter [m] in `plane` (None: no modelled hole)."""
        if isinstance(self.antipad, dict):
            return self.antipad.get(plane)
        return self.antipad

    @property
    def has_antipad(self):
        """True if the via has a modelled hole in at least one plane."""
        if self.port_hole:
            return True
        return any(d is not None for d in self.antipad.values()) if isinstance(self.antipad, dict) else self.antipad is not None


@dataclass
class Pour:
    """Copper pour: `region` minus every other copper feature grown by
    `clearance`, optionally stitched to ground with vias.

    via_pitch  : spacing of the via fence that follows all pour edges
                 (None: floating pour, no vias)
    fill_pitch : additional square grid of vias over the pour interior
    via_offset : distance of fence via centres from the pour edge
                 (default: pad radius + drill / 2)
    layer      : metal layer of the pour
    via_to     : layer the stitching vias go to (default the ground plane)
    """

    region: object  # shapely geometry [m]
    clearance: float
    via_pitch: float = None
    via_drill: float = 0.3e-3
    via_pad: float = None
    via_offset: float = None
    fill_pitch: float = None
    layer: str = "top"
    via_to: str = "gnd"

    def resolve(self, signal):
        """(pour geometry, [Via, ...]) for the given other copper."""
        import shapely

        geom = self.region
        if signal is not None and not signal.is_empty:
            # mitred joins keep Manhattan copper Manhattan after the buffer
            geom = geom.difference(signal.buffer(self.clearance, join_style="mitre"))
        geom = shapely.union_all([p for p in getattr(geom, "geoms", [geom])
                                  if p.geom_type == "Polygon" and p.area > 0])
        vias = []
        if self.via_pitch or self.fill_pitch:
            pad = self.via_pad or 2 * self.via_drill
            off = self.via_offset if self.via_offset is not None else 0.5 * (pad + self.via_drill)
            core = geom.buffer(-off, join_style="mitre")
            pts = []
            if self.via_pitch:
                for p in getattr(core, "geoms", [core]):
                    if p.geom_type != "Polygon" or p.is_empty:
                        continue
                    for ring in [p.exterior, *p.interiors]:
                        n = max(int(np.ceil(ring.length / self.via_pitch)), 1)
                        pts += [ring.interpolate(t).coords[0]
                                for t in np.arange(n) * ring.length / n]
            if self.fill_pitch:
                x0, y0, x1, y1 = core.bounds
                xs = np.arange(x0, x1 + 1e-12, self.fill_pitch)
                ys = np.arange(y0, y1 + 1e-12, self.fill_pitch)
                X, Y = np.meshgrid(xs + 0.5 * (x1 - xs[-1]), ys + 0.5 * (y1 - ys[-1]))
                inside = shapely.contains_xy(core, X.ravel(), Y.ravel())
                pts += list(zip(X.ravel()[inside], Y.ravel()[inside]))
            # drop near-duplicates (fence corners, fill next to the fence)
            dmin = 0.5 * min(p for p in (self.via_pitch, self.fill_pitch) if p)
            kept = []
            for q in pts:
                if all(np.hypot(q[0] - k[0], q[1] - k[1]) >= dmin for k in kept):
                    kept.append(q)
            vias = [Via(q, self.via_drill, pad, top=self.layer, bottom=self.via_to) for q in kept]
        return geom, vias


@dataclass
class Layout:
    """Copper on named metal layers. Every add_* takes `layer=` (default
    "top"); layer names must be metal levels of the Stackup used to solve."""

    rects: list = field(default_factory=list)
    ports: list = field(default_factory=list)
    polys: list = field(default_factory=list)  # shapely geometries [m]
    vias: list = field(default_factory=list)
    pours: list = field(default_factory=list)
    rect_layers: list = field(default_factory=list)
    poly_layers: list = field(default_factory=list)
    planes: list = field(default_factory=list)
    lumped: list = field(default_factory=list)  # internal ports with components
    components: list = field(default_factory=list)  # multi-port components over lumped gaps
    ground_rects: set = field(default_factory=set)  # indices of GCPW feed grounds
    ground_polys: set = field(default_factory=set)
    thick: dict = field(default_factory=dict)  # thick-metal layers: {layer: twin level}
    thick_t: dict = field(default_factory=dict)  # their copper thickness [m], where given
    internal_ports: list = field(default_factory=list)  # gap / via ports: dict(kind, name, z_ref, ...)
    slot_lumped: list = field(default_factory=list)  # components across plane openings: dict(name, plane, a, b, value)
    apertures: list = field(default_factory=list)  # (lower plane, upper plane, geometry [m], max_cell, edge_cell)
    box: tuple = None  # shielding box (x0, y0, x1, y1) [m], see add_box

    def _touch(self):
        self._unions = {}

    def add_thickness(self, layer, twin, t=None):
        """Sonnet-style thick metal: all copper of `layer` is meshed twice,
        on `layer` and on `twin` -- the metal level of the Stackup at the
        copper's other face (one copper thickness above or below it, same
        stack section, no copper of its own) -- and the two sheets are
        joined along every copper edge by vertical side-wall currents
        (Mesh.wall). Ports and lumped gaps on `layer` span both sheets.
        t: copper thickness [m]. The side walls carry no charge and no current along the edge, which makes C 1-8 % too low;
        with t the outline grows by edge_growth x t to make up for it (decision 68, Layout.mesh)."""
        if layer == twin:
            raise ValueError("thick metal: layer and twin are the same")
        if layer in self.thick.values() or twin in self.thick or twin in self.thick.values():
            raise ValueError(f"thick metal {layer!r} / {twin!r}: level already used")
        self.thick[layer] = twin
        if t is not None:
            self.thick_t[layer] = float(t)
        return self

    def add_rect(self, x0, y0, x1, y1, layer="top"):
        self.rects.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        self.rect_layers.append(layer)
        self._touch()
        return self

    def add_lumped(self, name, a, b, width, value=None, layer="top", source="auto"):
        """Lumped component (internal port) from pad point a to pad point b
        (x, y) [m]: a copper bridge of `width`, loaded with `value` (lumped.R / L / C / series / parallel, a number in
        ohm, a callable f -> Z, a string like 'C 1p' or 'R 10 + L 0.5n';
        None = open gap, e.g. a port of a multi-port component). The
        voltage is taken a -> b. Returns the bridge's Port geometry.
        source: "sheet" spreads the voltage evenly over the open part of the
        bridge (between the pads), like the lumped port of a 3-D solver;
        "delta" puts it across a cut in the middle of the bridge, whose
        halves then add capacitance (the only way before decision 55);
        "auto" (default) is "sheet", or "delta" with a warning where no
        stretch of the bridge is free of other copper over its full width."""
        from .lumped import as_value, parse

        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")

        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        length = float(np.hypot(*d))
        if length <= 0:
            raise ValueError("lumped component: a and b coincide")
        if any(q.name == name for q in self.lumped) or any(q.name == name for q in self.ports):
            raise ValueError(f"name {name!r} already used")
        g = Port(name, tuple(a), d, width, length, gap_from_end=0.5 * length, layer=layer)
        g.value = None if value is None else (parse(value) if isinstance(value, str) else as_value(value))
        self.lumped.append(g)
        g.source = source
        g.shape = ("rects", len(self.rects)) if g.aligned else ("polys", len(self.polys))  # the bridge's own copper
        if g.aligned:
            self.add_rect(*g.rect(), layer=layer)
        else:
            from shapely.geometry import Polygon

            self.add_polygon(Polygon(g.corners()), layer=layer)
        return g

    def add_sparams(self, name, model, ports, width, layer="top", ground_pad=None, via_drill=0.3e-3, source="auto"):
        """S-parameter block (Touchstone file path or lumped.Touchstone) in the
        layout: port k of the model is a gap from ports[k] = (signal point,
        reference point) [m], i.e. its voltage is signal minus reference.
        The reference points must be grounded copper -- or pass ground_pad
        (pad size [m]) to add a square pad with a via to the ground plane at
        each distinct reference point. Gaps are named '<name>.<k+1>'.
        source: as in add_lumped."""
        from .lumped import Touchstone

        if isinstance(model, str):
            model = Touchstone(model)
        if getattr(model, "n", len(ports)) != len(ports):
            raise ValueError(f"{model} has {model.n} ports, {len(ports)} given")
        gaps = []
        refs = []
        for k, (sig, ref) in enumerate(ports):
            gaps.append(self.add_lumped(f"{name}.{k + 1}", sig, ref, width, None, layer, source).name)
            if ground_pad and not any(np.allclose(ref, r) for r in refs):
                refs.append(ref)
                x, y = ref
                self.add_rect(x - ground_pad / 2, y - ground_pad / 2, x + ground_pad / 2, y + ground_pad / 2,
                              layer=layer)
                self.add_via(x, y, drill=via_drill, pad=ground_pad, top=layer, bottom="gnd")
        self.add_component(model, gaps)
        return gaps

    def add_gap_port(self, name, a, b, width, layer="top", z_ref=50.0, source="auto"):
        """Internal port (an S-parameter port of the solution, reference
        impedance z_ref [ohm]) on a copper bridge from pad point a to pad
        point b (x, y) [m] like add_lumped (also for `source`), voltage
        a -> b. E.g. a device pin (a) to its ground pad (b)."""
        g = self.add_lumped(name, a, b, width, None, layer, source)
        self.internal_ports.append(dict(kind="gap", name=name, z_ref=float(z_ref)))
        return g

    def add_via_port(self, name, via, z_ref=50.0, at=None, hole=None):
        """Internal port at the end of a via: a delta gap between the barrel
        and the solid plane or metal level it ends on. At a plane the via is
        fed through a hole in it (a coax-like port seen from the layout side).
        At a metal level the port lies between two meshed coppers, as on a
        chip whose ground is a plane in a lower metal (Stackup(bottom="air")).
        `hole` (planes only): diameter
        [m] of that hole; None: its capacitance to the barrel is left out
        (0.2 mm barrel, 0.3 mm hole: about 24 fF). The field in the hole is a
        coax's TEM wave; what is behind the plane is not modelled. `via`:
        index into Layout.vias, or the Via. `at`: the via's end that is the
        port: "gnd", a plane declared with add_plane (above or below the
        via) or a metal level; None: the ground plane if
        the via ends there, else its only end on a plane, else (both ends on
        metal levels) its `bottom`; declare planes before their ports. Voltage
        barrel -> plane or level, port current flowing from the barrel into
        it. At thick metal (add_thickness) the gap is at the face towards the
        via. A top
        ground: declare it as a plane with a layer (e.g. air) on it, a
        Stackup cover (top="pec") has no name a via can end on. Two halves
        of a board split at a plane are joined by connecting their via ports
        (network.connect)."""
        k = via if isinstance(via, (int, np.integer)) else next(i for i, v in enumerate(self.vias) if v is via)
        v = self.vias[k]
        ends = [n for n in (v.bottom, v.top) if n == "gnd" or n in self.planes]
        if at is None:
            if len(ends) > 1 and "gnd" not in ends:
                raise ValueError(f"via port {name!r}: the via ends on two planes, choose one with at=")
            at = "gnd" if "gnd" in ends else (ends + [v.bottom])[0]
        elif at not in (v.bottom, v.top):
            raise ValueError(f"via port {name!r}: the via does not end on {at!r} (its ends: {v.bottom!r}, {v.top!r})")
        if hole is not None and at not in ends:
            raise ValueError(f"via port {name!r}: a hole needs a solid plane, {at!r} is a metal level (mesh the hole in its copper)")
        if hole is not None and hole <= v.drill:
            raise ValueError(f"via port {name!r}: the hole must be larger than the via's drill")
        names = [q.name for q in self.lumped] + [q.name for q in self.ports] + [q["name"] for q in self.internal_ports]
        if name in names:
            raise ValueError(f"name {name!r} already used")
        self.internal_ports.append(dict(kind="via", name=name, via=int(k), at=at, z_ref=float(z_ref), hole=hole))
        if hole:
            v.port_hole = float(hole)
            self._touch()
        return k

    def add_box(self, x0, y0, x1, y1):
        """Shielding box: PEC side walls (x0, y0, x1, y1) [m] through every layer of the stack-up (box.py); the
        bottom is the ground plane, the top is the Stackup's `top` ("pec": a closed box with its cavity
        resonances; "air": an open waveguide above). All copper must lie inside. Copper that reaches a wall is
        connected to it. Dense solver only; no antipads, plane openings or thick metal."""
        self.box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        self._touch()
        return self

    def add_box_port(self, name, at, width, layer="top", z_ref=50.0, deembed=True):
        """Internal port between a box wall and the copper that reaches it: a delta gap along the copper's edge on
        the wall, centred at `at` (x, y) [m] and `width` wide. Voltage copper -> wall, port current flowing into
        the wall. S refers to the wall. The gap's own capacitance (50 fF for a 0.55 mm line on 0.254 mm of eps_r 3.66; it
        grows as the mesh gets finer) is found from two straight lines of this width and taken off, for ports side by
        side on one wall as a matrix (box.port_capacitances, decisions 77 and 92); deembed=False leaves it in."""
        if self.box is None:
            raise ValueError("add_box_port needs a box (Layout.add_box)")
        names = [q.name for q in self.lumped] + [q.name for q in self.ports] + [q["name"] for q in self.internal_ports]
        if name in names:
            raise ValueError(f"name {name!r} already used")
        self.internal_ports.append(dict(kind="box", name=name, at=(float(at[0]), float(at[1])), width=float(width),
                                        layer=layer, z_ref=float(z_ref), deembed=bool(deembed)))
        return self

    def add_slot_port(self, name, a, b, plane, z_ref=50.0, width=0.0, deembed=False):
        """Internal port across a plane opening (aperture, `add_aperture`): a current source in parallel with
        z_ref driving current from point a to point b (x, y) [m] along the straight path a -> b, port voltage
        V = V(b) - V(a) = -integral of E along the path. The path may start and end on copper (plane or a copper
        island left in the opening, i.e. a hole of the aperture region): only its part across the opening
        counts. E.g. a from the plane across the slot to b on a line that is an island of the opening (a line in
        a void of an outer-layer pour modelled as a plane): the dual of a gap port (decision 91). `width` [m]
        spreads the source current evenly over that width across the path (a strap like a gap port's bridge;
        0: a filament, whose inductance depends on the mesh).
        `deembed=True`, for a port across the gap at the end of a straight line: the series inductance of the strap and the
        capacitance of the line's open end are taken off, S refers to the end of the line (slotcal.py, decision 94). They are
        found from two auxiliary lines with the cross-section and the via rows of this one, which must be straight for the
        opening's width behind the end, or for `deembed=<length [m]>`."""
        names = ([q.name for q in self.lumped] + [q.name for q in self.ports] + [q["name"] for q in self.internal_ports]
                 + [q["name"] for q in self.slot_lumped])
        if name in names:
            raise ValueError(f"name {name!r} already used")
        self.internal_ports.append(dict(kind="slot", name=name, plane=plane, a=tuple(map(float, a)),
                                        b=tuple(map(float, b)), z_ref=float(z_ref), width=float(width), deembed=deembed))
        self._touch()
        return self

    def add_slot_lumped(self, name, a, b, plane, value, width=0.0):
        """Two-terminal component (value as for add_lumped: ohm, or e.g. "R 100", "C 1.5p", "L 2.2n") across a plane
        opening along the straight path a -> b, like add_slot_port: between a copper island of the opening and the
        plane, or between two islands (e.g. a 0201 between two line islands in a void). The dual of a lumped gap:
        a current V / Z flows across the path (decision 91). `width` as in add_slot_port."""
        names = ([q.name for q in self.lumped] + [q.name for q in self.ports] + [q["name"] for q in self.internal_ports]
                 + [q["name"] for q in self.slot_lumped])
        if name in names:
            raise ValueError(f"name {name!r} already used")
        self.slot_lumped.append(dict(name=name, plane=plane, a=tuple(map(float, a)), b=tuple(map(float, b)),
                                     value=value, width=float(width)))
        self._touch()
        return self

    def add_component(self, model, gaps):
        """Multi-port component (e.g. lumped.Touchstone or a .sNp path) across
        the named lumped gaps, in the model's port order (add those gaps with
        value=None)."""
        from .lumped import Touchstone

        if isinstance(model, str):
            model = Touchstone(model)
        names = [q.name for q in self.lumped]
        for n in gaps:
            if n not in names:
                raise ValueError(f"no lumped gap {n!r}")
        if getattr(model, "n", len(gaps)) != len(gaps):
            raise ValueError(f"{model} has {model.n} ports, {len(gaps)} gaps given")
        self.components.append((model, list(gaps)))
        return self

    def add_plane(self, name):
        """Declare a solid inner PEC plane of the Stackup (Stackup.planes)
        that vias may end on or connect to. Planes are not meshed."""
        if name not in self.planes:
            self.planes.append(name)
        self._touch()
        return self

    def add_aperture(self, plane, region, max_cell=None, edge_cell=None, size=None):
        """Opening (slot, keep-out) of any shape in a solid inner plane:
        `region` a shapely geometry [m]; `plane` a plane name, or (lower,
        upper) for a thick plane modelled by two planes at its faces with
        the same opening in both (a thin slot with PEC walls, see
        aperture.py). The opening carries magnetic-current unknowns on its
        own mesh: max_cell / edge_cell [m], default min(layout max_cell,
        2.5 x layout edge_cell) and half the layout edge_cell -- the slot
        field needs several cells across the opening (with the layout's
        0.3 mm cells a 0.6 mm slot under a CPW gap was 0.16 off in eps_eff). `size`: a graded
        cell-size field as in `mesh(size=)` (fine under the lines, coarse in wide openings)."""
        lo, hi = (plane, plane) if isinstance(plane, str) else tuple(plane)
        for p in (lo, hi):
            self.add_plane(p)
        self.apertures.append((lo, hi, region, max_cell, edge_cell, size))
        self._touch()
        return self

    def add_via(self, x, y, drill=0.3e-3, pad=None, name=None, top="top", bottom="gnd",
                connect=(), antipad=None, wall=None):
        """Via at (x, y) from layer `top` to layer `bottom` ("gnd": the ground
        plane; or an inner plane). Its pads are added to the copper of both
        layers (not to planes). `connect`: inner planes in between it is
        connected to (it passes the others through antipads of diameter
        `antipad`, modelled when given). `wall`: True: triangle meshes resolve the copper along its wall and the barrel
        gets 8 filaments instead of 4, as at an antipad (inductance within about 1 % instead of 1-8 %, 60 to 140 more unknowns
        per via). None (default): only for vias that short a line or a stub to ground (trimesh.find_shorts)."""
        v = Via((x, y), drill, pad, name, top, bottom, connect, antipad, wall=wall)
        self.vias.append(v)
        self._touch()
        return v

    def add_pour(self, region, clearance, via_pitch=None, via_drill=0.3e-3, via_pad=None,
                 via_offset=None, fill_pitch=None, layer="top", via_to="gnd"):
        """Copper pour (normally ground) over `region` (shapely geometry or a
        rectangle (x0, y0, x1, y1), metres) on `layer`. All other copper of
        that layer -- rectangles, polygons, port feed lines and via pads --
        is cut out of it with the given `clearance` when the layout is
        meshed, so ports added later are respected. With `via_pitch` a via
        fence is placed along every pour edge (and with `fill_pitch` a grid of
        vias inside), from the pour to `via_to` (default the ground plane);
        without vias the pour floats. Needs shapely."""
        if isinstance(region, (tuple, list)):
            from shapely.geometry import box

            region = box(*region)
        self.pours.append(Pour(region, clearance, via_pitch, via_drill, via_pad, via_offset,
                               fill_pitch, layer, via_to))
        self._touch()
        self._pour_cache = None
        return self

    def layer_names(self):
        """Metal layers used, in order of first appearance."""
        names = list(self.rect_layers) + list(self.poly_layers) + [p.layer for p in self.pours]
        names += [n for v in self.vias for n in v.pad_layers()]
        names += [p.via_to for p in self.pours if p.via_to != "gnd" and (p.via_pitch or p.fill_pitch)]
        return [n for n in dict.fromkeys(names) if n not in self.planes]

    def resolved_pours(self):
        """[(geometry, vias), ...] of every pour against the current copper
        of its layer."""
        key = (len(self.rects), len(self.polys), len(self.vias), len(self.pours))
        cache = getattr(self, "_pour_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        out = []
        if self.pours:
            import shapely
            from shapely.geometry import Point, box

            for p in self.pours:
                sig = [box(*r) for k, (r, n) in enumerate(zip(self.rects, self.rect_layers))
                       if n == p.layer and k not in self.ground_rects]
                sig += [g for k, (g, n) in enumerate(zip(self.polys, self.poly_layers))
                        if n == p.layer and k not in self.ground_polys]
                gnd_xy = {v.xy for pt in self.ports for v in pt.ground_vias()}
                sig += [Point(v.xy).buffer(v.pad / 2, quad_segs=8) for v in self.vias
                        if p.layer in v.pad_layers() and v.xy not in gnd_xy]
                out.append(p.resolve(shapely.union_all(sig) if sig else None))
        self._pour_cache = (key, out)
        return out

    def all_vias(self):
        """Explicit vias plus the stitching vias of every pour."""
        return list(self.vias) + [v for _, vs in self.resolved_pours() for v in vs]

    def add_polygon(self, geom, layer="top"):
        """Add arbitrary copper (shapely Polygon/MultiPolygon, metres). Axis-
        aligned edges become grid lines; other edges are meshed as a
        staircase at the grid resolution."""
        if not geom.is_empty:
            self.polys.append(geom)
            self.poly_layers.append(layer)
            self._touch()
        return self

    def _poly_union(self, layer=None):
        """Union of polygons and pours of one layer (all layers for None);
        via pads are handled in contains()."""
        resolved = self.resolved_pours()
        if not hasattr(self, "_unions") or getattr(self, "_unions_src", None) is not resolved:
            self._unions, self._unions_src = {}, resolved
        if layer in self._unions:
            return self._unions[layer]
        geoms = [g for g, n in zip(self.polys, self.poly_layers) if layer is None or n == layer]
        geoms += [g for (g, _), p in zip(resolved, self.pours) if layer is None or p.layer == layer]
        u = None
        if geoms:
            import shapely

            u = shapely.union_all(geoms)
            shapely.prepare(u)
        self._unions[layer] = u
        return u

    def add_port(self, name, ref, direction, width, length, **kw):
        p = Port(name, tuple(ref), direction, width, length, **kw)
        self.ports.append(p)
        if p.aligned:
            self.add_rect(*p.rect(), layer=p.layer)
        else:
            from shapely.geometry import Polygon

            self.add_polygon(Polygon(p.corners()), layer=p.layer)
        # GCPW: side grounds are ground copper (pours join them instead of
        # clearing around them) with their fence vias
        for c in p.ground_strips():
            if p.aligned:
                xs, ys = zip(*c)
                self.ground_rects.add(len(self.rects))
                self.add_rect(min(xs), min(ys), max(xs), max(ys), layer=p.layer)
            else:
                from shapely.geometry import Polygon

                self.ground_polys.add(len(self.polys))
                self.add_polygon(Polygon(c), layer=p.layer)
        for v in p.ground_vias():
            self.vias.append(v)
        self._touch()
        return p

    def bbox(self):
        r = [tuple(q) for q in self.rects]
        u = self._poly_union()
        if u is not None:
            r.append(u.bounds)
        for v in self.all_vias():
            r.append((v.xy[0] - v.pad / 2, v.xy[1] - v.pad / 2,
                      v.xy[0] + v.pad / 2, v.xy[1] + v.pad / 2))
        r = np.array(r)
        return r[:, 0].min(), r[:, 1].min(), r[:, 2].max(), r[:, 3].max()

    def contains(self, x, y, layer=None):
        """Points inside the copper of `layer` (None: of any layer)."""
        inside = np.zeros(np.broadcast(x, y).shape, bool)
        for (x0, y0, x1, y1), n in zip(self.rects, self.rect_layers):
            if layer is None or n == layer:
                inside |= (x > x0) & (x < x1) & (y > y0) & (y < y1)
        u = self._poly_union(layer)
        if u is not None:
            import shapely

            inside |= shapely.contains_xy(u, x, y)
        # via pads are round copper that adds no grid lines
        for v in self.all_vias():
            if layer is None or layer in v.pad_layers():
                inside |= (x - v.xy[0]) ** 2 + (y - v.xy[1]) ** 2 < (v.pad / 2) ** 2
        return inside

    def polygon_grid_coords(self, tol):
        """x of vertical and y of horizontal polygon edges (all layers)."""
        xs, ys = [], []
        u = self._poly_union()
        if u is None:
            return xs, ys
        for p in getattr(u, "geoms", [u]):
            if p.geom_type != "Polygon":
                continue
            for ring in [p.exterior, *p.interiors]:
                c = np.asarray(ring.coords)
                d = np.diff(c, axis=0)
                xs.extend(c[:-1][np.abs(d[:, 0]) < tol, 0])
                ys.extend(c[:-1][np.abs(d[:, 1]) < tol, 1])
        return xs, ys

    def mesh(self, max_cell, edge_cell=None, snap=None, kind="grid", min_angle=20.0, max_aspect=5.0, like=None,
             size=None, edge_growth=EDGE_GROWTH):
        """Mesh the layout.

        max_cell   : largest cell size [m]
        edge_cell  : if given, resolve the edge current singularity with
                     lines this far inside (grid: and outside) every edge
        snap       : grid: polygon edge coordinates closer than this to an
                     existing grid line are merged into it (default max_cell/4)
        kind       : "grid" (tensor grid, Manhattan staircase) or "tri"
                     (unstructured, exact polygons, local refinement; needs
                     the `triangle` package, see trimesh.py)
        min_angle  : tri: smallest triangle angle [deg] in the interior
        max_aspect : tri: cell aspect ratio in the edge band (edge cells are
                     edge_cell wide and up to max_aspect * edge_cell long)
        size       : tri: graded interior, a callable points (n, 2) [m] -> largest
                     cell size there [m] (capped by max_cell), e.g.
                     trimesh.graded_size(signal_copper, 0.15e-3, 0.8e-3): fine
                     near the lines, coarse in the far pour (decision 38)
        like       : tri: a Mesh of a slightly different version of this layout;
                     its triangles are re-used with the nodes moved to follow
                     the copper (morph.py: smooth S against geometry changes in
                     tuning loops). Falls back to a fresh mesh when the layouts
                     do not correspond; m.morphed tells which. Keeps the
                     edge_growth of that mesh.
        edge_growth: edge correction (edgefix.py, decision 68): the edges of
                     the meshed copper and plane openings are moved outwards
                     by this fraction of their edge cells, which takes most of
                     the 1-7 % error of the line impedance away. 0: copper
                     meshed exactly as drawn.
        """
        if kind == "tri":
            from .trimesh import find_shorts

            find_shorts(self)
        if kind == "tri" and like is not None:
            from .morph import morph_mesh

            m = morph_mesh(like, self)
            if m is not None:
                for v, w in zip(self.vias, like.layout.vias):  # as the triangles were made for
                    v.auto_wall = getattr(w, "auto_wall", False)
                m.morphed = True
                m.cells = getattr(like, "cells", None)
                return m
        if kind == "tri":
            m = Mesh.from_layout_tri(self, max_cell, edge_cell, min_angle, max_aspect, size=size, edge_growth=edge_growth)
            m.morphed = False
        elif kind == "grid":
            if not self.layer_names():
                raise ValueError("no copper to mesh (only plane openings and vias): use kind='tri'")
            m = Mesh.from_layout(self, max_cell, edge_cell, snap, edge_growth)
        else:
            raise ValueError("kind must be 'grid' or 'tri'")
        m.cells = dict(max_cell=max_cell, edge_cell=edge_cell, kind=kind, min_angle=min_angle, max_aspect=max_aspect,
                       edge_growth=edge_growth)
        if self.apertures:
            parts = {}  # planes -> [cell sizes, region]: openings of one plane with the same cells are meshed as one
            for lo, hi, region, mc, ec, *sz in self.apertures:
                if ec is None:
                    ec = 0.5 * edge_cell if edge_cell else None
                if mc is None:
                    mc = min(max_cell, 2.5 * edge_cell) if edge_cell else max_cell
                cells = (mc, ec, sz[0] if sz else None)
                here = parts.setdefault((lo, hi), [])
                for p in here:
                    if p[0] == cells:
                        p[1] = p[1].union(region)
                        break
                    if p[1].distance(region) == 0 and p[1].intersection(region).length > 0:
                        raise ValueError(f"openings of plane {lo!r} with different cell sizes overlap or share an edge: give them "
                                         "as one opening (size= grades its cells)")
                else:
                    here.append([cells, region])
            groups = []
            for planes, here in parts.items():
                how = dict(kind=kind, min_angle=min_angle, max_aspect=max_aspect, edge_growth=edge_growth)
                groups.append(dict(planes=planes, mesh=_opening_mesh(here, how), parts=here, how=how))
            m.set_apertures(groups)
        return m


def _opening_mesh(parts, how, barrels=()):
    """Mesh of the openings of one plane, parts: [((max_cell, edge_cell, size), region), ...]. barrels: (centre, radius) of the
    islands of `Mesh.cut_barrels`."""
    meshes = []
    for (mc, ec, size), region in parts:
        sub = Layout()
        sub.add_polygon(region, layer="aperture")
        sub.barrel_rims = list(barrels)
        meshes.append(sub.mesh(mc, ec, None, size=size, **how))
    return meshes[0] if len(meshes) == 1 else Mesh.joined(meshes)


def _grid_lines(fixed, refine, lo, hi, max_cell, tol):
    c = np.unique(np.round(np.concatenate([fixed, refine]) / tol) * tol)
    c = c[(c >= lo - tol) & (c <= hi + tol)]
    out = [c[0]]
    for a, b in zip(c[:-1], c[1:]):
        n = int(np.ceil((b - a) / max_cell - 1e-9))
        out.extend(np.linspace(a, b, n + 1)[1:])
    return np.array(out)


class Mesh:
    """Triangles of all metal layers on one shared tensor grid. Each layer
    has its own nodes, so RWG edges never join triangles of different
    layers; `tri_layer` indexes `layer_names`."""

    def __init__(self, nodes, tris, layout=None, xg=None, yg=None, tri_layer=None,
                 layer_names=("top",), port_cuts=None, box_snap=0.0, edge_growth=0.0):
        self.nodes = np.array(nodes, float)
        self.tris = np.asarray(tris, int)
        self.layout = layout
        self.xg, self.yg = xg, yg
        self.port_cuts = port_cuts or {}  # unstructured: port name -> cut positions s
        self.layer_names = list(layer_names)
        self.tri_layer = (np.zeros(len(self.tris), int) if tri_layer is None
                          else np.asarray(tri_layer, int))
        self.box = getattr(layout, "box", None)
        if self.box is not None:
            self._snap_to_box(box_snap)
        self.edge_growth, drawn = edge_growth, self.nodes
        self.edge_shift = 0.0  # farthest node move
        if len(drawn):  # no copper at all: only plane openings and vias (decision 91)
            self.nodes = grow_edges(drawn, self.tris, self.tri_layer, layout, max(box_snap, 1e-6 * np.ptp(drawn, 0).max()), edge_growth)
            self.edge_shift = 1.001 * np.sqrt(((self.nodes - drawn) ** 2).sum(1).max())
        self._thicken(dict(getattr(layout, "thick", {}) or {}))
        self._geometry()
        self._rwg()
        self.edge_layer = self.tri_layer[self.tp]
        self.planes = list(getattr(layout, "planes", []))
        self._vias(layout.all_vias() if layout is not None else [])

    @classmethod
    def joined(cls, meshes, layers=False):
        """One mesh of several separate ones, in their order (nodes, triangles and RWG functions); layers: each on a layer of its own."""
        at = np.cumsum([0] + [len(m.nodes) for m in meshes])
        tl = np.repeat(np.arange(len(meshes)) if layers else np.zeros(len(meshes), int), [len(m.tris) for m in meshes])
        return cls(np.vstack([m.nodes for m in meshes]), np.vstack([m.tris + a for m, a in zip(meshes, at)]), tri_layer=tl,
                   layer_names=[str(i) for i in range(len(meshes))] if layers else ("aperture",))

    @classmethod
    def from_layout(cls, layout, max_cell, edge_cell=None, snap=None, edge_growth=0.0):
        x0, y0, x1, y1 = layout.bbox()
        tol = 1e-9 * max(x1 - x0, y1 - y0)
        fx = [c for r in layout.rects for c in (r[0], r[2])]
        fy = [c for r in layout.rects for c in (r[1], r[3])]
        for p in layout.ports:
            if not p.aligned:
                raise ValueError(f"port {p.name}: oblique feeds need mesh(kind='tri')")
            (fx if p.axis == 0 else fy).extend([p.coord(0), p.coord(p.s_gap)])
        for p in layout.lumped:  # internal ports: their gap is a grid line
            if not p.aligned:
                raise ValueError(f"lumped {p.name}: oblique bridges need mesh(kind='tri')")
            (fx if p.axis == 0 else fy).extend([p.coord(0), p.coord(p.s_gap), p.coord(p.length)])
        # polygon edges: merged into existing lines if closer than snap
        snap = 0.25 * max_cell if snap is None else snap
        px, py = layout.polygon_grid_coords(1e3 * tol)
        for f, extra in ((fx, px), (fy, py)):
            for c in sorted(extra):
                if not f or np.min(np.abs(np.asarray(f) - c)) > snap:
                    f.append(c)
        rx, ry = [], []
        if edge_cell:
            rx = [c + d for c in fx for d in (-edge_cell, edge_cell)]
            ry = [c + d for c in fy for d in (-edge_cell, edge_cell)]
            # only keep refinement lines that don't create slivers
            rx = [c for c in rx if np.min(np.abs(np.array(fx) - c)) > 0.5 * edge_cell]
            ry = [c for c in ry if np.min(np.abs(np.array(fy) - c)) > 0.5 * edge_cell]
        xg = _grid_lines(fx, rx, x0, x1, max_cell, tol)
        yg = _grid_lines(fy, ry, y0, y1, max_cell, tol)

        xc = 0.5 * (xg[1:] + xg[:-1])
        yc = 0.5 * (yg[1:] + yg[:-1])
        XC, YC = np.meshgrid(xc, yc, indexing="ij")
        names = layout.layer_names() or ["top"]
        nxy = len(xg) * len(yg)
        tris, tl = [], []
        for li, name in enumerate(names):
            ii, jj = np.nonzero(layout.contains(XC, YC, name))
            nid = lambda i, j: li * nxy + i * len(yg) + j  # noqa: E731
            a, b = nid(ii, jj), nid(ii + 1, jj)
            c, d = nid(ii + 1, jj + 1), nid(ii, jj + 1)
            # alternate the diagonal in a checkerboard to avoid a directional bias
            flip = (ii + jj) % 2 == 1
            t1 = np.where(flip[:, None], np.stack([a, b, d], 1), np.stack([a, b, c], 1))
            t2 = np.where(flip[:, None], np.stack([b, c, d], 1), np.stack([a, c, d], 1))
            tris += [t1, t2]
            tl += [np.full(2 * ii.size, li)]
        tris = np.concatenate(tris)
        used, inv = np.unique(tris, return_inverse=True)
        X, Y = np.meshgrid(xg, yg, indexing="ij")
        nodes = np.stack([np.tile(X.ravel(), len(names))[used],
                          np.tile(Y.ravel(), len(names))[used]], 1)
        tris, tl = inv.reshape(tris.shape), np.concatenate(tl)
        return cls(nodes, tris, layout, xg, yg, tl, names, edge_growth=edge_growth)

    @classmethod
    def from_layout_tri(cls, layout, max_cell, edge_cell=None, min_angle=20.0, max_aspect=5.0, size=None, edge_growth=0.0):
        """Unstructured mesh (see trimesh.py): structured port feeds (any
        direction), anisotropic edge bands with aspect <= max_aspect,
        constrained Delaunay interior with all angles >= min_angle."""
        from .trimesh import triangulate_layout

        nodes, tris, tl, names, cuts = triangulate_layout(layout, max_cell, edge_cell, min_angle,
                                                          max_aspect, size=size)
        e = edge_cell
        s_edge = min(max_cell, max_aspect * e) if e else max_cell
        raw = dict(nodes=np.array(nodes, float), tris=np.array(tris, int), tri_layer=np.array(tl, int),
                   names=list(names), cuts=dict(cuts), snap=0.05 * min(e or max_cell, s_edge))
        m = cls(nodes, tris, layout, None, None, tl, names, cuts, box_snap=2 * raw["snap"], edge_growth=edge_growth)
        m._raw = raw  # pre-thickening triangulation, for morph.morph_mesh (Layout.mesh(like=...))
        return m

    def quality(self):
        """(smallest angle [deg], largest aspect ratio R / 2r) over all
        triangles; an equilateral triangle has aspect ratio 1."""
        v = self.verts
        a, b, c = (np.linalg.norm(v[:, (i + 1) % 3] - v[:, (i + 2) % 3], axis=1) for i in range(3))
        cosA = np.clip((b * b + c * c - a * a) / (2 * b * c), -1, 1)
        cosB = np.clip((a * a + c * c - b * b) / (2 * a * c), -1, 1)
        ang = np.degrees(np.arccos(np.stack([cosA, cosB], 1)))
        ang = np.concatenate([ang, 180 - ang.sum(1, keepdims=True)], 1)
        s = 0.5 * (a + b + c)
        ar = a * b * c / (8 * (s - a) * (s - b) * (s - c))
        return float(ang.min()), float(ar.max())

    # -------------------------------------------------------------- geometry
    def _thicken(self, thick):
        """Thick metal (Layout.add_thickness): copy the triangles of each
        thick layer onto its twin level (new nodes, same coordinates and
        vertex order). self.twin_layer[li] = twin index or -1."""
        self.twin_layer = -np.ones(len(self.layer_names) + len(thick), int)
        self.twin_tri = None
        for base, twin in thick.items():
            if base not in self.layer_names:
                raise ValueError(f"thick metal: layer {base!r} has no copper")
            if twin in self.layer_names:
                raise ValueError(f"thick metal: twin level {twin!r} has copper of its own")
            li, lj = self.layer_names.index(base), len(self.layer_names)
            self.layer_names.append(twin)
            T = np.nonzero(self.tri_layer == li)[0]
            used, inv = np.unique(self.tris[T], return_inverse=True)
            if self.twin_tri is None:
                self.twin_tri = -np.ones(len(self.tris), int)
            self.twin_tri = np.r_[self.twin_tri, -np.ones(T.size, int)]
            self.twin_tri[T] = len(self.tris) + np.arange(T.size)
            self.tris = np.vstack([self.tris, len(self.nodes) + inv.reshape(-1, 3)])
            self.nodes = np.vstack([self.nodes, self.nodes[used]])
            self.tri_layer = np.r_[self.tri_layer, np.full(T.size, lj)]
            self.twin_layer[li] = lj
        self.twin_layer = self.twin_layer[:len(self.layer_names)]

    def _snap_to_box(self, snap):
        """Nodes within `snap` of a box wall go exactly onto it; copper outside the box is an error."""
        x0, y0, x1, y1 = self.box
        tol = max(snap, 1e-6 * min(x1 - x0, y1 - y0))
        for ax, walls in ((0, (x0, x1)), (1, (y0, y1))):
            for w in walls:
                on = np.abs(self.nodes[:, ax] - w) <= tol
                self.nodes[on, ax] = w
            if self.nodes[:, ax].min() < walls[0] or self.nodes[:, ax].max() > walls[1]:
                raise ValueError("copper (or a via pad / feed) reaches outside the shielding box")

    def _geometry(self):
        v = self.nodes[self.tris]  # (Nt,3,2)
        e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
        cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        # enforce counter-clockwise ordering
        cw = cross < 0
        self.tris[cw] = self.tris[cw][:, [0, 2, 1]]
        self.verts = self.nodes[self.tris]
        self.area = 0.5 * np.abs(cross)
        self.centroid = self.verts.mean(1)

    def _rwg(self):
        nt = len(self.tris)
        # local edge i is opposite local vertex i
        loc = [(1, 2), (2, 0), (0, 1)]
        pairs = np.concatenate([np.sort(self.tris[:, list(e)], 1) for e in loc])
        tri_id = np.tile(np.arange(nt), 3)
        loc_id = np.repeat(np.arange(3), nt)
        key = pairs[:, 0] * len(self.nodes) + pairs[:, 1]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        same = ks[1:] == ks[:-1]
        if np.any(same[1:] & same[:-1]):
            raise ValueError("non-manifold edge (more than two triangles)")
        i0 = order[:-1][same]
        i1 = order[1:][same]
        self.edge_nodes = pairs[i0]
        self.tp, self.vp = tri_id[i0], loc_id[i0]
        self.tm, self.vm = tri_id[i1], loc_id[i1]
        # thick metal: one side-wall basis per copper edge of a thick layer, a
        # "bent RWG" from the boundary triangle on the layer (T+) over the
        # wall to its copy on the twin level (T-); the vertical wall current
        # is added by the solver (wall_impedance)
        nw = 0
        if self.twin_tri is not None:
            single = np.ones(ks.size, bool)
            single[1:] &= ~same
            single[:-1] &= ~same
            bd = order[single]
            bd = bd[self.twin_tri[tri_id[bd]] >= 0]
            nw = bd.size
            self.edge_nodes = np.vstack([self.edge_nodes, pairs[bd]])
            self.tp, self.vp = np.r_[self.tp, tri_id[bd]], np.r_[self.vp, loc_id[bd]]
            self.tm, self.vm = np.r_[self.tm, self.twin_tri[tri_id[bd]]], np.r_[self.vm, loc_id[bd]]
        # shielding box: copper edges on a side wall carry a half RWG, current into the wall (its image completes it)
        nx = 0
        if self.box is not None:
            single = np.ones(ks.size, bool)
            single[1:] &= ~same
            single[:-1] &= ~same
            bd = order[single]
            P = self.nodes[pairs[bd]]  # (n, 2, 2)
            on = np.zeros(bd.size, bool)
            for ax, w in ((0, self.box[0]), (1, self.box[1]), (0, self.box[2]), (1, self.box[3])):
                on |= np.all(P[:, :, ax] == w, axis=1)
            bd = bd[on]
            nx = bd.size
            self.edge_nodes = np.vstack([self.edge_nodes, pairs[bd]])
            self.tp, self.vp = np.r_[self.tp, tri_id[bd]], np.r_[self.vp, loc_id[bd]]
            self.tm, self.vm = np.r_[self.tm, tri_id[bd]], np.r_[self.vm, loc_id[bd]]
        d = self.nodes[self.edge_nodes[:, 1]] - self.nodes[self.edge_nodes[:, 0]]
        self.edge_len = np.hypot(d[:, 0], d[:, 1])
        self.edge_mid = 0.5 * (self.nodes[self.edge_nodes[:, 0]] + self.nodes[self.edge_nodes[:, 1]])
        self.n_basis = len(self.tp)
        self.wall = np.zeros(self.n_basis, bool)  # side-wall bases (thick metal)
        self.wall[self.n_basis - nw - nx:self.n_basis - nx] = True
        self.n_walls = nw
        self.on_box = np.zeros(self.n_basis, bool)  # half RWGs on the shielding box's walls (T- = T+)
        self.on_box[self.n_basis - nx:] = True

        # per-triangle view: basis index / sign of the edge opposite vertex i
        self.tri_basis = -np.ones((nt, 3), int)
        self.tri_sign = np.zeros((nt, 3))
        idx = np.arange(self.n_basis)
        self.tri_basis[self.tp, self.vp] = idx
        self.tri_sign[self.tp, self.vp] = 1.0
        two = ~self.on_box
        self.tri_basis[self.tm[two], self.vm[two]] = idx[two]
        self.tri_sign[self.tm[two], self.vm[two]] = -1.0

    def _vias(self, vias, whole=None):
        """Find, for every via, the triangles inside its hole on every layer
        that has copper there (at least the mesh cell containing its centre).
        assign_levels() then splits vias into vertical segments. whole: attachment of the barrel each filament belongs to
        (split_barrels), used on a layer without copper under the filament itself."""
        self.vias = list(vias)
        if whole is None:
            if getattr(self, "whole_vias", None) != self.vias:
                self._overlaps_told = set()
            self.whole_vias = self.vias  # as drawn; split_barrels replaces self.vias by filaments
        self.via_attach = []
        for i, v in enumerate(self.vias):
            att = {}
            for li, name in enumerate(self.layer_names):
                t = self._attach(v, li, None if whole is None else self.barrels[i])
                if t.size:
                    att[name] = t
                elif whole is not None and name in whole[i]:
                    att[name] = whole[i][name]
            for n in v.pad_layers():
                if n in self.layer_names and n not in att:
                    x, y = v.xy
                    raise ValueError(f"via at ({x * 1e3:.4g}, {y * 1e3:.4g}) mm: no meshed copper "
                                     f"on layer {n}")
            self.via_attach.append(att)
        if whole is None:
            self.warn_overlapping_vias()
        # provisional order; Solver re-assigns with the stack order
        self.assign_levels(self.layer_names + self.planes)

    def warn_overlapping_vias(self, order=None):
        """Warn about vias as drawn whose barrels overlap over part of their height; returns the new pairs (i, j).

        order : stack order (bottom to top) as in assign_levels. Without it only pairs that overlap in any stack are found:
        the same two layers, or both down to the ground plane. Stacked vias (one ends where the next begins) do not count.
        Each pair is told once per mesh."""
        vias = getattr(self, "whole_vias", self.vias)
        if len(vias) < 2:
            return []
        from scipy.spatial import cKDTree

        rank = None if order is None else {"gnd": -1, **{n: i for i, n in enumerate(order)}}
        xy, r = np.array([v.xy for v in vias]), np.array([0.5 * v.drill for v in vias])

        def share(a, b):
            if {a.top, a.bottom} == {b.top, b.bottom} or "gnd" in {a.top, a.bottom} & {b.top, b.bottom}:
                return True
            if rank is None or any(n not in rank for v in (a, b) for n in (v.top, v.bottom)):
                return False
            (a0, a1), (b0, b1) = (sorted((rank[v.top], rank[v.bottom])) for v in (a, b))
            return max(a0, b0) < min(a1, b1)

        told, new = getattr(self, "_overlaps_told", set()), []
        for i, j in sorted(cKDTree(xy).query_pairs(2 * r.max())):
            d = float(np.hypot(*(xy[i] - xy[j])))
            if d < (r[i] + r[j]) * (1 - 1e-6) and (i, j) not in told and share(vias[i], vias[j]):
                new.append((i, j, d))
        self._overlaps_told = told | {(i, j) for i, j, _ in new}
        if new:
            def text(i, j, d):
                a, b = (f"via {k}{f' {vias[k].name!r}' if vias[k].name else ''} ({xy[k, 0] * 1e3:.4g}, {xy[k, 1] * 1e3:.4g}) mm, "
                        f"drill {2e3 * r[k]:.3g} mm" for k in (i, j))
                return f"{a} and {b}: " + ("same position" if d < 1e-9 else f"{d * 1e3:.3g} mm apart")

            warnings.warn(f"vias overlap ({len(new)} pair{'s' if len(new) > 1 else ''}): " + "; ".join(text(*q) for q in new[:5])
                          + (f"; and {len(new) - 5} more" if len(new) > 5 else "") + ". The solver takes them as separate barrels, so the result can be far off; "
                          "keep one of each pair or move them apart", stacklevel=2)
        return [(i, j) for i, j, _ in new]

    WALL_BAND = 0.13  # half width of the band round the wall of a barrel in an antipad where its current enters the copper, in radii

    def _quarter(self, v, on, barrel):
        """The quarter of the barrel's square (trimesh.SQUARES) that belongs to one of its four filaments, else none."""
        from .trimesh import SQUARES

        (bx, by), a = barrel[1:]
        for r in SQUARES:
            c = np.abs(self.centroid - (bx, by)).sum(1)
            t = np.nonzero(on & (c < r * a))[0]
            if abs(self.area[t].sum() - 2 * (r * a) ** 2) > 0.2 * a * a:  # corners may have moved a little when points were merged
                continue
            d = self.centroid[t] - (bx, by)
            t = t[np.sum(d * np.sign(np.array(v.xy) - (bx, by)), 1) >= 0.999 * np.abs(d).sum(1)]
            if abs(self.area[t].sum() - 0.5 * (r * a) ** 2) < 0.1 * a * a:
                return t
        return np.zeros(0, int)

    def _attach(self, v, li, barrel=None):
        """Triangles of layer li that take the current of via v. barrel (split_barrels): (barrel, axis, radius) of a filament;
        in a barrel that passes an antipad or ends in a port's hole it is its sector of a narrow band along the wall."""
        on = self.tri_layer == li
        c = self.centroid
        x, y = v.xy
        if barrel is not None and barrel[2] > 0.5 * v.drill and (
                self.whole_vias[barrel[0]].has_antipad or self.whole_vias[barrel[0]].resolved or any(k == barrel[0] for k, _ in getattr(self, "barrels_cut", ()))):
            (bx, by), r = barrel[1:]
            p, ref = (c[:, 0] - bx) + 1j * (c[:, 1] - by), (x - bx) + 1j * (y - by)
            t = np.nonzero(on & (np.abs(np.abs(p) - r) <= self.WALL_BAND * r))[0]
            t = t[np.abs(np.angle(p[t] / ref)) <= np.pi * 0.5 * v.drill / r * (1 + 1e-9)]
            if t.size:
                return t
        if barrel is not None and barrel[2] > 0.5 * v.drill and self.xg is None:
            t = self._quarter(v, on, barrel)
            if t.size:
                return t
        d2 = (c[:, 0] - x) ** 2 + (c[:, 1] - y) ** 2
        t = np.nonzero(on & (d2 < (v.drill / 2) ** 2))[0]
        if t.size == 0:
            t = self._containing_cell(x, y)
            t = t[on[t]]
        return t

    def split_barrels(self, n=4, which=None):
        """Model every via as `n` parallel filaments on its barrel wall (radius drill / (2 n) each: together they have
        the inductance of the barrel), so the current may differ round the barrel. A single filament carries one
        uniform current; the real barrel under a through line also carries current down its near side and up its far
        side, which raises the coupling past the via (shunt via, 0.3 mm in a 0.56 mm line on 0.254 mm: 11 % in
        inductance). Costs n - 1 more unknowns per segment; meant for full-wave vias, and done by the Solver itself with
        vias="auto" (n = 4, on this mesh object; whole_vias keeps the vias as drawn). n = 4 is converged on a
        fine mesh and within 8 % of it with cells as large as the drill; more filaments need cells below drill / 6.
        At an antipad the filaments share one frill of the barrel's radius: the barrel is one conductor, so they have the
        same voltage to the plane and only their total current must continue. There vias="auto" takes 8: the capacitance of the barrel
        to the planes is 1 % high with 4 and 0.2 % with 8 (decision 67). Their current enters the copper in a band along the barrel's
        wall, each in its own sector. Not for via ports without a hole. Call it before making the Solver. n: one number, or one per via (1: not split).
        which: bool per via, those to split (default all)."""
        ns = [int(n)] * len(self.vias) if np.ndim(n) == 0 else [int(q) for q in n]
        which = [q > 1 for q in ns] if which is None else list(which)
        if min((q for q, w in zip(ns, which) if w), default=n if np.ndim(n) == 0 else 3) < 3:
            raise ValueError("split_barrels needs at least 3 filaments")
        if any(q["kind"] == "via" and which[q["via"]] and not q.get("hole") for q in getattr(self.layout, "internal_ports", [])):
            raise NotImplementedError("split_barrels: via ports without a hole")
        if getattr(self, "barrel_split", 1) != 1:
            raise ValueError("barrels are already split")
        out, self.barrels = [], []
        attach = self.via_attach
        for g, v in enumerate(self.vias):
            if not which[g]:
                self.barrels.append((g, v.xy, 0.5 * v.drill))
                out.append(v)
                continue
            n = ns[g]
            for k in range(n):
                self.barrels.append((g, v.xy, 0.5 * v.drill))
                p = 2 * np.pi * (k + 0.5) / n
                xy = (v.xy[0] + 0.5 * v.drill * np.cos(p), v.xy[1] + 0.5 * v.drill * np.sin(p))
                out.append(Via(xy, v.drill / n, v.drill / n, v.name, v.top, v.bottom, v.connect, v.antipad))
        self.barrel_split = max([q for q, w in zip(ns, which) if w], default=1)
        self._vias(out, [attach[g] for g, _, _ in self.barrels])
        return self

    def unsplit_barrels(self):
        """Copy of this mesh with every via as one filament again (the mesh itself stays as it is)."""
        import copy

        m = copy.copy(self)
        if getattr(self, "barrel_split", 1) != 1:
            m.barrels, m.barrel_split, m.auto_split = None, 1, False
            if hasattr(self, "ap_groups"):
                m.ap_groups = [dict(g) for g in self.ap_groups]  # each mesh counts its own unknowns: `off`
            m._vias(self.whole_vias)
        return m

    def assign_levels(self, order):
        """Split vias into vertical segments for a stack order (metal layer
        and inner plane names, bottom to top; "gnd" is below all of them).

        Unknown n_basis + k is the current of segment k flowing DOWN. It
        leaves the triangles of its upper layer with a uniform charge
        density (or in the shares `via_share` of a subclass, which come with
        the segment) and arrives in those of its lower layer (nothing for the
        ground plane or an inner plane): a half-RWG at each end, joined by
        the vertical current (a segment between two planes has no charge at
        all). The rest of each pad is ordinary RWG copper, so the horizontal
        current reaches the via wall. A segment may cross planes (antipads);
        its vertical current then runs through several stack sections.

        A via port with a hole: a frill node in the plane the via ends on,
        with one side only (`sides`) and the field of a coax's TEM wave,
        and a segment of no length from the node into the port, whose
        unknown is the port current."""
        holes = {}
        for q in getattr(getattr(self, "layout", None), "internal_ports", []):
            if q["kind"] == "via" and q.get("hole"):
                holes.setdefault(q["via"], {})[q["at"]] = q
        rank = {n: i for i, n in enumerate(order)}
        rank["gnd"] = -1
        self.via_segments = []
        self.frills = []  # antipad frill nodes: one unknown each, after the via segments
        split = getattr(self, "barrels", None)  # split_barrels: (barrel, axis, radius) of every filament
        shared = {}  # (barrel, plane) -> its frill
        port_seg = []
        n_fil = {} if split is None else dict(zip(*np.unique([g for g, _, _ in split], return_counts=True)))
        for k, (v, att) in enumerate(zip(self.vias, self.via_attach)):
            g, xy, rad = (k, v.xy, 0.5 * v.drill) if split is None else split[k]
            share = self.via_share[k] if hasattr(self, "via_share") else {}
            whole = n_fil.get(g, 1) == 1
            for n in (v.top, v.bottom) + v.connect:
                if n not in rank:
                    raise ValueError(f"via layer {n!r} is not in the stack order {order}")
            for n in v.connect:
                if n not in self.planes:
                    raise ValueError(f"via connects to {n!r}, which is not a declared plane")
            hi, lo = sorted((rank[v.top], rank[v.bottom]), reverse=True)
            # split points: attached copper, connected planes, and planes passed
            # through a modelled antipad (a frill node there, see antipad.py)
            frill_at = {n for n in order if lo < rank[n] < hi and n in self.planes
                        and n not in v.connect and v.antipad_at(n) is not None}
            conn = [n for n in order if lo < rank[n] < hi
                    and (n in att or n in v.connect or n in frill_at)]
            conn = [order[hi]] + sorted(conn, key=lambda n: -rank[n]) + [order[lo] if lo >= 0 else "gnd"]
            first = len(self.via_segments)
            for a, b in zip(conn[:-1], conn[1:]):
                if a in frill_at:  # the segment below a frill node
                    fr = shared[g, a]
                    k0 = len(self.via_segments)
                    fr["seg_low"] = k0 if whole else (fr["seg_low"] or []) + [k0]
                self.via_segments.append(dict(via=k, top=a, bottom=b, top_tris=att.get(a), bottom_tris=att.get(b),
                                              top_share=share.get(a), bottom_share=share.get(b)))
                if b in frill_at:
                    k0 = len(self.via_segments) - 1
                    if (g, b) in shared:  # another filament of the same barrel
                        shared[g, b]["seg_up"].append(k0)
                        continue
                    shared[g, b] = dict(via=k, plane=b, seg_up=k0 if whole else [k0],
                                        seg_low=None, a=rad, b=0.5 * v.antipad_at(b), xy=xy, nr=FRILL_RINGS)
                    self.frills.append(shared[g, b])
            for n, q in holes.get(g, {}).items():
                up = n == conn[-1]  # the via stands on the plane (else it hangs from it)
                k0 = len(self.via_segments) - 1 if up else first
                if (g, n) in shared:
                    shared[g, n]["seg_up" if up else "seg_low"].append(k0)
                    continue
                port_seg.append((g, n, k, up, k0 if whole else [k0], rad, 0.5 * q["hole"], xy, q["name"]))
                shared[g, n] = {"seg_up" if up else "seg_low": port_seg[-1][4]}
        for g, n, k, up, own, rad, b, xy, name in port_seg:  # after all barrels
            kp = len(self.via_segments)
            self.via_segments.append(dict(via=k, top=n, bottom=n, top_tris=None, bottom_tris=None, port=name))
            self.frills.append(dict(via=k, plane=n, seg_up=own if up else kp, seg_low=kp if up else own, a=rad, b=b, xy=xy,
                                    nr=1, sides=(1,) if up else (-1,)))
        self.level_order = list(order)
        self.n_vias = len(self.via_segments)
        self.frill_uneven = FRILL_UNEVEN
        nu = 2 * FRILL_UNEVEN[0] * sum(FRILL_UNEVEN[1:]) if FRILL_UNEVEN else 0
        self.n_frills = sum(fr["nr"] + (0 if "sides" in fr else nu) for fr in self.frills)  # frill unknowns: all rings, then the uneven fields
        self.via_tris = [g["top_tris"] for g in self.via_segments]
        self._count()

    def _count(self):
        """Unknowns: RWG, via segments, antipad rings, aperture M (in that order)."""
        n = self.n_basis + self.n_vias + self.n_frills
        for g in getattr(self, "ap_groups", []):
            g["off"] = n
            n += g["mesh"].n_basis
        self.n_ap = n - (self.n_basis + self.n_vias + self.n_frills)
        self.n_unknowns = n

    def set_apertures(self, groups):
        """Aperture meshes (Layout.add_aperture): [dict(planes=(lo, hi), mesh=Mesh)]."""
        self.ap_groups = list(groups)
        self._count()

    def cut_barrels(self, order):
        """Take the barrels of the vias that pass a plane inside one of its openings out of the opening's mesh, as islands of copper
        that the vias are connected to (decision 103), in place. The part of an opening inside a barrel is no opening: with it the
        capacitance between barrel and rim is missing. order: as for assign_levels. Not for grid meshes, barrels that touch
        the rim, vias with an `antipad=` for that plane and barrels split by the user."""
        from dataclasses import replace

        from shapely.geometry import Point

        groups = getattr(self, "ap_groups", [])
        if not groups or getattr(self, "barrel_split", 1) != 1:
            return self
        rank = {n: i for i, n in enumerate(order)}
        rank["gnd"] = -1
        vias = list(self.vias)
        for g in groups:
            lo, hi = g["planes"]
            if lo != hi or "parts" not in g or g["how"]["kind"] != "tri" or lo not in rank:
                continue
            parts, cut = [list(p) for p in g["parts"]], []
            for k, v in enumerate(vias):
                a, b = sorted((rank.get(v.top, -2), rank.get(v.bottom, -2)))
                if a == -2 or not a < rank[lo] < b or lo in v.connect or v.antipad_at(lo) is not None:
                    continue
                n = 4 * BARREL_SEGMENTS  # a polygon of the circle's area
                r = 0.5 * v.drill * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n))
                for p in parts:
                    if p[1].contains(Point(v.xy).buffer(1.1 * r)):
                        p[1] = p[1].difference(Point(v.xy).buffer(r, quad_segs=BARREL_SEGMENTS))
                        vias[k] = replace(v, connect=tuple(v.connect) + (lo,))
                        self.barrels_cut = getattr(self, "barrels_cut", frozenset()) | {(k, lo)}
                        cut.append((v.xy, r))
                        break
            if cut:
                g["parts"] = parts
                g["mesh"] = _opening_mesh(parts, g["how"], cut)
        if vias != self.vias:
            self._vias(vias)
        return self

    def via_open_crossings(self):
        """Bool per via segment: it passes a plane level (without connecting to it) at a point inside one of that
        plane's apertures, or ends there on the island that `cut_barrels` made of its barrel. Such a via runs through an opening, not through a solid plane: the section split of
        `solver.via_impedance` (closed-section TEM radial wave into an infinite plane pair) does not apply to it."""
        segs = getattr(self, "via_segments", [])
        out = np.zeros(len(segs), bool)
        groups = getattr(self, "ap_groups", [])
        if not segs or not groups:
            return out
        rank = {n: i for i, n in enumerate(self.level_order)}
        rank["gnd"] = -1
        cut = getattr(self, "barrels_cut", ())
        for k, g in enumerate(segs):
            b = g["via"] if getattr(self, "barrels", None) is None else self.barrels[g["via"]][0]
            if (b, g["top"]) in cut or (b, g["bottom"]) in cut:
                out[k] = True
                continue
            v = self.vias[g["via"]]
            hi, lo = sorted((rank[g["top"]], rank[g["bottom"]]), reverse=True)
            for grp in groups:
                if not any(lo < rank.get(n, -2) < hi for n in grp["planes"]):
                    continue
                am = grp["mesh"]
                if _point_in_tris(am.nodes, am.tris, v.xy):
                    out[k] = True
                    break
        return out

    def _containing_cell(self, x, y):
        """Triangles of the grid cell(s) containing (x, y) -- all cells
        touching it if it lies on a grid line, so the attachment stays
        symmetric -- or the containing triangle on a non-tensor mesh."""
        if self.xg is not None:
            def span(g, c):
                tol = 1e-6 * (g[-1] - g[0])
                k = np.nonzero(np.abs(g - c) < tol)[0]
                if k.size:
                    return g[max(k[0] - 1, 0)], g[min(k[0] + 1, len(g) - 1)]
                i = np.searchsorted(g, c) - 1
                return (g[i], g[i + 1]) if 0 <= i < len(g) - 1 else (c, c)

            (x0, x1), (y0, y1) = span(self.xg, x), span(self.yg, y)
            c = self.centroid
            return np.nonzero((c[:, 0] > x0) & (c[:, 0] < x1) & (c[:, 1] > y0) & (c[:, 1] < y1))[0]
        v = self.verts - np.array([x, y])
        cr = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]  # noqa: E731
        s = np.stack([cr(v[:, i], v[:, (i + 1) % 3]) for i in range(3)], 1)
        return np.nonzero(np.all(s >= -1e-18, axis=1))[0]  # all layers; _attach filters

    def flow_direction(self):
        """Unit vector of positive RWG current flow across each edge (T+ -> T-)."""
        d = self.centroid[self.tm] - self.centroid[self.tp]
        n = np.linalg.norm(d, axis=1)
        return d / np.where(n > 0, n, 1.0)[:, None]  # side walls (thick metal): 0

    # ----------------------------------------------------------------- ports
    def cut_edges(self, port, s):
        """RWG edges on the transverse cut at outward distance s of a port,
        with signs so that positive current flows toward the circuit."""
        es, _ = port.local(self.nodes[self.edge_nodes])  # (Ne,2) along-feed coordinate
        _, tm = port.local(self.edge_mid)
        tol = 1e-6 * port.width
        on = (np.abs(es[:, 0] - s) < tol) & (np.abs(es[:, 1] - s) < tol)
        on &= np.abs(tm) < port.width / 2
        li = self.layer_names.index(port.layer)
        on &= (self.edge_layer == li) | (self.edge_layer == self.twin_layer[li])  # thick: both sheets
        on &= ~(self.wall | self.on_box)
        idx = np.nonzero(on)[0]
        sign = np.sign(self.flow_direction()[idx] @ -port.u)  # positive: inward
        return idx, sign

    def internal_port_vectors(self):
        """(N_unknowns x n_internal) delta-gap vectors of the layout's
        internal ports (Layout.add_gap_port / add_via_port): a gap port's
        gap cut (as lumped_vectors, current a -> b), a via port's end
        segment (current flowing from the barrel into the plane or level)."""
        ips = list(getattr(self.layout, "internal_ports", []))
        names = [q.name for q in getattr(self.layout, "lumped", [])]
        Lm = self.lumped_vectors() if names else None
        out = np.zeros((self.n_unknowns, len(ips)))
        for k, ip in enumerate(ips):
            if ip["kind"] == "gap":
                out[:, k] = Lm[:, names.index(ip["name"])]
            elif ip["kind"] == "box":
                li = self.layer_names.index(ip["layer"])
                d = np.abs(self.edge_mid - np.array(ip["at"])).max(1)
                x, y = ip["at"]
                walls = [ax for ax, c, w in ((0, x, self.box[0]), (0, x, self.box[2]), (1, y, self.box[1]),
                                             (1, y, self.box[3])) if abs(c - w) < 1e-3 * ip["width"]]
                if not walls:
                    raise ValueError(f"box port {ip['name']}: its position is not on a box wall")
                on = self.on_box & (self.edge_layer == li) & (d < ip["width"] / 2)
                on &= np.abs(self.edge_mid[:, walls[0]] - ip["at"][walls[0]]) < 1e-3 * ip["width"]
                if not on.any():
                    raise ValueError(f"box port {ip['name']}: no copper of layer {ip['layer']!r} reaches the wall there")
                on = np.nonzero(on)[0]
                out[on, k] = self.edge_len[on]
            elif ip["kind"] == "slot":
                out[:, k] = self.slot_vector(ip)
            else:
                b = getattr(self, "barrels", None)  # split_barrels: position of the port's via among the filaments
                iv = ip["via"] if b is None else [g for g, _, _ in b].index(ip["via"])
                at = ip.get("at", "gnd")
                if ip.get("hole"):
                    seg = [i for i, g in enumerate(self.via_segments) if g.get("port") == ip["name"]]
                    if len(seg) != 1:
                        raise ValueError(f"via port {ip['name']}: added after the mesh was made, mesh the layout again")
                    fr = next(fr for fr in self.frills if seg[0] in (fr["seg_low"], fr["seg_up"]))
                    out[self.n_basis + seg[0], k] = 1.0 if fr["seg_low"] == seg[0] else -1.0
                    continue
                own = [(i, g) for i, g in enumerate(self.via_segments) if g["via"] == iv]
                twin = {self.layer_names[i]: self.layer_names[j] for i, j in enumerate(self.twin_layer) if j >= 0}
                if any({g["top"], g["bottom"]} == {at, twin.get(at)} for _, g in own):
                    # thick metal with its other face towards the via: a gap between the two sheets would be shorted by the side walls
                    own = [(i, g) for i, g in own if at not in (g["top"], g["bottom"])]
                    at = twin[at]
                seg = [(i, sg) for i, g in own for e, sg in (("bottom", 1.0), ("top", -1.0)) if g[e] == at]
                if len(seg) != 1:
                    raise ValueError(f"via port {ip['name']}: no via segment ending on {at!r}")
                out[self.n_basis + seg[0][0], k] = seg[0][1]  # segment currents count down; the port's flows into the plane
        return out

    def slot_vector(self, ip):
        """(N_unknowns,) vector c of a slot port (Layout.add_slot_port) in the aperture rows of its plane:
        c_n = integral over the path a -> b of f_n . (t x z), f_n the aperture RWG functions, t the path
        direction. With the aperture unknowns m (M on the upper side, E_t = z x M): port voltage
        V = V(b) - V(a) = -c . m; a current I driven a -> b across the opening (a sheet current on the closure,
        H_up - H_dn = J_s x z) adds I c to the right-hand side of the H-continuity rows.
        Exact on every triangle: a loop of m round a node of the opening then has no voltage across it. With a
        sampled integral it had, which put a false capacitance in series with the port (decision 91)."""
        groups = [g for g in getattr(self, "ap_groups", []) if ip["plane"] in g["planes"]]
        if not groups:
            raise ValueError(f"slot port {ip['name']}: plane {ip['plane']!r} has no aperture")
        a, b = np.asarray(ip["a"], float), np.asarray(ip["b"], float)
        L = np.linalg.norm(b - a)
        if not L > 0:
            raise ValueError(f"slot port {ip['name']}: a and b are the same point")
        t = (b - a) / L
        tz = np.array([t[1], -t[0]])  # t x z
        wd = float(ip.get("width") or 0.0)
        nw = 1 if wd <= 0 else 9  # parallel paths across the width, equal shares of the current
        offs = np.zeros(1) if nw == 1 else (np.arange(nw) + 0.5) / nw * wd - wd / 2
        out = np.zeros(self.n_unknowns)
        hit = 0.0
        for g in groups:
            am = g["mesh"]
            V, bas = am.verts, am.tri_basis  # (nt, 3, 2)
            cA = am.tri_sign * np.where(bas >= 0, am.edge_len[np.maximum(bas, 0)], 0.0) / (2 * am.area[:, None])
            v0, e1, e2 = V[:, 0], V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]
            det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
            for o in offs + 1.234e-7 * L:  # beside the drawn path, so that it does not run along mesh edges
                d = a + o * tz - v0
                # barycentric coordinates along the path: p + q s, s = 0 (a) .. 1 (b)
                p1, q1 = ((w[..., 0] * e2[:, 1] - w[..., 1] * e2[:, 0]) / det for w in (d, b - a))
                p2, q2 = ((e1[:, 0] * w[..., 1] - e1[:, 1] * w[..., 0]) / det for w in (d, b - a))
                P, Q = np.stack([1 - p1 - p2, p1, p2], 1), np.stack([-q1 - q2, q1, q2], 1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s0 = -P / Q
                lo = np.where(Q > 0, s0, np.where((Q == 0) & (P < 0), np.inf, -np.inf)).max(1).clip(0.0)
                hi = np.where(Q < 0, s0, np.inf).min(1).clip(None, 1.0)
                k = np.nonzero(hi > lo)[0]
                mid = a + o * tz + 0.5 * (lo[k] + hi[k])[:, None] * (b - a)  # f is linear: its value in the middle is the mean
                f = cA[k] * ((mid[:, None] - V[k]) @ tz) * (L / nw * (hi[k] - lo[k]))[:, None]
                on = bas[k] >= 0
                np.add.at(out, g["off"] + bas[k][on], f[on])
                hit += (hi[k] - lo[k]).sum()
        if not hit:
            raise ValueError(f"slot port {ip['name']}: its path a -> b does not cross the opening of {ip['plane']!r}")
        return out

    def lumped_vectors(self):
        """(N_unknowns x n_lumped) port vectors of the internal ports (port
        current a -> b = vector . x): the spread source of _sheet_vector, or
        the signed edge lengths of the gap cut for source="delta"."""
        lps = list(getattr(self.layout, "lumped", []))
        Lm = np.zeros((self.n_unknowns, len(lps)))
        copper = {}
        for k, p in enumerate(lps):
            source = getattr(p, "source", "delta")
            if source != "delta":
                if p.layer not in copper:
                    copper[p.layer] = self._port_copper(p.layer)
                gap = _open_gap(p, copper[p.layer])
                if gap is not None:
                    Lm[:, k] = self._sheet_vector(p, gap)
                    continue
                if source == "sheet":
                    raise ValueError(f"lumped {p.name}: no stretch of its bridge is free of other copper over the full width")
                warnings.warn(f"lumped {p.name}: no stretch of its bridge is free of other copper over the full width, "
                              "so the voltage is not spread but put across a cut in the middle (source='delta')")
            idx, sgn = self.cut_edges(p, p.s_gap)
            if idx.size == 0:
                raise ValueError(f"lumped {p.name}: no mesh edges on its gap")
            Lm[idx, k] = -sgn * self.edge_len[idx]  # current a -> b
        return Lm

    def _port_copper(self, layer):
        """Copper of a layer without the bridges of the lumped components (list of shapely geometries)."""
        import shapely
        from shapely.geometry import box

        lay, bridges = self.layout, {getattr(q, "shape", None) for q in self.layout.lumped}
        out = [box(*r) for i, (r, n) in enumerate(zip(lay.rects, lay.rect_layers))
               if n == layer and ("rects", i) not in bridges]
        out += [g for i, (g, n) in enumerate(zip(lay.polys, lay.poly_layers)) if n == layer and ("polys", i) not in bridges]
        out += [shapely.Point(v.xy).buffer(v.pad / 2, quad_segs=8) for v in lay.all_vias() if layer in v.pad_layers()]
        for q in lay.ports:
            if q.layer == layer:
                out += [shapely.Polygon(c) for c in [q.corners(), *q.ground_strips()]]
        return out + [g for (g, _), p in zip(lay.resolved_pours(), lay.pours) if p.layer == layer]

    def _sheet_vector(self, port, R):
        """Port voltage spread as a uniform field over the open part R of the
        bridge (_open_gap), along a -> b: int_R f . u dS / L with
        L = area(R) / width. For a current that is uniform along the bridge
        this is the current through it, as for the delta gap. The bridge is
        taken as wide as its mesh (edge_growth moves its long edges out)."""
        import shapely

        li = self.layer_names.index(port.layer)
        s, t = port.local(np.asarray(R.exterior.coords))
        s0, s1, w = s.min(), s.max(), port.width / 2
        on = (self.tri_layer == li).nonzero()[0]
        ps, pt = port.local(self.nodes[np.unique(self.tris[on])])
        side = (ps > -1e-6 * w) & (ps < port.length + 1e-6 * w) & (np.abs(np.abs(pt) - w) < self.edge_shift)
        w = max(w, np.abs(pt[side]).max(initial=0.0))
        area = R.area
        R = shapely.Polygon(port.point([s0, s1, s1, s0], [-w, -w, w, w]))
        lo, hi = np.array(R.bounds[:2]), np.array(R.bounds[2:])
        near = np.nonzero(((self.tri_layer == li) | (self.tri_layer == self.twin_layer[li]))
                          & np.all((self.verts.max(1) > lo) & (self.verts.min(1) < hi), axis=1))[0]
        part = shapely.intersection(shapely.polygons(self.verts[near]), R)
        A = shapely.area(part)
        near, part, A = near[A > 0], part[A > 0], A[A > 0]
        sheets = 2 if self.twin_layer[li] >= 0 else 1  # thick metal: the current of both sheets
        if not 0.98 < A.sum() / (sheets * area) < 1.02 * R.area / area:
            raise ValueError(f"lumped {port.name}: the mesh covers {A.sum() / (sheets * area):.0%} of its gap")
        c = np.stack([shapely.get_x(shapely.centroid(part)), shapely.get_y(shapely.centroid(part))], 1)
        b = self.tri_basis[near]
        f = self.tri_sign[near] * self.edge_len[np.maximum(b, 0)] / (2 * self.area[near, None]) \
            * ((c[:, None] - self.verts[near]) @ port.u)
        out = np.zeros(self.n_unknowns)
        np.add.at(out, b[b >= 0], (f * A[:, None] / (s1 - s0))[b >= 0])
        return out

    def cut_positions(self, port):
        if self.xg is None:
            if port.name not in self.port_cuts:
                raise ValueError(f"port {port.name}: no structured feed in this mesh")
            return np.sort(self.port_cuts[port.name])
        g = self.xg if port.axis == 0 else self.yg
        s = port.sgn * (g - port.ref[port.axis])
        s = s[(s > -1e-12) & (s <= port.length + 1e-12)]
        return np.sort(s)

    def plot(self, ax=None, values=None, layer=None, **kw):
        """Triangles (of one layer, or all) in mm; `values` per plotted triangle."""
        import matplotlib.pyplot as plt
        from matplotlib.collections import PolyCollection

        ax = ax or plt.gca()
        sel = (slice(None) if layer is None
               else self.tri_layer == self.layer_names.index(layer))
        pc = PolyCollection(self.verts[sel] * 1e3, edgecolor="k", linewidth=0.2,
                            facecolor="none" if values is None else None, **kw)
        if values is not None:
            pc.set_array(values)
        ax.add_collection(pc)
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        return pc


def _open_gap(port, copper):
    """Stretch of a lumped component's bridge without other copper over its
    whole width (the longest one, Polygon), None if there is none. All the
    current passes through it, also with pads narrower than the bridge; bare
    bridge beside a pad must not take part (it would drive a current round
    the pad: a 50 ohm part then looked like a short)."""
    import shapely

    bridge = shapely.Polygon(port.corners())
    spans, best, end = [], (0.0, 0.0), 0.0
    for g in copper:
        if g.intersects(bridge):
            q = g.intersection(bridge)
            for q in getattr(q, "geoms", [q]):
                if q.area > 1e-6 * bridge.area:
                    s = port.local(shapely.get_coordinates(q))[0]
                    spans.append((s.min(), s.max()))
    for lo, hi in sorted(spans) + [(port.length, port.length)]:
        best = max(best, (end, lo), key=lambda e: e[1] - e[0])
        end = max(end, hi)
    if best[1] - best[0] < 1e-2 * port.width:
        return None
    w = port.width / 2
    return shapely.Polygon(port.point([best[0], best[1], best[1], best[0]], [-w, -w, w, w]))


def _point_in_tris(nodes, tris, p):
    """True if point p (x, y) lies inside (or on the edge of) any triangle of (nodes, tris)."""
    a, b, c = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    p = np.asarray(p, float)

    def cross(u, v, w):
        return (v[:, 0] - u[:, 0]) * (w[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[0] - u[:, 0])

    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    tol = 1e-18
    neg = (d1 < -tol) | (d2 < -tol) | (d3 < -tol)
    pos = (d1 > tol) | (d2 > tol) | (d3 > tol)
    return bool(np.any(~(neg & pos)))
