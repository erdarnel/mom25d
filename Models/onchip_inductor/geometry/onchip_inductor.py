"""Octagonal spiral inductor on conducting silicon, drawn from its parameters.

Two thick metals of a generic silicon back end: the winding on TOP (3 um), the
underpass on MID (2 um), via fields between them. The port lies between the
two ends of the winding, both on TOP, without any ground plane.
"""

import numpy as np
from shapely import box
from shapely.geometry import LineString

from mom25d.skeleton import Slab, Structure

um = 1e-6


def winding(turns, inner, width, gap):
    """Centre line of the spiral in um, from the outer end at the bottom to the inner end.

    Side i lies at the distance a_i from the centre and is perpendicular to the direction -90 deg + 45 deg * i. a_i
    falls by 1/8 of the pitch from side to side, so that all sides run at multiples of 45 degrees and neighbouring
    turns have the same gap everywhere.
    """
    pitch = width + gap
    side = np.arange(8 * turns + 1)
    distance = inner + width / 2 + pitch * (turns - side / 8)
    angle = np.radians(-90 + 45 * side)
    normal = np.c_[np.cos(angle), np.sin(angle)]
    corners = [np.linalg.solve(normal[i:i + 2], distance[i:i + 2]) for i in side[:-1]]
    return np.array(corners), distance[0], distance[-1]


def structure(turns=2, inner=30.0, width=6.0, gap=4.0, spread=16.0, feed=24.0, sheets=4):
    """All lengths in um. inner: distance of the innermost side from the centre, spread: distance of the two feeds,
    feed: their length. sheets: of each metal, see `Structure.add_metal`."""
    chip = Structure([Slab(280 * um, 11.9, sigma=2.0),  # silicon, 50 ohm cm
                      Slab(16 * um, 4.1),  # oxide with the metals
                      Slab(0.4 * um, 6.6)])  # passivation
    chip.add_metal("MID", 286 * um, 2 * um, 2.8e7, sheets=sheets)
    chip.add_metal("TOP", 291 * um, 3 * um, 3.0e7, sheets=sheets)
    chip.add_via_layer("VIA", "MID", "TOP", 3.0e6)

    corners, outside, inside = winding(turns, inner, width, gap)
    x, end = spread / 2, -outside - feed
    path = np.vstack([[x, end], [x, -outside], corners, [-x + width / 2, -inside]])
    draw = lambda points: LineString(points).buffer(width / 2, cap_style="flat", join_style="mitre")  # noqa: E731
    chip.add_polygon("TOP", _in_metres(draw(path)))
    chip.add_polygon("TOP", _in_metres(draw([[-x, end], [-x, -outside - width]])))
    chip.add_polygon("MID", _in_metres(draw([[-x, -outside - 2 * width], [-x, -inside + width / 2]])))
    for y in (-inside, -outside - 1.5 * width):  # two via fields: at the inner end and at the feed
        half = width / 2 - 0.5
        chip.add_polygon("VIA", _in_metres(box(-x - half, y - half, -x + half, y + half)))

    plus, minus = (np.array([[c - width / 2, end], [c + width / 2, end]]) * um for c in (x, -x))
    chip.add_port("P1", "TOP", "TOP", line=plus, minus_line=minus)
    return chip


def _in_metres(polygon):
    from shapely.affinity import scale
    return scale(polygon, um, um, origin=(0, 0))
