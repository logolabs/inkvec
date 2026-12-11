"""Stacked-construction scenes for the outline completer: strips, shadows and offset copies.

On real logos (`outline_logo_test.py`) the completer's typical failure is a thin band stacked
along the edge of the shape over it: a highlight, an outline strip, a drop shadow. Only a
narrow strip of such a band is hidden, and the model fills it out into a blob. The drawing
corpus has few of these; this makes them, as plain SVG scenes the ordinary builder reads:

  * strip     part of a ring round a shape, tucked a little under it;
  * shadow    the shape again, shifted, underneath (a crescent shows);
  * stack     two or three copies stepped along one direction;
  * inset     a smaller copy on top, off centre, so that a border of uneven width shows.

The base shape is an ellipse, a rounded box, a regular or a random smooth polygon, turned at
random. 384-pixel frame, flat fills, paint order as drawn.
"""

from __future__ import annotations

import math
import random

from shapely import affinity
from shapely.geometry import Point, Polygon, box

SIZE = 384


def base_shape(rng):
    kind = rng.random()
    reach = rng.uniform(60, 120)
    if kind < 0.3:
        shape = affinity.scale(Point(0, 0).buffer(reach, 48), 1.0, rng.uniform(0.45, 1.0))
    elif kind < 0.55:
        w, h = reach, reach * rng.uniform(0.4, 1.0)
        corner = rng.uniform(0.0, 0.45) * min(w, h)
        shape = box(-w + corner, -h + corner, w - corner, h - corner).buffer(corner, 12) if corner > 1 else box(-w, -h, w, h)
    elif kind < 0.8:
        sides = rng.choice((3, 4, 5, 6, 8))
        shape = Polygon([(reach * math.cos(2 * math.pi * k / sides), reach * math.sin(2 * math.pi * k / sides)) for k in range(sides)])
        if rng.random() < 0.4:
            shape = shape.buffer(-reach * 0.12).buffer(reach * 0.12, 8)          # rounded corners
    else:
        count = rng.choice((5, 6, 7, 8))
        radii = [reach * rng.uniform(0.55, 1.0) for _ in range(count)]
        shape = Polygon([(r * math.cos(2 * math.pi * k / count), r * math.sin(2 * math.pi * k / count)) for k, r in enumerate(radii)])
        shape = shape.buffer(reach * 0.2, 8).buffer(-reach * 0.2, 8)
    shape = affinity.rotate(shape, rng.uniform(0, 360), origin=(0, 0))
    return affinity.translate(shape, SIZE / 2 + rng.uniform(-30, 30), SIZE / 2 + rng.uniform(-30, 30)), reach


def path(shape):
    parts = []
    for part in getattr(shape, "geoms", [shape]):
        if part.is_empty or part.geom_type != "Polygon":
            continue
        for ring in [part.exterior, *part.interiors]:
            parts.append("M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in list(ring.coords)[:-1]) + "Z")
    return "".join(parts)


def colour(rng):
    return "#%02x%02x%02x" % tuple(rng.randrange(256) for _ in range(3))


def scene(rng):
    shape, reach = base_shape(rng)
    kind = rng.random()
    layers = []
    if kind < 0.35:                                             # a strip tucked under the shape's edge
        width, tuck = rng.uniform(0.06, 0.3) * reach, rng.uniform(0.02, 0.15) * reach
        ring = shape.buffer(width, 12).difference(shape.buffer(-tuck, 12))
        centre = shape.centroid
        start, sweep = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 4.5)
        fan = Polygon([(centre.x, centre.y)] + [(centre.x + 600 * math.cos(start + sweep * k / 24), centre.y + 600 * math.sin(start + sweep * k / 24))
                                                 for k in range(25)])
        strip = ring.intersection(fan)
        layers = [strip, shape]
    elif kind < 0.6:                                            # a shadow: the shape again, shifted, underneath
        angle, shift = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.35) * reach
        layers = [affinity.translate(shape, shift * math.cos(angle), shift * math.sin(angle)), shape]
    elif kind < 0.8:                                            # copies stepped along one direction
        angle, step = rng.uniform(0, 2 * math.pi), rng.uniform(0.08, 0.4) * reach
        count = rng.choice((3, 3, 4))
        layers = [affinity.translate(shape, step * k * math.cos(angle), step * k * math.sin(angle)) for k in range(count)]
        if rng.random() < 0.5:
            layers.reverse()
    else:                                                       # a smaller copy on top, off centre
        inner = affinity.scale(shape, rng.uniform(0.6, 0.92), rng.uniform(0.6, 0.92))
        angle, shift = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 0.3) * reach
        layers = [shape, affinity.translate(inner, shift * math.cos(angle), shift * math.sin(angle))]
    body = "".join(f'<path d="{path(layer)}" fill="{colour(rng)}"/>' for layer in layers if not layer.is_empty)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}">{body}</svg>'


def scenes(count, seed=0):
    rng = random.Random(seed)
    made = 0
    while made < count:
        try:
            text = scene(rng)
        except Exception:
            continue
        made += 1
        yield text


if __name__ == "__main__":
    import sys

    import outline1d

    gapped = total = 0
    hidden = []
    for text in scenes(int(sys.argv[1]) if len(sys.argv) > 1 else 200):
        shapes, _ = outline1d.drawing_of_svg(text)
        total += len(shapes)
        gapped += sum(s[4] > 0 for s in shapes)
    print(f"scenes -> {total} outlines, {gapped} with a hidden stretch")
