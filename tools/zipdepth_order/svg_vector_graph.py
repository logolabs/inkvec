"""Build a visible-region graph from a planar arrangement of SVG paths."""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections import defaultdict

import numpy as np
import shapely
import svgelements as svg
from lxml import etree
from shapely.geometry import LinearRing, LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, polygonize
from shapely.strtree import STRtree

from prepare_svgs import local_tag, parse_style_dict
from render_labels import compute_letterbox_transform
import svg_layer_graph
from svg_layer_graph import chain_spans, contract_short_spans


def xy(point):
    return (point.x, point.y)


def distance_to_chord(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared == 0:
        return math.dist(point, start)
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared
    t = min(1, max(0, t))
    return math.dist(point, (start[0] + t * dx, start[1] + t * dy))


def flatten(segment, tolerance, points, start, end, t0=0.0, t1=1.0, depth=0):
    dt = t1 - t0
    quarter, mid, three_quarters = (
        xy(segment.point(t0 + fraction * dt)) for fraction in (0.25, 0.5, 0.75)
    )
    if all(distance_to_chord(point, start, end) <= tolerance
           for point in (quarter, mid, three_quarters)):
        points.append(end)
        return
    if depth >= 24:
        raise ValueError("Curve subdivision exceeded its depth limit")
    tm = t0 + dt / 2
    flatten(segment, tolerance, points, start, mid, t0, tm, depth + 1)
    flatten(segment, tolerance, points, mid, end, tm, t1, depth + 1)


MAX_CURVE_PIECES = 4096
MAX_SHAPES = 400
# Tuned against Inkvec Quality traces of 141 drawings and checked on 141 others
# (eval_inkvec_equivalence.py); the agreement is flat near these values.
SMALL_AREA = 20.0         # square pixels at the 384 px frame
SMALL_WIDTH = 1.25        # pixels: twice the area over the outline length
CONTACT_RADIUS = 0.75     # pixels
CONTACT_SHARE = 0.55
THIN_RADIUS = 0.45        # pixels: parts under about 0.9 px wide are thin
THIN_REACH = 0.75         # pixels a thin part must stick out past the kept part to be cut off
THIN_EPS = 0.05           # pixels


def curve_pieces(segment, tolerance):
    """Equal parameter steps that keep every chord within `tolerance` of the curve, or None.

    Bezier curves use Wang's bound: a degree-n curve split into
    ceil(sqrt(n (n - 1) M / (8 tolerance))) equal steps stays within the tolerance, where M is
    the largest second difference of its control points (G. Wang, "The subdivision method for
    finding the intersection between two Bezier curves or surfaces", Zhejiang University
    Journal, 1984; stated in R. Goldman, "Pyramid Algorithms", 2003, section 5.6.3). A circular
    arc of radius r needs angle steps of at most 2 acos(1 - tolerance / r); an elliptical arc is
    bounded by its larger radius.
    """
    if isinstance(segment, svg.QuadraticBezier):
        control = [segment.start, segment.control, segment.end]
    elif isinstance(segment, svg.CubicBezier):
        control = [segment.start, segment.control1, segment.control2, segment.end]
    elif isinstance(segment, svg.Arc):
        radius = max(abs(segment.rx), abs(segment.ry))
        if not radius > tolerance:
            return 1
        step = 2 * math.acos(1 - tolerance / radius)
        return max(1, math.ceil(abs(segment.sweep) / step))
    else:
        return None
    degree = len(control) - 1
    bend = max(math.hypot(a.x - 2 * b.x + c.x, a.y - 2 * b.y + c.y)
               for a, b, c in zip(control, control[1:], control[2:]))
    return max(1, math.ceil(math.sqrt(degree * (degree - 1) * bend / (8 * tolerance))))


def append_curve(segment, tolerance, points):
    """Flatten one curved segment onto `points`, evaluating all its samples in one call."""
    pieces = curve_pieces(segment, tolerance)
    if pieces is None or pieces > MAX_CURVE_PIECES:
        flatten(segment, tolerance, points, xy(segment.start), xy(segment.end))
        return
    if pieces > 1:
        inner = segment.npoint(np.arange(1, pieces) / pieces)
        points.extend(zip(inner[:, 0].tolist(), inner[:, 1].tolist()))
    points.append(xy(segment.end))


def path_rings(shape, tolerance):
    points = []
    # abs() bakes the element's matrix into its segments. Without it a rect, circle or ellipse
    # under a rotation keeps the matrix pending and its segments read as drawn before the
    # rotation and before the viewBox scaling: a shape that is not the one on the page.
    for segment in abs(svg.Path(shape)):
        if isinstance(segment, svg.Move):
            if len(set(points)) >= 3:
                yield points + [points[0]]
            points = [xy(segment.end)]
        elif isinstance(segment, (svg.Line, svg.Close)):
            points.append(xy(segment.end))
        else:
            append_curve(segment, tolerance, points)
    if len(set(points)) >= 3:
        yield points + [points[0]]


def path_lines(shape, tolerance):
    """Every subpath of a shape as (points, closed), for stroking."""
    points, closed = [], False
    for segment in abs(svg.Path(shape)):
        if isinstance(segment, svg.Move):
            if len(points) >= 2:
                yield points, closed
            points, closed = [xy(segment.end)], False
        elif isinstance(segment, svg.Close):
            points.append(xy(segment.end))
            closed = True
        elif isinstance(segment, svg.Line):
            points.append(xy(segment.end))
        else:
            append_curve(segment, tolerance, points)
    if len(points) >= 2:
        yield points, closed


CAPS = {"butt": "flat", "round": "round", "square": "square"}
JOINS = {"miter": "mitre", "round": "round", "bevel": "bevel", "arcs": "mitre",
         "miter-clip": "mitre"}


def stroke_outline(element, tolerance, grid):
    """The area a shape's stroke paints, or None when it has no visible stroke.

    A tracer sees a stroke as a painted band like any other shape, so the graph treats it as
    one: the centreline widened by half the stroke width on each side, with the SVG caps and
    joins (SVG 2, section 13.5). The SVG miter limit and the buffer's are the same ratio, the
    miter length over the stroke width. Dashes are refused.
    """
    stroke = element.stroke
    if stroke is None or stroke.value is None or not stroke.alpha:
        return None
    width = element.implicit_stroke_width    # in page units, after every transform
    if not width or width <= 0:
        return None
    if stroke.alpha != 255:
        raise ValueError("Translucent SVG strokes are unsupported")
    values = element.values
    if str(values.get("stroke-dasharray", "none")).strip().lower() not in ("none", "", "0"):
        raise ValueError("Dashed SVG strokes are unsupported")
    try:
        limit = float(values.get("stroke-miterlimit", 4))
    except (TypeError, ValueError):
        limit = 4.0
    cap = CAPS.get(str(values.get("stroke-linecap", "butt")).strip(), "flat")
    join = JOINS.get(str(values.get("stroke-linejoin", "miter")).strip(), "mitre")
    bands = []
    for points, closed in path_lines(element, tolerance):
        if len(set(points)) < 2:
            continue    # a single point: a dot only with a round or square cap; left out
        if closed and len(set(points)) >= 3:
            line = LinearRing(points if points[0] == points[-1] else points + [points[0]])
        else:
            line = LineString(points)
        bands.append(line.buffer(width / 2, cap_style=cap, join_style=join,
                                 mitre_limit=max(limit, 1.0), quad_segs=8))
    return shapely.union_all(bands, grid_size=grid) if bands else None


def winding(x, y, rings):
    total = 0
    for ring in rings:
        for (ax, ay), (bx, by) in zip(ring, ring[1:]):
            if ay <= y < by or by <= y < ay:
                crossing_x = ax + (bx - ax) * (y - ay) / (by - ay)
                if crossing_x > x:
                    total += 1 if ay < by else -1
    return total


GRADIENTS = ("linearGradient", "radialGradient")
PAINT_URL = re.compile(r"url\(\s*['\"]?#([^'\")\s]+)['\"]?\s*\)[^;]*")


def gradient_colours(root):
    """The mean colour of every gradient in the document, by id.

    A gradient is a colour that runs from stop to stop; its mean over the whole run is the
    one flat colour closest to it. A gradient with a see-through stop has no entry.
    """
    by_id = {element.get("id"): element for element in root.iter()
             if local_tag(element.tag) in GRADIENTS and element.get("id")}

    def stops(element, seen=()):
        own = [child for child in element if local_tag(child.tag) == "stop"]
        if own:
            return own
        # A gradient without stops takes them from the one it refers to.
        href = element.get("href") or element.get("{http://www.w3.org/1999/xlink}href") or ""
        target = by_id.get(href[1:]) if href.startswith("#") else None
        if target is None or any(target is other for other in seen):
            return []
        return stops(target, (*seen, element))

    def share(text):
        text = text.strip()
        return float(text[:-1]) / 100 if text.endswith("%") else float(text)

    out = {}
    for key, element in by_id.items():
        run, last, opaque = [], 0.0, True
        for stop in stops(element):
            style = {**stop.attrib, **parse_style_dict(stop.get("style"))}
            try:
                colour = svg.Color(style.get("stop-color", "black"))
                last = min(1.0, max(last, share(style.get("offset", "0"))))
                opaque &= share(style.get("stop-opacity", "1")) >= 1
            except ValueError:
                opaque = False
                break
            if colour.value is None or colour.alpha != 255:
                opaque = False
                break
            run.append((last, np.array([colour.red, colour.green, colour.blue], dtype=np.float64)))
        if not run or not opaque:
            continue
        # The first colour holds up to the first stop, the last one from the last stop on.
        mean = run[0][1] * run[0][0] + run[-1][1] * (1 - run[-1][0])
        for (at, colour), (then, after) in zip(run, run[1:]):
            mean = mean + (then - at) * (colour + after) / 2
        out[key] = "#%02x%02x%02x" % tuple(int(round(value)) for value in mean)
    return out


def flatten_gradients(root):
    """Paint every gradient-filled or gradient-stroked element with its gradient's mean
    colour, in place. Returns the mean colours used. A paint that is not a readable gradient
    (a pattern, a see-through gradient, a missing id) is left for the caller to refuse."""
    colours = gradient_colours(root)
    used = set()

    def flat(value):
        found = PAINT_URL.fullmatch(value.strip())
        if found and found.group(1) in colours:
            used.add(colours[found.group(1)])
            return colours[found.group(1)]
        return value

    for element in root.iter():
        if not isinstance(element.tag, str):
            continue
        for attribute in ("fill", "stroke"):
            if "url(" in element.get(attribute, ""):
                element.set(attribute, flat(element.get(attribute)))
        if "url(" in element.get("style", ""):
            style = parse_style_dict(element.get("style"))
            for attribute in ("fill", "stroke"):
                if "url(" in style.get(attribute, ""):
                    style[attribute] = flat(style[attribute])
            element.set("style", ";".join(f"{key}:{value}" for key, value in style.items()))
    return used


def paint_shapes(root, width, height, tolerance, grid, gradients=False):
    supported = {
        "svg", "g", "defs", "symbol", "use", "title", "desc", "metadata", "a", "namedview",
        "path", "rect", "circle", "ellipse", "polygon", "polyline", "line",
    }
    if gradients:
        supported |= {*GRADIENTS, "stop"}
        flatten_gradients(root)
    for element in root.iter():
        tag = local_tag(element.tag)
        if not tag or any(local_tag(parent.tag) in {"title", "desc", "metadata", "namedview"}
                          for parent in element.iterancestors()):
            continue
        if tag not in supported:
            raise ValueError(f"Unsupported SVG element for vector graphs: {tag}")
        if tag == "svg" and element is not root:
            raise ValueError("Nested SVG viewports are unsupported")
        styles = {**element.attrib, **parse_style_dict(element.get("style"))}
        for attr in ("clip-path", "mask", "filter", "mix-blend-mode"):
            if styles.get(attr, "none") not in ("none", "normal"):
                raise ValueError(f"Unsupported SVG compositing property: {attr}")
        for attr in ("opacity", "fill-opacity", "stroke-opacity"):
            if styles.get(attr, "1").strip() not in ("1", "1.0", "100%"):
                raise ValueError(f"Unsupported SVG transparency: {attr}")
        if any("url(" in styles.get(attr, "").lower() for attr in ("fill", "stroke")):
            raise ValueError("Unsupported SVG paint server")
        if tag == "use":
            href = styles.get("href", styles.get("{http://www.w3.org/1999/xlink}href", ""))
            if not href.startswith("#"):
                raise ValueError("Only local SVG use references are supported")

    root.set("width", str(width))
    root.set("height", str(height))
    document = svg.SVG.parse(io.BytesIO(etree.tostring(root)))
    shapes, paints = [], []
    canvas = box(0, 0, width, height)

    def paint(area, colour):
        geometry = shapely.intersection(area, canvas, grid_size=grid)
        polygons = [part for part in shapely.get_parts(geometry)
                    if part.geom_type == "Polygon" and part.area > 0]
        if polygons:
            # One object per island of a path's full shape. A single path often holds many
            # separate shapes (every letter of a word); their pieces are not one object to be
            # joined behind an occluder. An island cut in two by a shape above it still is.
            whole = shapely.union_all(polygons, grid_size=grid)
            for island in shapely.get_parts(whole):
                if island.geom_type == "Polygon" and island.area > 0:
                    shapes.append(island)
                    paints.append((colour.red, colour.green, colour.blue, colour.alpha))
            if len(shapes) > MAX_SHAPES:
                raise ValueError("Too many painted shapes for a layer graph")

    for element in document.elements():
        if not isinstance(element, svg.Shape):
            continue
        fill = element.fill
        if fill is not None and fill.value is not None and fill.alpha != 0:
            if fill.alpha != 255:
                raise ValueError("Translucent SVG fills are unsupported")
            rings = list(path_rings(element, tolerance))
            if rings:
                single = Polygon(rings[0]) if len(rings) == 1 else None
                if single is not None and single.is_valid:
                    inside = [single]
                else:
                    lines = [LineString(ring) for ring in rings]
                    cells = polygonize(shapely.union_all(lines, grid_size=grid))
                    evenodd = element.values.get("fill-rule") == "evenodd"
                    inside = []
                    for cell in cells:
                        point = cell.representative_point()
                        count = winding(point.x, point.y, rings)
                        if (count % 2 if evenodd else count != 0):
                            inside.append(cell)
                paint(shapely.union_all(inside, grid_size=grid), fill)
        # The stroke is painted over the element's own fill, as a shape of its own.
        band = stroke_outline(element, tolerance, grid)
        if band is not None:
            paint(band, element.stroke)
    return canvas, shapes, paints


def face_boundaries(cells):
    sides = {}
    for face, polygon in enumerate(cells):
        polygon = orient(polygon, sign=-1)
        for ring in [polygon.exterior, *polygon.interiors]:
            points = list(ring.coords)
            for start, end in zip(points, points[1:]):
                key = tuple(sorted((start, end)))
                side = int(start > end)
                pair = sides.setdefault(key, [-1, -1])
                if pair[side] != -1:
                    raise ValueError("Arrangement contains overlapping face boundaries")
                pair[side] = face
    return sides


def drop_thin_parts(cells, colors, owners, coverage, components, linework, grid, radius, reach,
                    eps):
    """Cut the parts of regions that a tracer cannot see loose and give them to a neighbour.

    A region keeps what survives an opening by a disc of THIN_RADIUS: the parts at least
    2 x THIN_RADIUS wide. What is left over is the tip of a thin wedge, a neck between two
    lobes, or a hairline between two other regions. At a thin wedge the exact junction is the
    far tip, and a tracer finds the junction where the wedge has grown a pixel wide; a neck
    thinner than a pixel splits a region; a hairline thinner than a pixel does not keep the
    two regions beside it apart. Each loose part that reaches further than THIN_REACH from
    what is kept goes to the neighbouring region it shares the longest boundary with.
    Returns the new cells with their paints, sources and cover, and their boundaries, or None
    when nothing is thin.
    """
    cuts, loose = [], []
    for faces in components.values():
        region = shapely.union_all([cells[face] for face in faces], grid_size=grid)
        kept = region.buffer(-radius, quad_segs=4).buffer(radius, quad_segs=4)
        if kept.is_empty:
            continue    # thin all over: the small-region rule decides
        outline = region.boundary
        for part in shapely.get_parts(region.difference(kept)):
            if part.geom_type != "Polygon" or part.area < 1e-4:
                continue
            if max(kept.distance(Point(xy)) for xy in part.exterior.coords) < reach:
                continue    # the rounding of an ordinary corner
            made = False
            for arc in shapely.get_parts(part.boundary.difference(outline.buffer(eps))):
                if arc.geom_type != "LineString" or arc.length < 1e-6:
                    continue
                points = list(arc.coords)
                # The cut runs along the kept part and ends exactly on the region's outline.
                ends = [nearest_points(Point(point), outline)[1].coords[0]
                        for point in (points[0], points[-1])]
                cuts.append(LineString([ends[0], *points, ends[1]]))
                made = True
            if made:
                loose.append(part)
    if not cuts:
        return None
    pieces = [piece for piece in polygonize(shapely.union_all([linework, *cuts], grid_size=grid))
              if piece.area > 0]
    try:
        sides = face_boundaries(pieces)
    except ValueError:
        return None
    before, apart = STRtree(cells), STRtree(loose)
    source, thin = [], []
    for piece in pieces:
        inside = piece.representative_point()
        found = before.query(inside, predicate="within")
        source.append(int(found[0]) if len(found) else int(before.nearest(inside)))
        thin.append(len(apart.query(inside, predicate="within")) > 0)
    region_of = {}
    for root, faces in components.items():
        for face in faces:
            region_of[face] = root
    home = [region_of[index] for index in source]
    paint = [colors[index] for index in source]
    owner = [owners[index] for index in source]
    cover = [coverage[index] for index in source]
    shared = defaultdict(lambda: defaultdict(float))
    for (start, end), (left, right) in sides.items():
        if min(left, right) >= 0:
            shared[left][right] += math.dist(start, end)
            shared[right][left] += math.dist(start, end)
    for _ in range(3):
        settled = False
        for piece in [index for index, flag in enumerate(thin) if flag]:
            reach = {other: length for other, length in shared[piece].items()
                     if not thin[other] and home[other] != home[piece]}
            if reach:
                donor = max(reach, key=reach.get)
                paint[piece], owner[piece], cover[piece] = paint[donor], owner[donor], cover[donor]
                home[piece], thin[piece], settled = home[donor], False, True
        if not settled:
            break
    return pieces, paint, owner, cover, sides


def drawing_fingerprint(shapes, paints, width, height):
    """A name for the drawing itself, whatever file it came in.

    The same emoji turns up in several collections, saved by different tools: other
    attribute order, other number formatting, another size. Its painted shapes are the same,
    so the fingerprint is made of them: each shape's paint, its share of the page and where
    its centre lies, sorted. It is used to keep test drawings out of the training set.
    """
    page = max(width * height, 1e-9)
    marks = sorted((paint, round(shape.area / page, 4), round(shape.centroid.x / width, 3),
                    round(shape.centroid.y / height, 3)) for shape, paint in zip(shapes, paints))
    return hashlib.sha1(repr(marks).encode()).hexdigest()


def vector_graph_from_svg(svg_bytes, size=384, tolerance=0.05, merge_rgb_distance=0.0,
                          page_margin=2.0, tracer_view=True, trace_size=None, rules=None,
                          gradients=False):
    """The layer graph of an SVG, as a tracer would have it.

    With `gradients`, a shape filled with a gradient is taken as one region of the gradient's
    mean colour; without, such a drawing is refused.

    Coordinates are in a frame whose longer side is `size`. `trace_size` is the longer side,
    in pixels, of the raster a tracer would be given: what it cannot see (regions and parts
    of regions under about a pixel, the stub between two junctions a pixel apart, the border
    margin) is measured in those pixels. The default is a trace at the frame's own size.
    `rules` replaces any of SMALL_AREA, SMALL_WIDTH, THIN_RADIUS, THIN_REACH and SHORT_SPAN
    for this one graph: the training set is built with these varied, so the model does not
    lean on one exact cut-off.
    """
    rules = rules or {}
    small_area = rules.get("SMALL_AREA", SMALL_AREA)
    small_width = rules.get("SMALL_WIDTH", SMALL_WIDTH)
    thin_radius = rules.get("THIN_RADIUS", THIN_RADIUS)
    thin_reach = rules.get("THIN_REACH", THIN_REACH)
    short_span = rules.get("SHORT_SPAN", svg_layer_graph.SHORT_SPAN)
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.fromstring(svg_bytes, parser)
    if local_tag(root.tag) != "svg" or root.getroottree().docinfo.doctype:
        raise ValueError("Expected an SVG document without a document type declaration")
    transform = compute_letterbox_transform(root, target_size=size)
    width, height = transform.content_w, transform.content_h
    viewbox = (transform.vb_x, transform.vb_y, transform.vb_w, transform.vb_h)
    root.set("viewBox", " ".join(map(str, viewbox)))
    grid = tolerance / 32
    pixel = size / trace_size if trace_size else 1.0    # one traced pixel, in frame units
    page_margin *= pixel
    canvas, shapes, paints = paint_shapes(root, width, height, tolerance, grid, gradients)
    # Inkvec's Quality trace puts a 2 px transparent margin round a transparent raster whose
    # art reaches the border (crates/inkvec-cli/src/border.rs). The ground is then one face
    # running round the art, where the bare page would cut it into separate corners. The
    # graph keeps the page's own coordinates; the margin lies just outside them.
    frame = canvas
    if shapes and page_margin:
        painted = shapely.union_all(shapes, grid_size=grid)
        x0, y0, x1, y1 = painted.bounds
        at_border = min(x0, y0) < 1 or x1 > width - 1 or y1 > height - 1
        if at_border and painted.area < canvas.area - 1:
            frame = box(-page_margin, -page_margin, width + page_margin, height + page_margin)
    linework = shapely.union_all([frame.boundary, *(shape.boundary for shape in shapes)],
                                 grid_size=grid)
    cells = list(polygonize(linework))
    tree = STRtree(shapes)
    coverage = [set(tree.query(cell.representative_point(), predicate="within").tolist())
                for cell in cells]
    owners = [max(covering_shapes, default=-1) for covering_shapes in coverage]
    colors = [paints[owner] if owner >= 0 else (0, 0, 0, 0) for owner in owners]
    sides = face_boundaries(cells)

    parent = list(range(len(cells)))

    def find(face):
        while parent[face] != face:
            parent[face] = parent[parent[face]]
            face = parent[face]
        return face

    def join_equal_paint():
        """Cells of one paint that share a boundary are one region."""
        parent[:] = range(len(cells))
        for left, right in sides.values():
            if min(left, right) < 0:
                continue
            a, b = colors[left], colors[right]
            if a[3] == b[3] and math.dist(a[:3], b[:3]) <= merge_rgb_distance:
                parent[find(right)] = find(left)
        grouped = defaultdict(list)
        for face in range(len(cells)):
            grouped[find(face)].append(face)
        return grouped

    def absorb_small():
        """Give every region a tracer cannot see to the neighbour it shares most boundary with.

        The sizes were measured against Inkvec on 120 emoji and logos at 384 px
        (eval_inkvec_equivalence.py): it kept no region under 1 px wide and 11 of 12 regions
        under 9 px2 were gone, while regions 1.5 px wide and up were all kept. Most are slivers
        of no width between two paths that almost share an edge.
        """
        grouped = join_equal_paint()
        shared = defaultdict(list)
        for (start, end), (left, right) in sides.items():
            if min(left, right) >= 0:
                length = math.dist(start, end)
                shared[left].append((right, length))
                shared[right].append((left, length))
        for _ in range(8):
            outline = defaultdict(float)
            for (start, end), (left, right) in sides.items():
                a = find(left) if left >= 0 else -1
                b = find(right) if right >= 0 else -1
                if a != b:
                    outline[a] += math.dist(start, end)
                    outline[b] += math.dist(start, end)
            small = set()
            for root, faces in grouped.items():
                area = sum(cells[face].area for face in faces)
                if (area < small_area * pixel ** 2
                        or 2 * area / max(outline[root], 1e-9) < small_width * pixel):
                    small.add(root)
            moved = False
            for root in sorted(small, key=lambda root: sum(cells[f].area for f in grouped[root])):
                # The neighbouring region with the longest shared boundary, and the cell of it
                # that carries most of that boundary: its paint and source are adopted.
                reach, carrier = defaultdict(float), {}
                for face in grouped[root]:
                    for other, length in shared[face]:
                        target = find(other)
                        if target in small:
                            continue
                        reach[target] += length
                        if length > carrier.get(target, (0, None))[0]:
                            carrier[target] = (length, other)
                if not reach:
                    continue
                donor = carrier[max(reach, key=reach.get)][1]
                for face in grouped[root]:
                    colors[face], owners[face], coverage[face] = (
                        colors[donor], owners[donor], coverage[donor])
                moved = True
            if not moved:
                break
            grouped = join_equal_paint()
        return grouped

    components = join_equal_paint()
    if tracer_view:
        components = absorb_small()
        if thin_radius > 0:
            thinned = drop_thin_parts(cells, colors, owners, coverage, components, linework, grid,
                                      thin_radius * pixel, thin_reach * pixel, THIN_EPS * pixel)
            if thinned is not None:
                cells, colors, owners, coverage, sides = thinned
                components = absorb_small()

        # Two shapes of one paint that meet at a point are one region to a tracer when the
        # pixel at that point takes their paint, and two when it does not (the corners of a
        # checkerboard). The paint's share of a small disc round the point decides.
        corners = defaultdict(set)
        for (start, end), (left, right) in sides.items():
            for point in (start, end):
                corners[point].update(face for face in (left, right) if face >= 0)
        for point, faces in corners.items():
            by_paint = defaultdict(set)
            for face in faces:
                by_paint[colors[face]].add(find(face))
            for paint, roots in by_paint.items():
                if len(roots) < 2:
                    continue
                disc = Point(point).buffer(CONTACT_RADIUS * pixel)
                share = sum(cells[face].intersection(disc).area for face in faces
                            if colors[face] == paint) / disc.area
                if share > CONTACT_SHARE:
                    first, *rest = roots
                    for root in rest:
                        parent[find(root)] = find(first)
        components = defaultdict(list)
        for face in range(len(cells)):
            components[find(face)].append(face)
    ordered = sorted(components.values(), key=lambda faces: (colors[faces[0]], cells[faces[0]].bounds))
    regions, source_areas, region_of = [], [], {}
    for region_id, faces in enumerate(ordered):
        geometry = shapely.union_all([cells[i] for i in faces], grid_size=grid)
        source_area = defaultdict(float)
        paint_area = defaultdict(float)
        for face in faces:
            region_of[face] = region_id
            paint_area[colors[face]] += cells[face].area
            if owners[face] >= 0:
                source_area[owners[face]] += cells[face].area
        regions.append({
            "id": region_id,
            "rgba": max(paint_area, key=paint_area.get),
            "bbox": geometry.bounds,
            "area": geometry.area,
            "centroid": (geometry.centroid.x, geometry.centroid.y),
            "polygons": [
                {"outer": list(part.exterior.coords),
                 "holes": [list(hole.coords) for hole in part.interiors]}
                for part in shapely.get_parts(geometry)
            ],
        })
        source_areas.append(dict(source_area))

    segments, relations = [], {}
    for (start, end), (left, right) in sides.items():
        a, b = region_of.get(left, -1), region_of.get(right, -1)
        if a == b:
            continue
        if a > b:
            start, end, left, right, a, b = end, start, right, left, b, a
        segments.append((start, end, (a, b)))
        relation = None
        if min(left, right) >= 0 and min(owners[left], owners[right]) >= 0:
            if owners[right] in coverage[left]:
                relation = "left_occludes_right"
            elif owners[left] in coverage[right]:
                relation = "right_occludes_left"
            else:
                relation = "touching"
        relations[start, end] = relation

    if tracer_view:
        segments, renamed = contract_short_spans(segments, short_span * pixel)
        relations = {new: relations[old] for old, new in renamed.items() if new is not None}
    spans, junctions = chain_spans(segments)
    return {
        "fingerprint": drawing_fingerprint(shapes, paints, width, height),
        "width": width,
        "height": height,
        "regions": regions,
        "spans": spans,
        "junctions": junctions,
        "supervision": {
            "source_area_by_region": source_areas,
            "relation_by_span_segment": [
                [relations[start, end] for start, end in zip(span["points"], span["points"][1:])]
                for span in spans
            ],
        },
    }
