"""Parallel SVG graph generation and shape-bucketed tensor cache for training."""

from __future__ import annotations

import argparse
import hashlib
import math
import signal
import json
import multiprocessing
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from lxml import etree
from lxml.etree import XMLSyntaxError

from prepare_svgs import generate_synthetic_svg
from svg_layer_graph import normalized_silhouette
import svg_layer_graph
import svg_vector_graph
from svg_vector_graph import vector_graph_from_svg

SVG_RULES = {"SMALL_AREA": svg_vector_graph.SMALL_AREA, "SMALL_WIDTH": svg_vector_graph.SMALL_WIDTH,
             "THIN_RADIUS": svg_vector_graph.THIN_RADIUS, "THIN_REACH": svg_vector_graph.THIN_REACH,
             "SHORT_SPAN": svg_layer_graph.SHORT_SPAN}


RELATIONS = {"left_occludes_right": 0, "right_occludes_left": 1, "touching": 2}


def contour_pair_svg(seed):
    """Balance a cut shape with two unrelated fragments of exactly the same paint."""
    rng = random.Random(seed)
    red, other = (f"#{rng.randrange(0x1000000):06x}" for _ in range(2))
    center = rng.randint(102, 154)
    left, height = rng.randint(37, 48), rng.randrange(126, 151, 2)
    y, width = (256 - height) // 2, rng.randrange(18, 40, 2)
    start, end = center - width // 2, center + width // 2
    if seed % 4 == 0:
        base = f'<ellipse cx="{center}" cy="128" rx="{center-left}" ry="{height/2}" fill="{red}"/>'
    elif seed % 4 == 1:
        offset = rng.choice((-1, 1)) * rng.randint(6, 22)
        base = (f'<rect x="{left}" y="{y}" width="{start-left}" height="{height}" fill="{red}"/>'
                f'<rect x="{end}" y="{y+offset}" width="{256-left-end}" height="{height}" fill="{red}"/>')
    else:
        base = f'<rect x="{left}" y="{y}" width="{256-2*left}" height="{height}" fill="{red}"/>'
    angle = rng.choice((0, 90, 180, 270))
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        f'<g transform="rotate({angle} 128 128)">{base}'
        f'<rect x="{start}" y="18" width="{width}" height="220" fill="{other}"/></g></svg>'
    )


SPAN_POINTS = 16          # must equal layer_graph_model.SPAN_POINTS
DIRECTION_WINDOW = 4.0    # pixels of boundary a junction direction is measured over
ENDS = (("start_junction", False), ("end_junction", True))


def end_direction(points, at_end):
    """Unit direction in which a boundary leaves one of its ends, over a short window.

    One polyline segment can be a few hundredths of a pixel long, so its own direction is noise.
    """
    points = points[::-1] if at_end else points
    travelled = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    reach = min(DIRECTION_WINDOW, travelled[-1] / 2)
    delta = np.array([np.interp(reach, travelled, points[:, axis]) for axis in (0, 1)]) - points[0]
    length = np.linalg.norm(delta)
    return delta / length if length > 1e-9 else np.zeros(2)


def region_perimeters(graph):
    """Outline length of every region, holes included; kept on the graph."""
    if "perimeter" not in graph:
        def length(ring):
            ring = np.asarray(ring, dtype=np.float64)
            return float(np.linalg.norm(np.diff(ring, axis=0), axis=1).sum())

        graph["perimeter"] = [
            sum(length(polygon["outer"]) + sum(map(length, polygon["holes"]))
                for polygon in region["polygons"])
            for region in graph["regions"]
        ]
    return graph["perimeter"]


def span_features(span, graph, junction_spans, unit):
    """Page-frame description of one shared boundary; layout in layer_graph_model.py."""
    points = np.asarray(span["points"], dtype=np.float64)
    steps = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    at = np.linspace(0, steps[-1], SPAN_POINTS)
    samples = np.column_stack([np.interp(at, steps, points[:, axis]) for axis in range(2)])
    chord = points[-1] - points[0]
    chord_length = np.linalg.norm(chord)
    if span["closed"] or chord_length < 1e-9:
        off_chord = 0.5
    else:
        rel = points - points[0]
        off_chord = float(np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0]).max()
                          / chord_length / max(steps[-1], 1e-9))
    # How far the span turns between leaving its start and arriving at its end, signed by the
    # side it bulges to (the sign of the area between the span and its chord; an angle alone
    # has no stable sign at a half turn). The sign flips when the span is walked the other
    # way, so it is stored as two one-sided values that swap with the faces.
    leave, arrive = end_direction(points, False), -end_direction(points, True)
    x, y = points[:, 0], points[:, 1]
    swept = float(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    turn = math.copysign(math.acos(float(np.clip(leave @ arrive, -1, 1))) / math.pi, swept)
    if abs(swept) < 1e-9:
        turn = 0.0
    sides = [span["left"], span["right"]]
    perimeter = region_perimeters(graph)
    fills = [np.asarray(graph["regions"][face]["rgba"][:3], dtype=np.float64) if face >= 0
             else np.zeros(3) for face in sides]
    shares = [min(1.0, steps[-1] / max(perimeter[face], 1e-9)) if face >= 0 else 0.0
              for face in sides]
    geometry = [*samples.ravel() / unit, steps[-1] / unit, float(span["closed"]),
                float(span["left"] < 0 or span["right"] < 0), off_chord,
                float(np.linalg.norm(fills[0] - fills[1])) / 441.7,
                max(turn, 0.0), max(-turn, 0.0), *shares]
    for key, at_end in ENDS:
        junction = span[key]
        if junction is None:
            geometry.extend([0.0] * 11)
            continue
        incident = junction_spans[junction]
        own = end_direction(points, at_end)
        geometry.extend([len(incident) / 4, *own])
        for side in ("left", "right"):
            # The other boundary of this face at the junction. With several, keep the one that
            # runs straightest on from this span: the contour that passes through the junction.
            face, best = span[side], None
            for index in incident:
                candidate = graph["spans"][index]
                if index == span["id"] or face not in (candidate["left"], candidate["right"]):
                    continue
                candidate_points = np.asarray(candidate["points"], dtype=np.float64)
                for candidate_key, candidate_end in ENDS:
                    if candidate[candidate_key] == junction:
                        direction = end_direction(candidate_points, candidate_end)
                        straightness = float(own @ direction)
                        if best is None or straightness < best[0]:
                            best = straightness, direction
            geometry.extend([*best[1], 1.0, best[0]] if best else [0.0] * 4)
    return geometry


def shape_facts(face, sampled, perimeter, graph, unit):
    """Shape measurements Inkvec also has for a traced face (primitive fits, stroke widths)."""
    parts = [Polygon(polygon["outer"], polygon["holes"]) for polygon in face["polygons"]]
    whole = parts[0] if len(parts) == 1 else shapely.union_all(parts)
    area = max(face["area"], 1e-9)
    hull = whole.convex_hull.area
    box = whole.minimum_rotated_rectangle.area
    # Circle misfit of the largest outline: spread of its radius about its own centre.
    largest = max(range(len(parts)), key=lambda index: parts[index].exterior.length)
    outline = np.asarray(sampled[largest]["outer"], dtype=np.float64)
    radius = np.linalg.norm(outline - outline.mean(axis=0), axis=1)
    x0, y0, x1, y1 = face["bbox"]
    on_edge = min(x0, y0, graph["width"] - x1, graph["height"] - y1) < 0.5
    return [min(perimeter / unit, 8.0) / 8, min(1.0, 4 * math.pi * area / max(perimeter, 1e-9) ** 2),
            min(1.0, area / hull) if hull > 0 else 0.0, 2 * area / max(perimeter, 1e-9) / unit,
            min(1.0, float(radius.std() / max(radius.mean(), 1e-9))),
            min(1.0, area / box) if box > 0 else 0.0, float(on_edge)]


MAP_OVERSAMPLE = 4        # sub-samples per map pixel side: 16 coverage samples per pixel


def fill_ring(image, ring, value):
    """Set the pixels whose centre lies inside a closed ring (even-odd scanline fill).

    `ring` holds (x, y) with pixel centres at integer coordinates. Each edge owns the rows
    y0 <= row < y1 and each row is filled from the first centre at or right of a crossing, so
    rings that share an edge split its pixels with no overlap and no gap.
    """
    height, width = image.shape
    x0, y0 = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    low = np.clip(np.ceil(np.minimum(y0, y1)), 0, height).astype(np.int64)
    high = np.clip(np.ceil(np.maximum(y0, y1)), 0, height).astype(np.int64)
    spans = high - low
    edges = np.flatnonzero(spans > 0)
    if not len(edges):
        return
    counts = spans[edges]
    edge = np.repeat(edges, counts)
    rows = low[edge] + np.arange(len(edge)) - np.repeat(counts.cumsum() - counts, counts)
    crossing = x0[edge] + (rows - y0[edge]) * (x1[edge] - x0[edge]) / (y1[edge] - y0[edge])
    columns = np.clip(np.ceil(crossing), 0, width).astype(np.int64)
    top, left = rows.min(), columns.min()
    box_height, box_width = rows.max() + 1 - top, columns.max() + 1 - left
    toggles = np.bincount((rows - top) * box_width + columns - left,
                          minlength=box_height * box_width).reshape(box_height, box_width)
    inside = (toggles.cumsum(axis=1) & 1).astype(bool)[:, :width - left]
    image[top:top + box_height, left:left + inside.shape[1]][inside] = value


def region_map(graph, size, top):
    """Box-filtered region map of the page: for each pixel, the `top` regions that cover most
    of it and their share (0..255).

    The map uses the graph's own frame: the image's longer side spans `size` pixels and the
    shorter side fills only its share, so any aspect ratio fits without stretching. Pixels off
    the page list region 0 with share 0.
    """
    fine = size * MAP_OVERSAMPLE
    scale = fine / max(graph["width"], graph["height"])
    parts = []
    for region in graph["regions"]:
        for polygon in region["polygons"]:
            outer = np.asarray(polygon["outer"], dtype=np.float64) * scale
            x, y = outer[:, 0], outer[:, 1]
            area = abs(float(x @ np.roll(y, 1) - y @ np.roll(x, 1))) / 2
            # fill_ring tests pixel centres at integer coordinates; the graph puts pixel corners
            # there.
            parts.append((area, region["id"], outer - 0.5))
    image = np.zeros((fine, fine), dtype=np.int32)
    # Regions tile the page, so painting outer rings from the largest down leaves every region
    # that sits in another's hole on top of it. Stored value is the region id plus one.
    for _, region_id, outer in sorted(parts, key=lambda part: -part[0]):
        fill_ring(image, outer, region_id + 1)
    cells = MAP_OVERSAMPLE ** 2
    labels = (image.reshape(size, MAP_OVERSAMPLE, size, MAP_OVERSAMPLE)
              .transpose(0, 2, 1, 3).reshape(size * size, cells))
    ids = np.zeros((size * size, top), dtype=np.int16)
    weights = np.zeros((size * size, top), dtype=np.uint8)
    # Most pixels lie inside one region. Only the pixels on a boundary need counting.
    pure = (labels == labels[:, :1]).all(axis=1)
    inside = pure & (labels[:, 0] > 0)
    ids[inside, 0] = labels[inside, 0] - 1
    weights[inside, 0] = 255
    mixed = np.flatnonzero(~pure)
    labels = labels[mixed]
    counts = (labels[:, :, None] == labels[:, None, :]).sum(axis=-1)
    counts[labels == 0] = 0
    rows = np.arange(len(mixed))
    for rank in range(top):
        best = counts.argmax(axis=1)
        value, count = labels[rows, best], counts[rows, best]
        ids[mixed, rank] = np.where(count > 0, value - 1, 0)
        weights[mixed, rank] = np.round(count * (255 / cells))
        counts[labels == value[:, None]] = 0
    return ids.reshape(size, size, top), weights.reshape(size, size, top)


MAX_SVG_BYTES = 300_000   # larger files are illustrations, not logos, and cost seconds each
MAX_REGIONS, MAX_RINGS, MAX_SPANS = 160, 256, 512
RECORD_SECONDS = 30       # one file may not hold up a whole build
THIN_WIDTH = 0.35         # pixels: a region thinner than this is a sliver between two paths
THIN_AREA = 1.0           # square pixels


class RecordTimeout(Exception):
    pass


def _timed_out(signum, frame):
    raise RecordTimeout


def make_record(task):
    """One training record from a seed, a file path or a (name, svg bytes) pair.

    Returns (name, split, tensors) or (name, reason, None). Never raises: a corpus of a hundred
    thousand files from the wild always holds a few that break a parser or a geometry library.
    """
    source, samples, size, *page = task
    map_size, map_top, *rest = page or (128, 3)
    val_percent = rest[0] if rest else 20
    vary = bool(rest[1]) if len(rest) > 1 else False
    held_out = held_out_drawings(rest[2]) if len(rest) > 2 and rest[2] else frozenset()
    if isinstance(source, int):
        raw = (contour_pair_svg(source) if source % 7 < 4 else
               generate_synthetic_svg(source, n_layers=4 + source % 5)).encode()
        name = f"synthetic:{source}"
    elif isinstance(source, tuple):
        name, raw = source
        raw = raw.encode() if isinstance(raw, str) else raw
    else:
        raw = Path(source).read_bytes()
        name = source
    if len(raw) > MAX_SVG_BYTES:
        return name, "file too large", None
    alarm = getattr(signal, "SIGALRM", None)    # absent on Windows
    if alarm is not None:
        previous = signal.signal(alarm, _timed_out)
        signal.alarm(RECORD_SECONDS)
    try:
        return build_record(name, raw, samples, size, map_size, map_top, val_percent, vary,
                            held_out, radio_size=rest[3] if len(rest) > 3 else 0)
    except RecordTimeout:
        return name, "timed out", None
    except (ValueError, XMLSyntaxError, GEOSException) as exc:
        return name, str(exc)[:60], None
    except Exception as exc:  # noqa: BLE001 - see the docstring
        return name, f"{type(exc).__name__} in the builder", None
    finally:
        if alarm is not None:
            signal.alarm(0)
            signal.signal(alarm, previous)


PIECE_POINTS = 8          # points per boundary piece; neighbours share their end point
PIECE_STEP = 2.0          # pixels between points, at the 384 px frame
MAX_PIECES = 1024         # per drawing; a longer total boundary is sampled more coarsely


def boundary_pieces(graph, rows, unit):
    """Every shared boundary cut into short pieces of PIECE_POINTS points, in page coordinates.

    These are the outline tokens of the flat model. A boundary is sampled about every
    PIECE_STEP pixels, which is as fine as a trace resolves, so a short boundary costs one
    piece and a long one many, where a fixed 1,024 samples per outline spends the same on a
    square as on a silhouette. A boundary of n pieces has 7 n + 1 points evenly spaced along
    it; piece k holds points 7 k to 7 k + 7. Returns the pieces [P, 8, 2], and for each its
    span row, its index in the boundary and the boundary's piece count.
    """
    span = PIECE_POINTS - 1
    lines, lengths = [], []
    for index in rows:
        points = np.asarray(graph["spans"][index]["points"], dtype=np.float64)
        travelled = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        lines.append((points, travelled))
        lengths.append(travelled[-1])
    step = PIECE_STEP * span
    wanted = [max(1, round(length / step)) for length in lengths]
    if sum(wanted) > MAX_PIECES:
        step *= sum(wanted) / MAX_PIECES
        wanted = [max(1, int(length / step)) for length in lengths]
    pieces, owner, place, count = [], [], [], []
    for row, ((points, travelled), n) in enumerate(zip(lines, wanted)):
        at = np.linspace(0, travelled[-1], span * n + 1)
        xy = np.column_stack([np.interp(at, travelled, points[:, axis]) for axis in (0, 1)]) / unit
        for k in range(n):
            pieces.append(xy[span * k:span * k + PIECE_POINTS])
            owner.append(row)
            place.append(k)
            count.append(n)
    return (np.asarray(pieces, dtype=np.float32).reshape(len(pieces), PIECE_POINTS, 2),
            np.asarray(owner, dtype=np.int64), np.asarray(place, dtype=np.int64),
            np.asarray(count, dtype=np.int64))


def graph_inputs(graph, samples, map_size, map_top):
    """Everything the model reads, from a graph alone: the same code serves graphs built from
    SVG paths (training) and graphs built from an Inkvec trace (use, `inkvec_graph.py`).

    Returns the tensors, the graph's span index behind each span row, and which regions are
    slivers. Lengths in the graph are in its own pixels; the features divide them by the
    longer side, and the pixel windows (junction directions, sliver width) assume the 384 px
    frame the training graphs use.
    """
    unit = max(graph["width"], graph["height"])
    region, xy, ring_region, hole, slivers = [], [], [], [], []
    neighbours = [set() for _ in graph["regions"]]
    corners = [set() for _ in graph["regions"]]
    for edge in graph["spans"]:
        for face, other in ((edge["left"], edge["right"]), (edge["right"], edge["left"])):
            if face >= 0:
                neighbours[face].add(other)
                corners[face].update({edge["start_junction"], edge["end_junction"]} - {None})
    perimeters = region_perimeters(graph)

    def turned(ring, positive):
        # One walking direction for every outline and the other for every hole, whichever
        # way the graph's builder happened to store them: the contour encoder reads order.
        points = np.asarray(ring, dtype=np.float64)
        x, y = points[:, 0], points[:, 1]
        return ring if (float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) > 0) == positive else ring[::-1]

    for face in graph["regions"]:
        polygons = normalized_silhouette(
            [{"outer": turned(polygon["outer"], True),
              "holes": [turned(hole, False) for hole in polygon["holes"]]}
             for polygon in face["polygons"]], samples, as_array=True)
        region.append([*(np.asarray(face["rgba"]) / 255), *(np.asarray(face["bbox"]) / unit),
                       *(np.asarray(face["centroid"]) / unit), face["area"] / unit**2,
                       sum(len(p["holes"]) for p in polygons) / 8,
                       *shape_facts(face, polygons, perimeters[face["id"]], graph, unit),
                       len(neighbours[face["id"]]) / 16, len(corners[face["id"]]) / 16])
        # A sliver between two almost-coincident paths is a node the tracer would never
        # produce. It stays in the graph, but nothing is learned from it.
        slivers.append(face["area"] < THIN_AREA
                       or 2 * face["area"] / max(perimeters[face["id"]], 1e-9) < THIN_WIDTH)
        for polygon in polygons:
            for is_hole, contour in [(0, polygon["outer"]), *((1, h) for h in polygon["holes"])]:
                xy.append(contour)
                ring_region.append(face["id"])
                hole.append(is_hole)
    left, right, span, rows, starts, ends = [], [], [], [], [], []
    junction_spans = {j["id"]: j["spans"] for j in graph["junctions"]}
    for index, edge in enumerate(graph["spans"]):
        if edge["left"] < 0 or edge["right"] < 0:
            continue
        left.append(edge["left"])
        right.append(edge["right"])
        span.append(span_features(edge, graph, junction_spans, unit))
        rows.append(index)
        starts.append(-1 if edge["start_junction"] is None else edge["start_junction"])
        ends.append(-1 if edge["end_junction"] is None else edge["end_junction"])
    piece, piece_span, piece_k, piece_n = boundary_pieces(graph, rows, unit)
    values = {
        # float32: 16-bit steps are 0.0005 of the frame, several degrees of direction per sample.
        "xy": np.asarray(xy, dtype=np.float32).reshape(len(xy), samples, 2),
        "ring_region": np.asarray(ring_region, dtype=np.int64),
        "ring_valid": np.ones(len(xy), dtype=bool),
        "hole": np.asarray(hole, dtype=np.int64),
        "region": np.asarray(region, dtype=np.float32),
        "region_valid": np.ones(len(region), dtype=bool),
        "span": np.asarray(span, dtype=np.float32).reshape(len(span), -1),
        "span_left": np.asarray(left, dtype=np.int64),
        "span_right": np.asarray(right, dtype=np.int64),
        "span_valid": np.ones(len(span), dtype=bool),
        # Which junction each span starts and ends at (-1: a closed loop), and the pieces.
        "span_start": np.asarray(starts, dtype=np.int64),
        "span_end": np.asarray(ends, dtype=np.int64),
        "piece": piece,
        "piece_span": piece_span,
        "piece_k": piece_k,
        "piece_n": piece_n,
        "piece_valid": np.ones(len(piece), dtype=bool),
    }
    if map_size:
        values["map_ids"], values["map_weights"] = region_map(graph, map_size, map_top)
    return values, rows, slivers


def varied_build(digest, raw, size):
    """A tracer's-eye graph of one drawing under randomly varied conditions.

    Every training drawing is built once, under its own draw of: the size it would be traced
    at, each cut-off for what a tracer can see, whether neighbours with close fills are one
    region, and whether the drawing sits on an opaque page. The ranges cover the differences
    measured between these graphs and Inkvec's (eval_inkvec_equivalence.py). The draw is
    fixed by the drawing's hash, so a rebuilt cache is the same cache.
    """
    rng = random.Random(digest)
    trace_size = round(math.exp(rng.uniform(math.log(256), math.log(1536))))
    rules = {
        "SMALL_AREA": SVG_RULES["SMALL_AREA"] * math.exp(rng.uniform(-0.7, 0.7)),
        "SMALL_WIDTH": SVG_RULES["SMALL_WIDTH"] * rng.uniform(0.75, 1.35),
        "THIN_RADIUS": SVG_RULES["THIN_RADIUS"] * rng.uniform(0.6, 1.5),
        "THIN_REACH": SVG_RULES["THIN_REACH"] * rng.uniform(0.7, 1.5),
        "SHORT_SPAN": SVG_RULES["SHORT_SPAN"] * rng.uniform(0.6, 1.8),
    }
    merge = rng.uniform(4, 30) if rng.random() < 0.2 else 0.0
    if rng.random() < 0.3:
        colour = "#ffffff" if rng.random() < 0.6 else f"#{rng.randrange(0x1000000):06x}"
        raw = on_opaque_page(raw, colour, size)
    return vector_graph_from_svg(raw, size, merge_rgb_distance=merge, trace_size=trace_size,
                                 rules=rules)


def on_opaque_page(raw, colour, size):
    """The drawing with an opaque page of `colour` painted under it."""
    from render_labels import compute_letterbox_transform

    drawing = etree.fromstring(raw, etree.XMLParser(resolve_entities=False, no_network=True))
    frame = compute_letterbox_transform(drawing, target_size=size)
    drawing.insert(0, etree.Element("{http://www.w3.org/2000/svg}rect", {
        "x": str(frame.vb_x), "y": str(frame.vb_y), "width": str(frame.vb_w),
        "height": str(frame.vb_h), "fill": colour}))
    return etree.tostring(drawing)


def graph_labels(graph, rows, slivers):
    """What the model is to learn, from an SVG graph's sources: for every pair of regions
    whether they are one object (1), two (0) or unknown (-1), and for every span row which
    side covers the other (RELATIONS) or unknown (-1)."""
    owner = []
    for face, labels, thin in zip(graph["regions"],
                                  graph["supervision"]["source_area_by_region"], slivers):
        source_id = max(labels, key=labels.get) if labels else -1
        reliable = source_id >= 0 and labels[source_id] >= 0.9 * face["area"] and not thin
        owner.append(source_id if reliable else -1)
    owner = np.asarray(owner)
    same = (owner[:, None] == owner).astype(np.int8)
    same[~np.triu((owner[:, None] >= 0) & (owner >= 0), k=1)] = -1
    span_class = []
    relations = graph["supervision"]["relation_by_span_segment"]
    for index in rows:
        edge, unique = graph["spans"][index], set(relations[index])
        known = len(unique) == 1 and not (slivers[edge["left"]] or slivers[edge["right"]])
        span_class.append(RELATIONS.get(next(iter(unique)), -1) if known else -1)
    return same, span_class


_HELD_OUT = {}


def held_out_drawings(file):
    """The fingerprints in a JSON list file, read once per process."""
    if file not in _HELD_OUT:
        _HELD_OUT[file] = frozenset(json.loads(Path(file).read_text(encoding="utf-8")))
    return _HELD_OUT[file]


def radio_image(rgba, size):
    """Align the image with the graph's top-left, aspect-preserving square frame."""
    from PIL import Image

    h, w = rgba.shape[:2]
    scale = size / max(h, w)
    scaled = (max(1, round(w * scale)), max(1, round(h * scale)))
    background = (235, 235, 235)
    panel = Image.new("RGB", (size, size), background)
    composite = Image.new("RGBA", (w, h), (*background, 255))
    composite = Image.alpha_composite(composite, Image.fromarray(rgba)).convert("RGB")
    panel.paste(composite.resize(scaled, Image.Resampling.LANCZOS), (0, 0))
    return np.asarray(panel).transpose(2, 0, 1).copy()


def build_record(name, raw, samples, size, map_size, map_top, val_percent, vary=False,
                 held_out=frozenset(), radio_size=0):
    digest = hashlib.sha256(raw).digest()
    split = "val" if int.from_bytes(digest[:4], "big") % 100 < val_percent else "train"
    # Validation drawings are always built by the plain rules, so its numbers compare
    # between runs.
    graph = (varied_build(digest, raw, size) if vary and split == "train"
             else vector_graph_from_svg(raw, size))
    if graph["fingerprint"] in held_out:
        return name, "held out for testing", None
    if len(graph["regions"]) > MAX_REGIONS or len(graph["spans"]) > MAX_SPANS:
        return name, "too many regions or spans", None
    values, rows, slivers = graph_inputs(graph, samples, map_size, map_top)
    same, span_class = graph_labels(graph, rows, slivers)
    if not rows or not (np.any(same >= 0) or any(label >= 0 for label in span_class)):
        return name, "no supervised region pairs or spans", None
    if len(values["xy"]) > MAX_RINGS:
        return name, "too many rings", None
    values["same"] = same
    values["span_class"] = np.asarray(span_class)
    if radio_size:
        from render_labels import _render_svg_bytes_rgba, compute_letterbox_transform

        root = etree.fromstring(raw)
        t = compute_letterbox_transform(root, target_size=radio_size)
        root.set("viewBox", f"{t.vb_x} {t.vb_y} {t.vb_w} {t.vb_h}")
        rgba = _render_svg_bytes_rgba(etree.tostring(root), t.content_w, t.content_h)
        values["radio_rgb"] = radio_image(rgba, radio_size)
    return name, split, values


def parquet_svgs(file, limit):
    """(name, svg text) for the rows of one parquet file, spread evenly when `limit` is set."""
    import pyarrow.parquet as pq

    table = pq.ParquetFile(file)
    total = table.metadata.num_rows
    keep = max(1, total // limit) if limit else 1
    row, found = 0, []
    for batch in table.iter_batches(batch_size=2048, columns=["Svg"]):
        for text in batch.column("Svg").to_pylist():
            if text and row % keep == 0 and (not limit or len(found) < limit):
                found.append((f"{Path(file).stem}:{row}", text))
            row += 1
        if limit and len(found) >= limit:
            break
    return found


def ceil_bucket(size):
    for limit in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        if size <= limit:
            return limit
    return (size + 63) // 64 * 64


RING_BUDGET = 1024        # outline rings per batch: the contour encoder's memory grows with it


def bucket_batch(limits, batch_size):
    """Scenes per batch in one size bucket. Scenes with many rings get smaller batches, so a
    batch of the largest logos costs the GPU about what a batch of the smallest does."""
    return max(1, min(batch_size, RING_BUDGET // limits[1]))


def pack(records, limits, batch_size):
    regions, rings, spans, pieces = limits
    axes = {key: {"region": regions, "ring": rings, "span": spans, "piece": pieces}[kind]
            for kind, keys in (
                ("region", ("region", "region_valid")),
                ("ring", ("xy", "ring_region", "ring_valid", "hole")),
                ("span", ("span", "span_left", "span_right", "span_class", "span_valid",
                          "span_start", "span_end")),
                ("piece", ("piece", "piece_span", "piece_k", "piece_n", "piece_valid")),
            ) for key in keys}
    output = {}
    for key, sample in records[0].items():
        if key.startswith("map_") or key == "radio_rgb":
            shape = sample.shape
        else:
            shape = (regions, regions) if key == "same" else (axes[key], *sample.shape[1:])
        result = np.full((batch_size, *shape), -1 if key in {"same", "span_class"} else 0,
                         dtype=sample.dtype)
        for i, record in enumerate(records):
            value = record[key]
            result[(i, *(slice(0, n) for n in value.shape))] = value
        output[key] = result
    return output


def build_cache(tasks, output, batch_size, workers):
    import torch

    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Use an empty cache directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    pending, batches = defaultdict(list), defaultdict(list)
    manifest, skipped = [], Counter()
    written = Counter()
    start = time.perf_counter()

    def flush(key):
        split, limits = key
        items = batches.pop(key)
        name = f"{split}-{len(manifest):06}.pt"
        stored_batch = max(count for _, count in items)
        torch.save({field: torch.from_numpy(np.stack([batch[field][:stored_batch] for batch, _ in items]))
                    for field in items[0][0]}, output / name)
        manifest.append({"file": name, "split": split, "limits": limits,
                         "counts": [count for _, count in items]})

    def add_batch(key, records):
        batches[key].append((pack(records, key[1], bucket_batch(key[1], batch_size)),
                             len(records)))
        if len(batches[key]) == 4:
            flush(key)

    def add(result):
        _, split, values = result
        if values is None:
            skipped[split[:60]] += 1
            return
        limits = tuple(ceil_bucket(len(values[k])) for k in ("region", "xy", "span", "piece"))
        key = split, limits
        pending[key].append(values)
        written[split] += 1
        if len(pending[key]) == bucket_batch(limits, batch_size):
            add_batch(key, pending.pop(key))

    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            window = 256 * workers
            for offset in range(0, len(tasks), window):
                for result in pool.map(make_record, tasks[offset:offset + window], chunksize=8):
                    add(result)
    else:
        for task in tasks:
            add(make_record(task))
    for key, records in pending.items():
        add_batch(key, records)
    for key in list(batches):
        flush(key)
    elapsed = time.perf_counter() - start
    index = {"shards": manifest, "split_counts": written, "skips": skipped,
             "scene_per_second": sum(written.values()) / elapsed, "seconds": elapsed,
             "samples": tasks[0][1], "batch_size": batch_size,
             "span_features": 2 * SPAN_POINTS + 31, "region_features": 21,
             "piece_points": PIECE_POINTS,
             "map_size": tasks[0][3], "map_top": tasks[0][4],
             "vary": bool(tasks[0][6]) if len(tasks[0]) > 6 else False,
             "radio_size": tasks[0][8] if len(tasks[0]) > 8 else 0}
    (output / "manifest.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in index.items() if k != "shards"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--svg-dir", type=Path)
    parser.add_argument("--parquet", type=Path, nargs="*", default=[],
                        help="Parquet files with one SVG document per row in the column `Svg`")
    parser.add_argument("--max-per-parquet", type=int, default=0,
                        help="Rows read from each parquet file, zero for all")
    parser.add_argument("--exclude", type=Path,
                        help="JSON list of drawing fingerprints to leave out: the test drawings")
    parser.add_argument("--fingerprints", type=Path,
                        help="Write the fingerprints of the given drawings to this file and stop")
    parser.add_argument("--vary", action="store_true",
                        help="Build each training drawing under randomly varied tracing "
                             "conditions (size, cut-offs, close fills, opaque page)")
    parser.add_argument("--val-percent", type=int, default=20,
                        help="Share of scenes held out, chosen by a hash of the SVG bytes")
    parser.add_argument("--synthetic", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--map-size", type=int, default=128,
                        help="Pixels along the longer side of the region map; 0 writes no map")
    parser.add_argument("--map-top", type=int, default=3,
                        help="Regions kept per map pixel, by coverage")
    parser.add_argument("--radio-size", type=int, default=0,
                        help="Include rendered RGB for frozen RADIO extraction, typically 512")
    args = parser.parse_args()
    if args.map_size < 0 or args.map_size % 4 or args.map_top < 1:
        parser.error("Use a region map size divisible by four and keep at least one region per pixel")
    if args.radio_size and (args.vary or args.map_size == 0 or args.radio_size < 256
                            or args.radio_size % 16):
        parser.error("RADIO requires a region map, a size of at least 256 divisible by 16, and plain SVGs")
    sources = list(range(args.synthetic))
    if args.svg_dir:
        sources.extend(str(p) for p in sorted(args.svg_dir.rglob("*.svg")))
    for file in args.parquet:
        sources.extend(parquet_svgs(file, args.max_per_parquet))
    if not sources or min(args.workers, args.batch_size, args.size, args.samples) < 1 or args.samples % 4:
        parser.error("Supply SVGs or synthetic scenes, positive dimensions and samples divisible by four")
    if args.fingerprints:
        found = set()
        for source in sources:
            raw = source[1] if isinstance(source, tuple) else Path(source).read_bytes()
            try:
                found.add(vector_graph_from_svg(raw.encode() if isinstance(raw, str) else raw,
                                                args.size)["fingerprint"])
            except Exception:  # noqa: BLE001 - a drawing the builder refuses cannot be a test drawing
                continue
        args.fingerprints.write_text(json.dumps(sorted(found)), encoding="utf-8")
        print(f"{len(found)} fingerprints from {len(sources)} drawings")
        return
    random.Random(0).shuffle(sources)
    build_cache([(source, args.samples, args.size, args.map_size, args.map_top, args.val_percent,
                  args.vary, str(args.exclude) if args.exclude else "", args.radio_size)
                 for source in sources],
                args.output, args.batch_size, args.workers)


if __name__ == "__main__":
    main()
