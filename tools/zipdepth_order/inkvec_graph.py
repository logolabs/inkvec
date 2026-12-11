"""Build the layer graph from an Inkvec trace.

`svg_vector_graph.vector_graph_from_svg` builds the graph the model trains on from SVG paths.
This module builds the same structure from what Inkvec has after tracing a raster: its planar
map (`INKVEC_DUMP_MAP`, see `crates/inkvec-cli/src/pipeline.rs`) and the raster itself for the
fills. `prepare_layer_graphs.graph_inputs` then turns either graph into the model's tensors, so
training and use read the same features from the same code.
"""

from __future__ import annotations

import os
import struct
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon

from prepare_layer_graphs import fill_ring
import svg_layer_graph
import svg_vector_graph
from svg_layer_graph import chain_spans, contract_short_spans

OUTSIDE = 65535           # the map's face id for "off the image"
FRAME = 384               # longer side of the frame the training graphs use, in pixels
SNAP = 4                  # decimals kept when two edges must agree on a shared point


def read_map(data):
    """Decode a map dump: (width, height, face count, edges). Points come back with pixel
    corners at integer coordinates; the dump puts pixel centres there."""
    width, height, faces, count = struct.unpack_from("<4I", data)
    offset, edges = 16, []
    for _ in range(count):
        left, right, closed, n = struct.unpack_from("<IIBI", data, offset)
        offset += 13
        raw = np.frombuffer(data, dtype="<f4", count=3 * n, offset=offset).reshape(n, 3)
        offset += 12 * n
        points = np.round(raw[:, :2].astype(np.float64) + 0.5, SNAP)
        if closed and not np.array_equal(points[0], points[-1]):
            # A closed edge is stored without its closing point.
            points = np.vstack([points, points[:1]])
        edges.append({
            "left": -1 if left == OUTSIDE else int(left),
            "right": -1 if right == OUTSIDE else int(right),
            "closed": bool(closed),
            "points": points,
            "sigma": raw[:, 2].astype(np.float64),
        })
    return width, height, faces, edges


def signed_area(ring):
    x, y = ring[:, 0], ring[:, 1]
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def face_rings(edges):
    """Closed rings of every face, walked with the face on the left."""
    pieces = defaultdict(list)
    rings = defaultdict(list)
    for edge in edges:
        for face, points in ((edge["left"], edge["points"]), (edge["right"], edge["points"][::-1])):
            if face < 0:
                continue
            closed = edge["closed"] or np.array_equal(points[0], points[-1])
            (rings if closed else pieces)[face].append(points[:-1] if closed else points)
    for face, parts in pieces.items():
        starts = defaultdict(list)
        for index, part in enumerate(parts):
            starts[tuple(part[0])].append(index)
        used = [False] * len(parts)
        for first in range(len(parts)):
            if used[first]:
                continue
            used[first] = True
            chain, origin, end = [parts[first][:-1]], tuple(parts[first][0]), tuple(parts[first][-1])
            while end != origin:
                following = [i for i in starts.get(end, ()) if not used[i]]
                if not following:
                    break
                used[following[0]] = True
                chain.append(parts[following[0]][:-1])
                end = tuple(parts[following[0]][-1])
            if end == origin:
                rings[face].append(np.concatenate(chain))
    return rings


def absorb_small_faces(edges):
    """Give every face too small to matter to the neighbour it shares most boundary with.

    The same sizes as `svg_vector_graph` uses on the training graphs, in the trace's own
    pixels, so both kinds of graph are in one normal form. A trace has such faces of its own: the hairline an anti-aliased
    renderer leaves between two shapes that share an edge, and specks where three inks meet.
    """
    for _ in range(8):
        area, outline, shared = defaultdict(float), defaultdict(float), defaultdict(float)
        for edge in edges:
            points = edge["points"]
            length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            x, y = points[:, 0], points[:, 1]
            # Green's theorem, edge by edge: with the face on the left the pieces of its
            # boundary sum to its area, holes already taken out.
            swept = float(x[:-1] @ y[1:] - x[1:] @ y[:-1]) / 2
            for face, other, sign in ((edge["left"], edge["right"], 1), (edge["right"], edge["left"], -1)):
                if face >= 0:
                    area[face] += sign * swept
                    outline[face] += length
                    if other >= 0:
                        shared[face, other] += length
        small = {face for face in area
                 if abs(area[face]) < svg_vector_graph.SMALL_AREA
                 or 2 * abs(area[face]) / max(outline[face], 1e-9) < svg_vector_graph.SMALL_WIDTH}
        into = {}
        for face in sorted(small, key=lambda face: abs(area[face])):
            reach = {other: length for (this, other), length in shared.items()
                     if this == face and other not in small}
            if reach:
                into[face] = max(reach, key=reach.get)
        if not into:
            break
        kept = []
        for edge in edges:
            edge["left"] = into.get(edge["left"], edge["left"])
            edge["right"] = into.get(edge["right"], edge["right"])
            if edge["left"] != edge["right"]:
                kept.append(edge)
        edges = kept
    return edges


def face_fills(rings, raster):
    """One fill per face: the median of the raster over the face's interior pixels."""
    height, width = raster.shape[:2]
    labels = np.zeros((height, width), dtype=np.int32)
    outers = {face: max(found, key=lambda ring: abs(signed_area(ring)))
              for face, found in rings.items()}
    for face, outer in sorted(outers.items(), key=lambda item: -abs(signed_area(item[1]))):
        fill_ring(labels, outer - 0.5, face + 1)
    # A pixel is interior when its 3x3 neighbourhood lies in one face: off the anti-aliased rim.
    interior = ndimage.minimum_filter(labels, 3) == ndimage.maximum_filter(labels, 3)
    fills = {}
    for face in rings:
        inside = labels == face + 1
        chosen = inside & interior
        pixels = raster[chosen if chosen.any() else inside]
        if not len(pixels):
            fills[face] = (0, 0, 0, 0)
            continue
        colour = np.median(pixels, axis=0)
        fills[face] = (0, 0, 0, 0) if colour[3] < 128 else (*map(int, colour[:3]), 255)
    return fills


def graph_from_map(data, raster, frame=FRAME):
    """The layer graph of one Inkvec trace.

    `raster` is the traced image as RGBA uint8, [height, width, 4]. Coordinates are rescaled so
    the longer side spans `frame` pixels, the frame the training graphs and the feature windows
    use, whatever size was traced.
    """
    width, height, _, edges = read_map(data)
    page_height, page_width = raster.shape[:2]
    pad = (width - page_width) // 2
    if (width, height) == (page_width + 2 * pad, page_height + 2 * pad) and pad >= 0:
        # The border pad (crates/inkvec-cli/src/border.rs): the map is of the raster with a
        # transparent margin of `pad` pixels on every side.
        raster = np.pad(raster, ((pad, pad), (pad, pad), (0, 0)))
        scale = frame / max(page_width, page_height)
    else:
        # An oversampled input is traced as a reduced copy: the map is in that copy's pixels.
        from PIL import Image

        raster = np.asarray(Image.fromarray(raster).resize((width, height), Image.Resampling.BOX))
        pad, scale = 0, frame / max(width, height)
        page_width, page_height = width, height
    edges = absorb_small_faces(edges)
    rings = face_rings(edges)
    fills = face_fills(rings, raster)
    # From here on, coordinates are the page's own, in frame pixels; a margin lies outside.
    for edge in edges:
        edge["points"] = (edge["points"] - pad) * scale
    rings = {face: [(ring - pad) * scale for ring in found] for face, found in rings.items()}
    order = sorted(rings)
    region_of = {face: index for index, face in enumerate(order)}
    regions = []
    for face in order:
        # Walked with the face on the left, outlines turn one way and holes the other. A face
        # pinched at a point has several outlines: each is a polygon of its own.
        found = sorted(rings[face], key=lambda ring: -abs(signed_area(ring)))
        turn = signed_area(found[0]) > 0
        outers = [ring for ring in found if (signed_area(ring) > 0) == turn]
        holes = [ring for ring in found if (signed_area(ring) > 0) != turn]
        solids = [Polygon(ring) for ring in outers]
        owned = [[] for _ in outers]
        for hole in holes:
            inside = Polygon(hole).representative_point()
            holders = [index for index, solid in enumerate(solids) if solid.contains(inside)]
            owned[min(holders, key=lambda index: solids[index].area) if holders else 0].append(hole)
        shape = shapely.union_all([
            polygon if polygon.is_valid else polygon.buffer(0)
            for polygon in (Polygon(outer, inner) for outer, inner in zip(outers, owned))
        ])
        regions.append({
            "id": region_of[face],
            "rgba": fills[face],
            "bbox": shape.bounds,
            "area": shape.area,
            "centroid": (shape.centroid.x, shape.centroid.y),
            "polygons": [{"outer": [*map(tuple, outer), tuple(outer[0])],
                          "holes": [[*map(tuple, hole), tuple(hole[0])] for hole in inner]}
                         for outer, inner in zip(outers, owned)],
        })

    # Spans and junctions by the training graphs' own rule: the smaller region id on the left,
    # and a junction wherever other than two boundary pieces meet.
    segments = []
    for edge in edges:
        a, b = region_of.get(edge["left"], -1), region_of.get(edge["right"], -1)
        points = edge["points"]
        if a > b:
            a, b, points = b, a, points[::-1]
        points = [tuple(point) for point in points]
        segments.extend((start, end, (a, b)) for start, end in zip(points, points[1:])
                        if start != end)
    segments, _ = contract_short_spans(segments, svg_layer_graph.SHORT_SPAN * scale)
    spans, junctions = chain_spans(segments)
    return {"width": page_width * scale, "height": page_height * scale, "regions": regions,
            "spans": spans, "junctions": junctions, "pad": pad}


def trace_map(exe, image, mode="quality", timeout=120):
    """Run Inkvec on an image file and return its map dump."""
    image = Path(image)
    dump = image.with_suffix(".map.bin")
    dump.unlink(missing_ok=True)
    run = subprocess.run([str(exe), str(image), "--mode", mode, "-o",
                          str(image.with_suffix(".trace.svg"))],
                         env={**os.environ, "INKVEC_DUMP_MAP": str(dump)},
                         capture_output=True, timeout=timeout)
    if not dump.exists():
        raise RuntimeError(f"Inkvec wrote no map: {run.stderr[-300:].decode(errors='replace')}")
    data = dump.read_bytes()
    dump.unlink()
    return data
