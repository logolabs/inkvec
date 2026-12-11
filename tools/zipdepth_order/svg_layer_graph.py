"""Generate visible-region graphs from flat-paint SVGs."""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from lxml import etree
from scipy import ndimage

from prepare_svgs import extract_paint_operations, local_tag, parse_style_dict
from render_labels import (
    _render_svg_bytes_rgba,
    build_id_colored_svg_bytes,
    compute_letterbox_transform,
)


def normalized_silhouette(polygons, samples=1024, *, as_array=False):
    """Sample closed rings in one silhouette-local, aspect-ratio-preserving frame."""
    if samples < 1 or not polygons:
        raise ValueError("A silhouette requires at least one polygon and one sample")
    points = np.concatenate([np.asarray(polygon["outer"], dtype=np.float64)
                             for polygon in polygons])
    origin = points.min(axis=0)
    extent = float((points.max(axis=0) - origin).max())
    if extent <= 0:
        raise ValueError("A silhouette requires a nonzero extent")

    def sample_ring(ring):
        ring = np.asarray(ring, dtype=np.float64)
        ring = np.vstack([ring, ring[0]])
        distance = np.r_[0, np.linalg.norm(np.diff(ring, axis=0), axis=1).cumsum()]
        keep = np.r_[True, np.diff(distance) > 0]
        positions = np.arange(samples) * (distance[-1] / samples)
        xy = np.column_stack([np.interp(positions, distance[keep], ring[keep, axis])
                              for axis in (0, 1)])
        normalized = ((xy - origin) / extent).astype(np.float32)
        return normalized if as_array else normalized.tolist()

    return [
        {"outer": sample_ring(polygon["outer"]),
         "holes": [sample_ring(hole) for hole in polygon["holes"]]}
        for polygon in polygons
    ]


def visible_regions(rgba):
    """Label 4-connected regions of identical visible RGBA."""
    rgba = rgba.copy()
    rgba[rgba[:, :, 3] == 0] = 0
    packed = np.ascontiguousarray(rgba).view(np.uint32).reshape(rgba.shape[:2])
    colors = np.unique(packed)
    if len(colors) > 256 or np.any((rgba[:, :, 3] != 0) & (rgba[:, :, 3] != 255)):
        raise ValueError("Graph input requires crisp, opaque flat paint and transparent background")
    regions = []
    labels = np.empty(packed.shape, dtype=np.int32)
    for color in colors:
        components, count = ndimage.label(packed == color)
        offset = len(regions) - 1
        mask = components != 0
        labels[mask] = components[mask] + offset
        fill = np.asarray([color], dtype=np.uint32).view(np.uint8).tolist()
        for bounds in ndimage.find_objects(components, max_label=count):
            y, x = bounds
            regions.append({
                "id": len(regions),
                "rgba": fill,
                "bbox": [x.start, y.start, x.stop, y.stop],
            })
    return labels, regions


def shared_spans(labels):
    """Chain grid boundaries into spans, directed with the smaller region ID on the left."""
    grid = np.pad(labels, 1, constant_values=-1)
    segments = []

    def segment(start, end, left, right):
        if left > right:
            start, end, left, right = end, start, right, left
        segments.append((start, end, (int(left), int(right))))

    north, south = grid[:-1, 1:-1], grid[1:, 1:-1]
    for y, x in zip(*np.nonzero(north != south)):
        x, y = int(x), int(y)
        segment((x, y), (x + 1, y), north[y, x], south[y, x])
    west, east = grid[1:-1, :-1], grid[1:-1, 1:]
    for y, x in zip(*np.nonzero(west != east)):
        x, y = int(x), int(y)
        segment((x, y), (x, y + 1), east[y, x], west[y, x])

    return chain_spans(segments)


def chain_spans(segments):
    """Build shared spans from oriented segments with a consistent left/right pair."""
    incident = defaultdict(list)
    outgoing = {}
    for index, (start, end, pair) in enumerate(segments):
        incident[start].append(index)
        incident[end].append(index)
        outgoing[start, pair] = index

    junction_at = {p: i for i, p in enumerate(p for p in incident if len(incident[p]) != 2)}
    junctions = [{"id": i, "xy": p, "spans": []} for p, i in junction_at.items()]
    spans = []
    visited = set()
    # Walk junction-starting spans first. The remaining segments form closed loops.
    order = sorted(range(len(segments)), key=lambda i: segments[i][0] not in junction_at)
    for index in order:
        if index in visited:
            continue
        start, _, pair = segments[index]
        points = [start]
        while index not in visited:
            visited.add(index)
            _, end, _ = segments[index]
            points.append(end)
            if end in junction_at:
                break
            index = outgoing[end, pair]

        start_id, end_id = junction_at.get(start), junction_at.get(end)
        span_id = len(spans)
        for junction_id in {start_id, end_id} - {None}:
            junctions[junction_id]["spans"].append(span_id)
        spans.append({
            "id": span_id,
            "left": pair[0],
            "right": pair[1],
            "points": points,
            "start_junction": start_id,
            "end_junction": end_id,
            "closed": start == end,
        })
    return spans, junctions


SHORT_SPAN = 2.5          # pixels at the 384 px frame


def contract_short_spans(segments, shortest=None):
    """Merge the two junctions of every span shorter than `shortest` into one.

    Where four regions meet at a point, a pixel grid cannot hold the four-way corner: a tracer
    finds two three-way junctions a pixel apart with a stub of boundary between them. Paths
    have the exact corner. Both kinds of graph go through this, so both have the corner.
    Returns the new segments and, for every old (start, end), its new pair or None if gone.
    """
    shortest = SHORT_SPAN if shortest is None else shortest
    spans, _ = chain_spans(segments)
    move = {}
    for span in spans:
        points = span["points"]
        if span["closed"] or None in (span["start_junction"], span["end_junction"]):
            continue
        length = sum(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                     for (ax, ay), (bx, by) in zip(points, points[1:]))
        if length < shortest and points[0] != points[-1]:
            middle = ((points[0][0] + points[-1][0]) / 2, (points[0][1] + points[-1][1]) / 2)
            for point in points:
                move.setdefault(point, middle)
    if not move:
        return segments, {(start, end): (start, end) for start, end, _ in segments}
    kept, renamed = [], {}
    for start, end, pair in segments:
        new = move.get(start, start), move.get(end, end)
        if new[0] == new[1]:
            renamed[start, end] = None
            continue
        renamed[start, end] = new
        kept.append((*new, pair))
    return kept, renamed


def graph_from_svg(svg_bytes, size=384):
    parser = etree.XMLParser(resolve_entities=False, no_network=True)
    root = etree.fromstring(svg_bytes, parser)
    if local_tag(root.tag) != "svg":
        raise ValueError("Expected an SVG document")
    for element in root.iter():
        tag = local_tag(element.tag)
        if tag in {"style", "text", "image", "foreignObject", "filter", "mask", "pattern"}:
            raise ValueError(f"Unsupported SVG element for flat-paint graphs: {tag}")
        styles = {**element.attrib, **parse_style_dict(element.get("style"))}
        if any("url(" in styles.get(attr, "").lower() for attr in ("fill", "stroke", "filter", "mask")):
            raise ValueError("Unsupported paint server or compositing effect for flat-paint graphs")
    transform = compute_letterbox_transform(root, target_size=size)
    viewbox = (transform.vb_x, transform.vb_y, transform.vb_w, transform.vb_h)
    width, height = transform.content_w, transform.content_h
    clean = copy.deepcopy(root)
    clean.set("viewBox", " ".join(map(str, viewbox)))
    clean.set("shape-rendering", "crispEdges")
    rgba = _render_svg_bytes_rgba(etree.tostring(clean), width, height, crisp=True)
    labels, regions = visible_regions(rgba)
    spans, junctions = shared_spans(labels)

    # Source ownership is supervision only. It never creates a region or a span.
    ops = extract_paint_operations(root)
    if not 1 <= len(ops) < 65535:
        raise ValueError("Expected between 1 and 65,534 source paint operations")
    id_svg = build_id_colored_svg_bytes(root, ops, viewbox)
    id_rgba = _render_svg_bytes_rgba(id_svg, width, height, crisp=True)
    owner = id_rgba[:, :, 0].astype(np.int32) * 256 + id_rgba[:, :, 1]
    valid = (rgba[:, :, 3] == 255) & (id_rgba[:, :, 3] == 255) & (owner < len(ops))
    keys = labels[valid].astype(np.int64) * len(ops) + owner[valid]
    pairs, counts = np.unique(keys, return_counts=True)
    source_counts = [{} for _ in regions]
    for key, count in zip(pairs.tolist(), counts.tolist()):
        region_id, source_id = divmod(key, len(ops))
        source_counts[region_id][source_id] = count

    return {
        "width": width,
        "height": height,
        "regions": regions,
        "spans": spans,
        "junctions": junctions,
        "supervision": {"source_pixel_counts_by_region": source_counts},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("svg", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=384, help="Long-side resolution")
    parser.add_argument("--backend", choices=("vector", "raster"), default="vector")
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="Vector curve flattening tolerance in output coordinate units")
    parser.add_argument("--merge-rgb-distance", type=float, default=0,
                        help="Experimental maximum RGB distance for merging adjacent vector faces")
    parser.add_argument("--silhouette-samples", type=int, nargs="?", const=1024,
                        help="Include normalized (x, y) samples per ring (default 1024 if supplied)")
    args = parser.parse_args()
    if args.size <= 0 or not 0 < args.tolerance <= 1:
        parser.error("--size must be positive and --tolerance must be in (0, 1]")
    if not 0 <= args.merge_rgb_distance <= 442:
        parser.error("--merge-rgb-distance must be in [0, 442]")
    if args.silhouette_samples is not None:
        if args.backend != "vector" or args.silhouette_samples < 1:
            parser.error("--silhouette-samples requires the vector backend and a positive count")
    if args.backend == "vector":
        from svg_vector_graph import vector_graph_from_svg

        graph = vector_graph_from_svg(
            args.svg.read_bytes(), args.size, args.tolerance, args.merge_rgb_distance
        )
    else:
        if args.merge_rgb_distance:
            parser.error("--merge-rgb-distance requires the vector backend")
        graph = graph_from_svg(args.svg.read_bytes(), args.size)
    if args.silhouette_samples:
        for region in graph["regions"]:
            region["silhouette_xy"] = normalized_silhouette(
                region["polygons"], args.silhouette_samples
            )
    args.output.write_text(json.dumps(graph, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
