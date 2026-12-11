"""Layer order and amodal completion on Inkvec's own regions: a trial, as a sidecar.

    python amodal_inkvec.py <export.npz> <inkvec.exe> <out_dir> [--gates 0.2 0.4 0.8] [--gate 0.4]

Nothing in Inkvec changes: the existing executable traces each picture and dumps its planar
map (`INKVEC_DUMP_MAP`); the pixel model's raw map for the same picture comes from
`amodal_export.py`. For each drawing:

  1. regions    Inkvec's traced regions (`inkvec_graph.graph_from_map`), as polygons and as a
                label raster. The region that holds most of the picture's border is the ground.
  2. heights    the model's map, normalised over the foreground, averaged over each region's
                interior: larger = above.
  3. gate       region B is taken to lie over region A only when height(B) - height(A) >= gate.
                Everything else stays side by side, so an unsure pair costs nothing.
  4. complete   A is extended under the regions that lie over it: the part of A's convex hull
                they cover, where it touches A. A baseline completer, not a learned one.
  5. join       regions of one colour whose completed shapes overlap become one layer, unless
                that would put an extension over a visible pixel.
  6. write      one SVG path per layer, bottom to top; a local viewer to peel them.

Checked on every drawing: the layers painted in order give back the traced regions pixel for
pixel (completion may only add hidden parts). Scored against the artist's file, which the
export carries: the top pick on Inkvec regions beside the top pick on the true regions, and the
completed silhouette against the artist's full silhouette beside the visible part alone.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from inkvec_graph import graph_from_map, trace_map
from prepare_layer_graphs import fill_ring

SAME_COLOUR = 8            # largest channel difference of two regions that count as one colour
TOUCH = 0.75               # px: a hidden part belongs to a region when it comes this close
BETWEEN = 0.9              # share of the space between two pieces that must be covered to join them


def solid(geometry):
    geometry = geometry if geometry.is_valid else geometry.buffer(0)
    parts = [g for g in getattr(geometry, "geoms", [geometry]) if isinstance(g, Polygon) and g.area > 0]
    return MultiPolygon(parts) if len(parts) != 1 else parts[0]


def region_polygons(graph):
    return [solid(unary_union([Polygon(p["outer"], p["holes"]).buffer(0) for p in region["polygons"]]))
            for region in graph["regions"]]


def label_raster(graph, height, width):
    """Region id per pixel (-1 where no region), filled as Inkvec's faces are: larger first."""
    labels = np.zeros((height, width), dtype=np.int32)
    outers = [(abs(Polygon(p["outer"]).area), region["id"], np.asarray(p["outer"][:-1], dtype=np.float64))
              for region in graph["regions"] for p in region["polygons"]]
    for _, region_id, ring in sorted(outers, key=lambda item: -item[0]):
        fill_ring(labels, ring - 0.5, region_id + 1)
    return labels - 1


def ground_region(labels):
    border = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    border = border[border >= 0]
    if not len(border):
        return -1
    counts = np.bincount(border)
    return int(counts.argmax()) if counts.max() >= 0.5 * len(border) else -1


def heights_of(pred, labels, ground, usable=None):
    """Mean normalised value per region, as the trainer pools it: over pixels away from any
    region boundary where a region has at least 4 of them, else over all its usable pixels."""
    count = int(labels.max()) + 1
    foreground = (labels >= 0) & (labels != ground)
    if usable is None:
        usable = ndimage.minimum_filter(labels, 3) == ndimage.maximum_filter(labels, 3)
    usable = usable & foreground
    if usable.sum() < 2:
        return np.full(count, np.nan), np.zeros_like(pred, dtype=np.float32)
    values = pred.astype(np.float32)
    norm = (values - values[usable].mean()) / max(float(values[usable].std()), 1e-4)
    core = usable & (ndimage.minimum_filter(labels, 5) == ndimage.maximum_filter(labels, 5))
    heights = np.full(count, np.nan)
    for region in range(count):
        if region == ground:
            continue
        inside = labels == region
        for mask in (inside & core, inside & usable, inside):
            if mask.sum() >= (4 if mask is not inside else 1):
                heights[region] = float(norm[mask].mean())
                break
    return heights, norm


def fitted_ellipse(shape, cover):
    """An ellipse through the shape's own outline, or None when the outline is not one.

    Own outline = boundary points farther than 1.5 px from the cover (where the shape ends by
    itself, not where something hides it). Direct least-squares conic fit (Fitzgibbon, Pilu and
    Fisher 1999, "Direct least square fitting of ellipses", IEEE TPAMI 21(5)); accepted when the
    own outline lies within 1.5 px of it on average (and 4 px at worst), spans more than 150
    degrees around its centre, and the ellipse is not much larger than the shape's own box.
    """
    points = []
    for polygon in getattr(shape, "geoms", [shape]):
        ring = polygon.exterior
        for distance in np.arange(0, ring.length, 2.0):
            point = ring.interpolate(distance)
            if cover.distance(point) > 1.5:
                points.append((point.x, point.y))
    if len(points) < 12:
        return None
    points = np.asarray(points)
    centre, scale = points.mean(0), max(float(points.std()), 1e-6)
    x, y = ((points - centre) / scale).T
    design = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=1)
    scatter = design.T @ design
    constraint = np.zeros((6, 6))
    constraint[0, 2] = constraint[2, 0] = 2
    constraint[1, 1] = -1
    try:
        values, vectors = np.linalg.eig(np.linalg.solve(scatter, constraint))
    except np.linalg.LinAlgError:
        return None
    best = int(np.argmax(values.real))
    a, b, c, d, e, f = vectors[:, best].real
    if not np.isfinite([a, b, c, d, e, f]).all() or b * b - 4 * a * c >= 0:
        return None
    matrix = np.array([[a, b / 2], [b / 2, c]])
    middle = -np.linalg.solve(2 * matrix, np.array([d, e]))
    level = f + 0.5 * np.array([d, e]) @ middle
    lengths, axes = np.linalg.eigh(matrix)
    if (-level / lengths <= 0).any():
        return None
    radii = np.sqrt(-level / lengths)
    angle = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    outline = (np.stack([radii[0] * np.cos(angle), radii[1] * np.sin(angle)], axis=1) @ axes.T + middle) * scale + centre
    ellipse = Polygon(outline)
    if not ellipse.is_valid or ellipse.area <= 0:
        return None
    box = shape.bounds
    if ellipse.area > 4 * max((box[2] - box[0]) * (box[3] - box[1]), 1):
        return None
    away = np.array([ellipse.exterior.distance(shapely.Point(q)) for q in points])
    if away.mean() > 1.5 or away.max() > 4:
        return None
    turn = np.sort(np.arctan2(points[:, 1] - ellipse.centroid.y, points[:, 0] - ellipse.centroid.x))
    largest_gap = np.max(np.diff(np.concatenate([turn, turn[:1] + 2 * np.pi])))
    if 2 * np.pi - largest_gap < np.deg2rad(150):
        return None
    return ellipse


def extend_under(shape, over, mode="hull"):
    """`shape` extended under the shapes in `over`; returns (completed shape, hidden area).

    Each connected part of the cover that touches the shape is handled on its own:
      hull  the part of the shape's convex hull the cover hides, where it touches the shape;
      all   everything the cover part hides;
      bay   `all` when the shape borders at least half of the cover part's outline (the cover
            sits in or on the shape), else `hull`;
      fit   `hull`, and where the shape's own outline is an ellipse, also what the cover hides
            of that ellipse (a round shape whose top or side is hidden beyond its hull).
    An extension never leaves the cover, so it can only add hidden pixels.
    """
    cover = solid(unary_union(over))
    hull = shape.convex_hull
    if mode == "fit":
        ellipse = fitted_ellipse(shape, cover)
        if ellipse is not None:
            hull = unary_union([hull, ellipse])
    parts = []
    for piece in getattr(cover, "geoms", [cover]):
        if piece.is_empty or piece.distance(shape) >= TOUCH:
            continue
        whole = mode == "all"
        if mode == "bay":
            shared = shape.boundary.intersection(piece.buffer(TOUCH)).length
            whole = shared >= 0.5 * piece.exterior.length
        if whole:
            parts.append(piece)
            continue
        hidden = solid(hull.difference(shape).intersection(piece))
        parts.extend(part for part in getattr(hidden, "geoms", [hidden])
                     if not part.is_empty and part.area >= 1 and part.distance(shape) < TOUCH)
    if not parts:
        return shape, 0.0
    return solid(unary_union([shape, *parts]).buffer(0)), float(sum(part.area for part in parts))


def complete(polygons, heights, ground, gate, mode="hull", fills=None, over_sets=None):
    """Each region extended under the regions that lie over it by at least `gate`.

    With mode "group" the visible pieces of one hidden shape are found first: two regions of one
    colour belong together when the space between them (their joint convex hull minus the two)
    is covered, to at least `BETWEEN`, by regions that lie over both. A group is then completed
    as one shape (hull rule), under the regions that lie over all its members. `over_sets` gives
    the regions over each region directly (for scoring with the true order).
    """
    count = len(polygons)
    usable = [a for a in range(count) if a != ground and np.isfinite(heights[a]) and not polygons[a].is_empty]
    if over_sets is None:
        over_sets = {a: {b for b in usable if b != a and heights[b] - heights[a] >= gate} for a in usable}
    done, hidden_area = list(polygons), [0.0] * count
    complete.groups = []
    if mode not in ("group", "groupfit"):
        for a in usable:
            if over_sets.get(a):
                done[a], hidden_area[a] = extend_under(polygons[a], [polygons[b] for b in over_sets[a]], mode)
        return done, hidden_area
    parent = {a: a for a in usable}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    colour = np.array([fills[a][:3] for a in range(count)], dtype=np.int64)
    for i, a in enumerate(usable):
        for c in usable[i + 1:]:
            if find(a) == find(c) or np.abs(colour[a] - colour[c]).max() > SAME_COLOUR:
                continue
            common = (over_sets.get(a) or set()) & (over_sets.get(c) or set())
            if not common:
                continue
            both = unary_union([polygons[a], polygons[c]])
            between = both.convex_hull.difference(both)
            if between.area >= 1:
                covered = between.intersection(unary_union([polygons[b] for b in common])).area
                if covered < BETWEEN * between.area:
                    continue
            parent[find(c)] = find(a)
    members = {}
    for a in usable:
        members.setdefault(find(a), []).append(a)
    for found in members.values():
        common = set.intersection(*[(over_sets.get(a) or set()) for a in found]) - set(found)
        if not common:
            continue
        shape = solid(unary_union([polygons[a] for a in found])) if len(found) > 1 else polygons[found[0]]
        whole, hidden = extend_under(shape, [polygons[b] for b in common], "fit" if mode == "groupfit" else "hull")
        for a in found:
            done[a], hidden_area[a] = whole, hidden / len(found)
        if len(found) > 1:
            complete.groups.append(list(found))
    return done, hidden_area


def mask_polygon(mask):
    """A raster mask as a polygon: its pixel runs as boxes (pixel corners at integers)."""
    from shapely.geometry import box

    boxes = []
    for y in np.flatnonzero(mask.any(axis=1)):
        edges = np.flatnonzero(np.diff(np.r_[0, mask[y].astype(np.int8), 0]))
        boxes.extend(box(x0, y, x1, y + 1) for x0, x1 in zip(edges[::2], edges[1::2]))
    return unary_union(boxes) if boxes else Polygon()


def chosen_proposals(polygons, heights, ground, gate, fills, labels, bank, chooser, learned=None):
    """Completions picked per hidden shape by the chooser (`amodal_candidates`): for every
    group of pieces (or single region) that something lies over, the candidate completions are
    built as rasters, the chooser names one, and its hidden part, cut to the cover, is joined
    to the visible polygons. Returns [(member regions, completed shape, hidden area, name), ...]."""
    import amodal_candidates as C

    size = labels.shape[0]
    usable = [a for a in range(len(polygons)) if a != ground and np.isfinite(heights[a]) and not polygons[a].is_empty]
    over_sets = {a: {b for b in usable if b != a and heights[b] - heights[a] >= gate} for a in usable}
    complete(polygons, heights, ground, gate, "group", fills=fills, over_sets=over_sets)
    units = [list(found) for found in complete.groups]
    grouped = {a for found in units for a in found}
    units += [[a] for a in usable if a not in grouped]
    work = []
    for found in units:
        common = set.intersection(*[over_sets[a] for a in found]) - set(found)
        if not common:
            continue
        visible, cover = np.isin(labels, found), np.isin(labels, sorted(common))
        if not visible.any() or not cover.any():
            continue
        cands, touching = C.candidates(visible, cover, [polygons[a] for a in found], [polygons[b] for b in common], size)
        gap = float(np.mean([heights[b] for b in common]) - max(heights[a] for a in found))
        if learned is not None:
            learned(found, visible, touching, cands)
        work.append((found, common, visible, touching, cands, gap))
    C.bank_candidates(bank, [(w[2], w[3], w[4]) for w in work])
    proposals = []
    for found, common, visible, touching, cands, gap in work:
        # Without a chooser the learned completer's answer is taken as it is.
        name = C.choose(chooser, C.features(visible, touching, cands, gap, size)) if chooser else "learned"
        hidden = cands[name] & ~visible & (np.isin(labels, sorted(common)) if name == "learned" else touching)
        if hidden.sum() < 2:
            continue
        cover_shape = unary_union([polygons[b] for b in common])
        extra = solid(mask_polygon(hidden).buffer(0.6).intersection(cover_shape))
        if extra.is_empty:
            continue
        shape = unary_union([polygons[a] for a in found])
        proposals.append((found, solid(unary_union([shape, extra]).buffer(0)), float(extra.area), name))
    return proposals


def paint(shapes, order, height, width):
    """Layer index per pixel after painting `shapes` in `order`, with the scanline fill the
    region raster itself is made with (even-odd over outlines and holes), so that a region
    repaints to exactly its own pixels."""
    canvas = np.full((height, width), -1, dtype=np.int32)
    for layer in order:
        mask = np.zeros((height, width), dtype=np.int32)
        for polygon in getattr(shapes[layer], "geoms", [shapes[layer]]):
            if polygon.is_empty:
                continue
            for ring in (polygon.exterior, *polygon.interiors):
                one = np.zeros((height, width), dtype=np.int32)
                fill_ring(one, np.asarray(ring.coords, dtype=np.float64)[:-1] - 0.5, 1)
                mask ^= one
        canvas[mask > 0] = layer
    return canvas


def build_layers(graph, polygons, heights, ground, gate, labels, mode="hull", bank=None, chooser=None,
                 learned=None):
    """Layers bottom to top: completed regions, joined where one colour overlaps under a cover."""
    height, width = labels.shape
    fills_all = [region["rgba"] for region in graph["regions"]]
    single = {"group": "hull", "groupfit": "fit", "choose": "hull", "learned": "hull"}.get(mode, mode)
    completed, hidden = complete(polygons, heights, ground, gate, single, fills=fills_all)
    proposals = []
    if mode in ("group", "groupfit"):
        as_group, hidden_group = complete(polygons, heights, ground, gate, mode, fills=fills_all)
        proposals = [(found, as_group[found[0]], hidden_group[found[0]]) for found in complete.groups]
    picked = {}
    if mode in ("choose", "learned"):
        chosen = chosen_proposals(polygons, heights, ground, gate, fills_all, labels, bank,
                                  chooser if mode == "choose" else None, learned)
        proposals = [(item[0], item[1], item[2] / len(item[0])) for item in chosen]
        for item in chosen:
            picked[item[3]] = picked.get(item[3], 0) + 1
    regions = [r for r in range(len(polygons)) if r != ground and np.isfinite(heights[r]) and not polygons[r].is_empty]
    group = {r: r for r in regions}

    def layers_now():
        members = {}
        for region in regions:
            members.setdefault(group[region], []).append(region)
        layers = [{"regions": found, "height": min(heights[r] for r in found),
                   "shape": solid(unary_union([completed[r] for r in found])) if len(found) > 1 else completed[found[0]],
                   "visible": solid(unary_union([polygons[r] for r in found])) if len(found) > 1 else polygons[found[0]],
                   "fill": graph["regions"][found[0]]["rgba"][:3],
                   "hidden_area": float(sum(hidden[r] for r in found))}
                  for found in members.values()]
        layers.sort(key=lambda layer: (layer["height"], layer["regions"][0]))
        return layers

    def mismatch(layers):
        painted = paint([layer["shape"] for layer in layers], range(len(layers)), height, width)
        owner = np.full(len(polygons) + 1, -1)
        for index, layer in enumerate(layers):
            owner[layer["regions"]] = index
        wanted = np.where(labels >= 0, owner[np.clip(labels, 0, None)], -1)
        return int(((painted != wanted) & (wanted >= 0)).sum())

    layers = layers_now()
    base = mismatch(layers)
    grouped = group_refused = 0
    for found, whole, share in proposals:
        # One hidden shape seen as several pieces: one layer, at the height of its lowest piece.
        # Kept only if painting still gives back the trace (a layer between the pieces' heights
        # may reach over a piece once they share one height).
        before = (dict(group), {a: completed[a] for a in found}, {a: hidden[a] for a in found})
        for a in found:
            group[a], completed[a], hidden[a] = found[0], whole, share
        if mismatch(layers_now()) > base:
            group.update(before[0])
            completed_back, hidden_back = before[1], before[2]
            for a in found:
                completed[a], hidden[a] = completed_back[a], hidden_back[a]
            group_refused += 1
        else:
            grouped += 1
    fills = np.array([graph["regions"][r]["rgba"][:3] for r in range(len(polygons))], dtype=np.int64)
    joined = refused = 0
    for i, a in enumerate(regions):
        for b in regions[i + 1:]:
            if group[a] == group[b] or np.abs(fills[a] - fills[b]).max() > SAME_COLOUR:
                continue
            if abs(heights[a] - heights[b]) >= gate or completed[a].intersection(completed[b]).area < 4:
                continue
            before = dict(group)
            old, new = group[b], group[a]
            for region in regions:
                if group[region] == old:
                    group[region] = new
            if mismatch(layers_now()) > base:
                group.update(before)
                refused += 1
            else:
                joined += 1
    layers = layers_now()
    return layers, {"mismatch_px": mismatch(layers), "mismatch_px_before_join": base, "joined": joined,
                    "join_refused": refused, "grouped": grouped, "group_refused": group_refused, "picked": picked}


def path_data(shape):
    parts = []
    for polygon in getattr(shape, "geoms", [shape]):
        for ring in (polygon.exterior, *polygon.interiors):
            points = list(ring.coords)[:-1]
            parts.append("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in points) + "Z")
    return " ".join(parts)


def layered_svg(layers, ground_fill, width, height):
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
             f'<rect id="ground" width="{width}" height="{height}" fill="rgb({ground_fill[0]},{ground_fill[1]},{ground_fill[2]})"/>']
    for index, layer in enumerate(layers):
        r, g, b = layer["fill"]
        lines.append(f'<path id="layer-{index}" data-height="{layer["height"]:.3f}" '
                     f'data-hidden-area="{layer["hidden_area"]:.0f}" fill="rgb({r},{g},{b})" fill-rule="evenodd" '
                     f'd="{path_data(layer["shape"])}"/>')
    lines.append("</svg>")
    return "\n".join(lines)


def render_difference(svg_text, rgb):
    """Mean absolute difference (0-255) between an SVG rendered by resvg and the input picture:
    an independent check of the file that was written, not of the masks it was built from."""
    try:
        import resvg_py

        png = resvg_py.svg_to_bytes(svg_string=svg_text, width=rgb.shape[1], height=rgb.shape[0])
        shown = np.asarray(Image.open(io.BytesIO(bytes(png))).convert("RGB"), dtype=np.float32)
        return float(np.abs(shown - rgb.astype(np.float32)).mean())
    except Exception:
        return None


def unpack(table, key, index, shape):
    return np.unpackbits(table[f"{key}_{index}"])[: int(np.prod(shape))].reshape(shape).astype(bool)


def iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 1.0


def one_drawing(table, index, info, exe, work, gates, gate, size, mode="hull", bank=None, chooser=None,
                learned=None):
    rgb = table[f"rgb_{index}"]
    pred = table[f"pred_{index}"].astype(np.float32)
    owner = table[f"owner_{index}"].astype(np.int32)
    valid = unpack(table, "valid", index, (size, size))
    full = unpack(table, "full", index, (info["shapes"], size, size))
    top_valid = set(table[f"top_{index}"].tolist())
    name = f"d{index:02d}"
    picture = work / f"{name}.png"
    Image.fromarray(rgb).save(picture)
    graph = graph_from_map(trace_map(exe, picture), np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]), frame=size)
    polygons = region_polygons(graph)
    labels = label_raster(graph, size, size)
    ground = ground_region(labels)
    heights, norm = heights_of(pred, labels, ground)
    ground_fill = graph["regions"][ground]["rgba"][:3] if ground >= 0 else tuple(int(v) for v in rgb[0, 0])

    # The same pick on the true regions, pooled the same way: what tracing costs.
    true_heights, _ = heights_of(pred, owner, -2, usable=valid)
    footprint = full.reshape(len(full), -1).sum(1).astype(np.float64)
    shown = np.bincount(owner[owner >= 0], minlength=len(full)).astype(np.float64)
    covered = 1 - shown / np.maximum(footprint, 1)
    seen = [t for t in range(len(full)) if shown[t] >= 8 and np.isfinite(true_heights[t])]
    record = {"name": name, "source": info["source_id"], "domain": info["domain"], "true_shapes": len(seen),
              "inkvec_regions": int(sum(1 for r in range(len(polygons)) if r != ground and np.isfinite(heights[r])))}
    if len(seen) >= 2:
        pick = max(seen, key=lambda t: true_heights[t])
        record["top_true_regions"] = {"covered": float(covered[pick]), "stored_right": bool(pick in top_valid)}
    twin = {}
    for region in range(len(polygons)):
        inside = (labels == region) & (owner >= 0)
        if region == ground or inside.sum() < 4:
            continue
        counts = np.bincount(owner[inside], minlength=len(full))
        if counts.max() >= 0.5 * (labels == region).sum():
            twin[region] = int(counts.argmax())
    candidates = [r for r in range(len(polygons)) if r != ground and np.isfinite(heights[r])]
    if len(candidates) >= 2:
        pick = max(candidates, key=lambda r: heights[r])
        record["top_inkvec_regions"] = {"covered": float(covered[twin[pick]]) if pick in twin else None,
                                        "has_twin": pick in twin}
    record["regions_with_twin"] = len(twin)

    record["gates"] = {}
    chosen = None
    for value in gates:
        answers = None
        if learned is not None:
            answers = lambda found, visible, touching, cands: learned.fill(
                f"{index}|{'.'.join(str(m) for m in sorted(found))}", visible, touching, cands)
        layers, checks = build_layers(graph, polygons, heights, ground, value, labels, mode, bank, chooser, answers)
        painted = paint([layer["shape"] for layer in layers], range(len(layers)), size, size)
        base_scores, done_scores = [], []
        for shape in seen:
            if covered[shape] < 0.02:
                continue
            mine = [k for k, layer in enumerate(layers) if any(twin.get(r) == shape for r in layer["regions"])]
            if not mine:
                continue
            visible = np.isin(labels, [r for r, t in twin.items() if t == shape])
            whole = np.zeros((size, size), dtype=bool)
            for k in mine:
                whole |= paint([layers[k]["shape"]], [0], size, size) == 0
            base_scores.append(iou(visible, full[shape]))
            done_scores.append(iou(whole, full[shape]))
        record["gates"][f"{value:g}"] = {
            **checks, "layers": len(layers),
            "layers_extended": int(sum(layer["hidden_area"] > 0 for layer in layers)),
            "covered_shapes_scored": len(base_scores),
            "iou_visible_only": float(np.mean(base_scores)) if base_scores else None,
            "iou_completed": float(np.mean(done_scores)) if done_scores else None,
            "shapes_better": int(sum(d > b + 0.01 for b, d in zip(base_scores, done_scores))),
            "shapes_worse": int(sum(d < b - 0.01 for b, d in zip(base_scores, done_scores))),
        }
        if abs(value - gate) < 1e-9:
            chosen = (layers, painted)
    layers, painted = chosen
    svg = layered_svg(layers, ground_fill, size, size)
    (work / f"{name}.layers.svg").write_text(svg, encoding="utf-8")
    trace = picture.with_suffix(".trace.svg")
    record["render_difference"] = {
        "layered_svg": render_difference(svg, rgb),
        "inkvec_trace_svg": render_difference(trace.read_text(encoding="utf-8"), rgb) if trace.exists() else None}
    record["layers"] = [{"height": round(layer["height"], 3), "regions": layer["regions"],
                         "hidden_area": round(layer["hidden_area"])} for layer in layers]
    return record, svg, rgb


VIEWER = """<!doctype html><meta charset="utf-8"><title>Inkvec layer trial</title>
<style>
body{font:14px system-ui,sans-serif;margin:16px;background:#f3f3f1;color:#222}
.card{background:#fff;border:1px solid #ddd;border-radius:6px;padding:12px;margin:0 0 16px;display:grid;
grid-template-columns:260px 260px 1fr;gap:16px;align-items:start}
.card img,.card svg{width:256px;height:256px;border:1px solid #ccc;background:#fff}
.note{color:#555;font-size:13px;line-height:1.5} input[type=range]{width:256px}
h1{font-size:18px} h2{font-size:14px;margin:0 0 6px}
</style>
<h1>Inkvec regions, model order, completed layers (gate __GATE__)</h1>
<p class="note">Left: the input picture. Middle: the layered result. Drag "layers shown" down to remove layers from the
top; a layer that was completed shows its hidden part once the layers over it are gone. "Spread" slides the layers
apart. Built __DATE__ from __EXE__. Private file: not for publishing.</p>
__CARDS__
<script>
document.querySelectorAll('.card').forEach(card=>{
  const paths=[...card.querySelectorAll('svg path')], shown=card.querySelector('.shown'), spread=card.querySelector('.spread'),
        label=card.querySelector('.count');
  const draw=()=>{paths.forEach((p,i)=>{p.style.display=i<shown.value?'':'none';
    p.setAttribute('transform','translate('+(i*spread.value)+','+(-i*spread.value)+')');});
    label.textContent=shown.value+' of '+paths.length;};
  shown.max=paths.length; shown.value=paths.length; shown.oninput=draw; spread.oninput=draw; draw();});
</script>"""


def card(record, svg, rgb, gate):
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=True)
    picture = base64.b64encode(buffer.getvalue()).decode()
    numbers = record["gates"][f"{gate:g}"]
    top = record.get("top_inkvec_regions", {})
    note = (f'<h2>{record["name"]} ({record["domain"]})</h2>'
            f'{record["inkvec_regions"]} traced regions, {record["true_shapes"]} visible shapes in the file<br>'
            f'{numbers["layers"]} layers, {numbers["layers_extended"]} extended under others, {numbers["joined"]} joins<br>'
            f'repaint differs from the trace in {numbers["mismatch_px"]} px<br>'
            f'top pick covered by: {"no twin" if top.get("covered") is None else format(top["covered"], ".0%")}<br>'
            f'covered shapes, overlap with the artist\'s full shape: visible only '
            f'{"n/a" if numbers["iou_visible_only"] is None else format(numbers["iou_visible_only"], ".2f")}, completed '
            f'{"n/a" if numbers["iou_completed"] is None else format(numbers["iou_completed"], ".2f")}')
    return (f'<div class="card"><div><img src="data:image/png;base64,{picture}"></div><div>{svg}<br>'
            f'layers shown <span class="count"></span><br><input class="shown" type="range" min="0" step="1"><br>'
            f'spread<br><input class="spread" type="range" min="0" max="12" step="1" value="0"></div>'
            f'<div class="note">{note}</div></div>')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gates", type=float, nargs="+", default=[0.2, 0.4, 0.8])
    parser.add_argument("--gate", type=float, default=0.4, help="the gate whose layers are written and shown")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--completer", choices=("hull", "bay", "all", "fit", "group", "groupfit", "choose", "learned"), default="group")
    parser.add_argument("--learned", type=Path, default=None,
                        help="answers of the learned completer for this export's query file")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--outline", nargs=2, default=None, metavar=("ANSWERS", "QUERIES"),
                        help="answers of the outline model and the queries they are for, as further candidates")
    parser.add_argument("--bank", type=Path, default=None, help="shape bank, for --completer choose")
    parser.add_argument("--chooser", type=Path, default=None, help="chooser saved by amodal_candidates.py")
    args = parser.parse_args()
    if args.gate not in args.gates:
        args.gates.append(args.gate)
    args.out.mkdir(parents=True, exist_ok=True)
    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    built = datetime.datetime.fromtimestamp(args.exe.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    bank = chooser = learned = None
    if args.completer in ("choose", "learned"):
        import amodal_candidates

        if args.completer == "choose":
            chooser = json.loads(args.chooser.read_text(encoding="utf-8"))
            bank = amodal_candidates.Bank(args.bank, size) if args.bank else None
        learned = amodal_candidates.Learned(args.learned, args.threshold) if args.learned else None
        if args.outline:
            # The outline model's answers join the learned completer's as further candidates.
            raster, lines = learned, amodal_candidates.Outline1D(*args.outline)

            class Both:
                row = lines.row

                @staticmethod
                def fill(key, visible, touching, cands):
                    if raster is not None:
                        raster.fill(key, visible, touching, cands)
                    lines.fill(key, visible, touching, cands, size)

            learned = Both
    records, cards = [], []
    for index, info in enumerate(infos[: args.limit or None]):
        try:
            record, svg, rgb = one_drawing(table, index, info, args.exe, args.out, args.gates, args.gate, size,
                                           args.completer, bank, chooser, learned)
        except Exception as error:                              # one bad trace must not end the trial
            records.append({"name": f"d{index:02d}", "source": info["source_id"], "failed": repr(error)[:300]})
            print(f"[{index:02d}] failed: {error!r}"[:200], flush=True)
            continue
        records.append(record)
        cards.append(card(record, svg, rgb, args.gate))
        numbers = record["gates"][f"{args.gate:g}"]
        print(f"[{index:02d}] {record['domain']:12s} regions {record['inkvec_regions']:3d} layers {numbers['layers']:3d} "
              f"extended {numbers['layers_extended']:2d} mismatch {numbers['mismatch_px']:4d} px "
              f"iou {numbers['iou_visible_only']} -> {numbers['iou_completed']}", flush=True)
    good = [r for r in records if "failed" not in r]
    summary = {"exe": str(args.exe), "exe_built": built, "drawings": len(records), "failed": len(records) - len(good)}
    for kind in ("top_true_regions", "top_inkvec_regions"):
        costs = [r[kind]["covered"] for r in good if kind in r and r[kind]["covered"] is not None]
        summary[kind] = {"drawings": len(costs), "at_most_5pct_covered": float(np.mean([c <= 0.05 for c in costs])) if costs else None,
                         "no_twin": int(sum(1 for r in good if kind in r and r[kind]["covered"] is None))}
    summary["gates"] = {}
    for value in args.gates:
        rows = [r["gates"][f"{value:g}"] for r in good]
        scored = [row for row in rows if row["covered_shapes_scored"]]
        weight = np.array([row["covered_shapes_scored"] for row in scored], dtype=np.float64)
        summary["gates"][f"{value:g}"] = {
            "covered_shapes": int(weight.sum()),
            "iou_visible_only": float(np.average([row["iou_visible_only"] for row in scored], weights=weight)) if len(scored) else None,
            "iou_completed": float(np.average([row["iou_completed"] for row in scored], weights=weight)) if len(scored) else None,
            "shapes_better": int(sum(row["shapes_better"] for row in rows)),
            "shapes_worse": int(sum(row["shapes_worse"] for row in rows)),
            "layers_extended": int(sum(row["layers_extended"] for row in rows)),
            "joins": int(sum(row["joined"] for row in rows)),
            "drawings_repaint_exact": int(sum(row["mismatch_px"] == 0 for row in rows)),
            "worst_mismatch_px": int(max((row["mismatch_px"] for row in rows), default=0)),
        }
    for key in ("layered_svg", "inkvec_trace_svg"):
        values = [r["render_difference"][key] for r in good if r["render_difference"][key] is not None]
        summary[f"render_difference_{key}"] = float(np.mean(values)) if values else None
    (args.out / "report.json").write_text(json.dumps({"summary": summary, "drawings": records}, indent=1), encoding="utf-8")
    page = (VIEWER.replace("__GATE__", f"{args.gate:g}").replace("__DATE__", datetime.date.today().isoformat())
            .replace("__EXE__", f"{args.exe.name} built {built}").replace("__CARDS__", "\n".join(cards)))
    (args.out / "viewer.html").write_text(page, encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
