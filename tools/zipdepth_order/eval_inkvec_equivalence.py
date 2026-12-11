"""Does the training graph of a drawing equal the graph Inkvec gives for the same drawing?

For each SVG: build the graph from its paths (`svg_vector_graph`, what the model trains on),
render it, trace the render with Inkvec, build the graph from the trace (`inkvec_graph`, what
the model will be given), and compare the two at every level the model reads: regions,
adjacency, spans and junctions, the feature vectors, the outline samples and the page map.

    python eval_inkvec_equivalence.py <inkvec.exe> <svg dir> <report.json> [--limit N] [--mode quality]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image

from inkvec_graph import graph_from_map, trace_map
from layer_graph_model import SPAN_END_FEATURES, SPAN_POINTS, SPAN_SCALARS, span_reversal
from prepare_layer_graphs import fill_ring, graph_inputs
from render_labels import _render_svg_bytes_rgba, compute_letterbox_transform
from svg_vector_graph import vector_graph_from_svg

FRAME = 384
MATCH_IOU = 0.5


def region_labels(graph, size=FRAME):
    """Region id plus one for every page pixel (zero: none)."""
    scale = size / max(graph["width"], graph["height"])
    parts = []
    for region in graph["regions"]:
        for polygon in region["polygons"]:
            outer = np.asarray(polygon["outer"], dtype=np.float64) * scale
            x, y = outer[:, 0], outer[:, 1]
            parts.append((abs(float(x @ np.roll(y, 1) - y @ np.roll(x, 1))), region["id"], outer - 0.5))
    image = np.zeros((size, size), dtype=np.int64)
    for _, region_id, outer in sorted(parts, key=lambda part: -part[0]):
        fill_ring(image, outer, region_id + 1)
    return image


def match_regions(a, b):
    """Mutual best matches by overlap: {a id: (b id, IoU)}."""
    la, lb = region_labels(a), region_labels(b)
    na, nb = len(a["regions"]) + 1, len(b["regions"]) + 1
    joint = np.bincount((la * nb + lb).ravel(), minlength=na * nb).reshape(na, nb)[1:, 1:]
    area_a, area_b = joint.sum(axis=1, keepdims=True), joint.sum(axis=0, keepdims=True)
    iou = joint / np.maximum(area_a + area_b - joint, 1)
    best_b, best_a = iou.argmax(axis=1), iou.argmax(axis=0)
    matches = {i: (int(j), float(iou[i, j])) for i, j in enumerate(best_b)
               if best_a[j] == i and iou[i, j] >= MATCH_IOU}
    agreed = sum(int(joint[i, j]) for i, (j, _) in matches.items())
    return matches, agreed / max(1, int((la > 0).sum()))


def align(a, b):
    """`b` rolled, and reversed if need be, to lie on `a` (both [n, 2], closed rings)."""
    options = []
    for candidate in (b, b[::-1]):
        corr = np.fft.ifft(np.fft.fft(a, axis=0) * np.fft.fft(candidate, axis=0).conj(),
                           axis=0).real.sum(axis=1)
        fitted = np.roll(candidate, int(corr.argmax()), axis=0)
        options.append((float(np.mean((a - fitted) ** 2)), fitted))
    return min(options, key=lambda option: option[0])[1]


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(float(u @ v), -1, 1))))


def compare(a, b, stats):
    """Add one drawing's differences to `stats`; return its topology verdict."""
    va, rows_a, thin_a = graph_inputs(a, 1024, 128, 3)
    vb, rows_b, thin_b = graph_inputs(b, 1024, 128, 3)
    unit = max(a["width"], a["height"])
    matches, agreed = match_regions(a, b)
    stats["page share on a matched region"].append(agreed)
    solid_a = [i for i, thin in enumerate(thin_a) if not thin]
    missing = [i for i in solid_a if i not in matches]
    extra = [j for j in range(len(b["regions"])) if j not in {m for m, _ in matches.values()}]
    stats["counts"]["svg regions"] += len(a["regions"])
    stats["counts"]["svg slivers"] += sum(thin_a)
    stats["counts"]["svg regions without an inkvec twin"] += len(missing)
    stats["counts"]["inkvec regions"] += len(b["regions"])
    stats["counts"]["inkvec regions without an svg twin"] += len(extra)
    stats["counts"]["matched regions"] += len(matches)
    for i in missing:
        stats["area of svg regions without a twin, px2"].append(a["regions"][i]["area"])
    for j in extra:
        stats["area of inkvec regions without a twin, px2"].append(b["regions"][j]["area"])
    for _, iou in matches.values():
        stats["IoU of matched regions"].append(iou)
    to_b = {i: j for i, (j, _) in matches.items()}

    # Region features.
    ra, rb = va["region"], vb["region"]
    for i, j in to_b.items():
        fa, fb = ra[i], rb[j]
        stats["fill difference, levels"].append(float(np.abs(fa[:4] - fb[:4]).max() * 255))
        stats["bounding box difference, px"].append(float(np.abs(fa[4:8] - fb[4:8]).max() * unit))
        stats["centroid difference, px"].append(float(np.linalg.norm(fa[8:10] - fb[8:10]) * unit))
        stats["area difference, %"].append(float(abs(fa[10] - fb[10]) / max(fa[10], 1e-9) * 100))
        stats["hole count differs"].append(float(fa[11] != fb[11]))
        stats["perimeter difference, %"].append(float(abs(fa[12] - fb[12]) / max(fa[12], 1e-9) * 100))
        for k, name in ((13, "compactness"), (14, "solidity"), (16, "circle misfit"),
                        (17, "rectangle fill")):
            stats[f"{name} difference"].append(float(abs(fa[k] - fb[k])))
        stats["mean width difference, %"].append(float(abs(fa[15] - fb[15]) / max(fa[15], 1e-9) * 100))
        stats["touches-page-edge flag differs"].append(float(fa[18] != fb[18]))
        stats["neighbour count differs"].append(float(fa[19] != fb[19]))
        stats["junction count differs"].append(float(fa[20] != fb[20]))
        # The outline as the contour encoder reads it.
        outer_a = va["xy"][(va["ring_region"] == i) & (va["hole"] == 0)]
        outer_b = vb["xy"][(vb["ring_region"] == j) & (vb["hole"] == 0)]
        if len(outer_a) == 1 and len(outer_b) == 1:
            gap = np.linalg.norm(outer_a[0] - align(outer_a[0].astype(float), outer_b[0].astype(float)), axis=1)
            stats["outline sample difference, % of the shape's size (median of a ring)"].append(float(np.median(gap) * 100))
            stats["outline sample difference, % of the shape's size (worst of a ring)"].append(float(gap.max() * 100))

    # Adjacency among matched regions.
    def pairs(values, keep):
        return {tuple(sorted((int(l), int(r)))) for l, r in zip(values["span_left"], values["span_right"])
                if l in keep and r in keep}

    pairs_a = {tuple(sorted((to_b[l], to_b[r]))) for l, r in pairs(va, to_b)}
    pairs_b = pairs(vb, set(to_b.values()))
    stats["counts"]["neighbour pairs in both"] += len(pairs_a & pairs_b)
    stats["counts"]["neighbour pairs only in svg"] += len(pairs_a - pairs_b)
    stats["counts"]["neighbour pairs only in inkvec"] += len(pairs_b - pairs_a)

    # Spans between the same two regions.
    def by_pair(values, graph, rows, rename=None):
        grouped = defaultdict(list)
        for row, (l, r) in enumerate(zip(values["span_left"], values["span_right"])):
            l, r = int(l), int(r)
            if rename is not None:
                if l not in rename or r not in rename:
                    continue
                l, r = rename[l], rename[r]
            grouped[tuple(sorted((l, r)))].append((row, l, graph["spans"][rows[row]]))
        return grouped

    spans_a, spans_b = by_pair(va, a, rows_a, to_b), by_pair(vb, b, rows_b)
    reverse = np.asarray(span_reversal())
    ends = 2 * SPAN_POINTS + SPAN_SCALARS
    for pair in set(spans_a) & set(spans_b):
        if len(spans_a[pair]) != len(spans_b[pair]):
            stats["counts"]["neighbour pairs with a different number of spans"] += 1
            continue
        stats["counts"]["neighbour pairs with the same number of spans"] += 1
        free = list(spans_b[pair])
        for row_a, left_a, span_a in spans_a[pair]:
            middle = np.mean(np.asarray(span_a["points"]), axis=0)
            nearest = min(range(len(free)), key=lambda k: np.linalg.norm(
                np.mean(np.asarray(free[k][2]["points"]), axis=0) - middle))
            row_b, left_b, span_b = free.pop(nearest)
            fa, fb = va["span"][row_a], vb["span"][row_b]
            if left_a != left_b:
                fb = fb[reverse]
            stats["counts"]["spans compared"] += 1
            scalars = 2 * SPAN_POINTS
            stats["span length difference, %"].append(float(abs(fa[scalars] - fb[scalars]) / max(fa[scalars], 1e-9) * 100))
            stats["span closed flag differs"].append(float(fa[scalars + 1] != fb[scalars + 1]))
            stats["span off-chord difference"].append(float(abs(fa[scalars + 3] - fb[scalars + 3])))
            stats["span bulge difference (turn / pi)"].append(float(np.abs(fa[scalars + 5:scalars + 7] - fb[scalars + 5:scalars + 7]).max()))
            stats["span share-of-outline difference"].append(float(np.abs(fa[scalars + 7:scalars + 9] - fb[scalars + 7:scalars + 9]).max()))
            if not span_a["closed"] and not span_b["closed"]:
                points = np.linalg.norm((fa[:scalars] - fb[:scalars]).reshape(SPAN_POINTS, 2), axis=1) * unit
                stats["span sample point difference, px (worst of 16)"].append(float(points.max()))
                stats["junction position difference, px"].extend([float(points[0]), float(points[-1])])
            for end in range(2):
                ea = fa[ends + end * SPAN_END_FEATURES:ends + (end + 1) * SPAN_END_FEATURES]
                eb = fb[ends + end * SPAN_END_FEATURES:ends + (end + 1) * SPAN_END_FEATURES]
                stats["junction degree differs"].append(float(ea[0] != eb[0]))
                if np.linalg.norm(ea[1:3]) > 0.5 and np.linalg.norm(eb[1:3]) > 0.5:
                    stats["span direction at a junction, degrees apart"].append(angle(ea[1:3], eb[1:3]))
                for side in (3, 7):
                    stats["continuing-outline present flag differs"].append(float(ea[side + 2] != eb[side + 2]))
                    if ea[side + 2] and eb[side + 2]:
                        stats["continuing outline direction, degrees apart"].append(angle(ea[side:side + 2], eb[side:side + 2]))
                        stats["straight-through value difference"].append(float(abs(ea[side + 3] - eb[side + 3])))

    # The page map: does the pixel's main region agree?
    top_a, top_b = va["map_ids"][..., 0], vb["map_ids"][..., 0]
    sure = (va["map_weights"][..., 0] >= 128) & (vb["map_weights"][..., 0] >= 128)
    renamed = np.vectorize(lambda i: to_b.get(int(i), -1))(top_a)
    stats["page map pixels whose main region agrees"].append(float((renamed == top_b)[sure].mean()) if sure.any() else 1.0)

    same_regions = not missing and not extra
    same_graph = (same_regions and pairs_a == pairs_b
                  and all(len(spans_a[p]) == len(spans_b[p]) for p in set(spans_a) | set(spans_b)
                          if p in spans_a and p in spans_b)
                  and set(spans_a) == set(spans_b))
    return same_regions, same_graph, len(a["regions"]) - sum(thin_a) == len(b["regions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("svgs", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--limit", type=int, default=160)
    parser.add_argument("--mode", default="quality")
    parser.add_argument("--trace-size", type=int, default=FRAME,
                        help="Longer side of the raster given to Inkvec, in pixels")
    parser.add_argument("--ground", help="Paint an opaque page of this colour under the drawing, e.g. #ffffff")
    parser.add_argument("--jpeg", type=int, default=0,
                        help="Give Inkvec a JPEG of this quality (needs --ground)")
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip this many usable drawings per collection: a disjoint sample")
    parser.add_argument("--cache", type=Path,
                        help="Keep each drawing's render and Inkvec map here and reuse them")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                        help="Override a constant of svg_vector_graph or svg_layer_graph")
    args = parser.parse_args()
    import inkvec_graph
    import svg_layer_graph
    import svg_vector_graph
    for setting in args.set:
        name, value = setting.split("=")
        for module in (svg_vector_graph, svg_layer_graph, inkvec_graph):
            if hasattr(module, name):
                setattr(module, name, float(value))
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    # An even mix: the same number of drawings from every collection, in a fixed shuffle.
    import random

    groups = defaultdict(list)
    for file in sorted(args.svgs.rglob("*.svg")):
        groups[file.parent.name].append(file)
    for members in groups.values():
        random.Random(0).shuffle(members)
    quota, passed = Counter(), Counter()
    files = [file for round_ in zip(*(members + [None] * 10_000 for members in groups.values()))
             for file in round_ if file is not None]
    stats = defaultdict(list)
    stats["counts"] = Counter()
    verdicts, skipped, per_corpus = [], Counter(), defaultdict(lambda: [0, 0])
    per_group = max(1, args.limit // max(1, len(groups)))
    details = []
    with tempfile.TemporaryDirectory() as tmp:
        for file in files:
            if len(verdicts) >= args.limit:
                break
            if quota[file.parent.name] >= per_group:
                continue
            raw = file.read_bytes()
            try:
                if args.ground:
                    # The same opaque page in the graph and in the picture.
                    drawing = etree.fromstring(raw)
                    box_ = compute_letterbox_transform(drawing, target_size=FRAME)
                    page = etree.Element("{http://www.w3.org/2000/svg}rect", {
                        "x": str(box_.vb_x), "y": str(box_.vb_y), "width": str(box_.vb_w),
                        "height": str(box_.vb_h), "fill": args.ground})
                    drawing.insert(0, page)
                    raw = etree.tostring(drawing)
                a = vector_graph_from_svg(raw, FRAME, trace_size=args.trace_size)
            except Exception as exc:  # noqa: BLE001 - the builder's refusals are not this test's subject
                skipped[str(exc)[:40]] += 1
                continue
            if not 2 <= len(a["regions"]) <= 160:
                skipped["too few or too many regions"] += 1
                continue
            passed[file.parent.name] += 1
            if passed[file.parent.name] <= args.offset:
                continue
            stem = (f"{file.parent.name}__{file.stem}.{args.mode}.{args.trace_size}"
                    f".{(args.ground or 'clear').lstrip('#')}.{args.jpeg}")
            kept = args.cache / f"{stem}.npz" if args.cache else None
            try:
                if kept is not None and kept.exists():
                    stored = np.load(kept)
                    rgba, data = stored["rgba"], stored["map"].tobytes()
                else:
                    root = etree.fromstring(raw)
                    t = compute_letterbox_transform(root, target_size=args.trace_size)
                    root.set("viewBox", f"{t.vb_x} {t.vb_y} {t.vb_w} {t.vb_h}")
                    rgba = _render_svg_bytes_rgba(etree.tostring(root), t.content_w, t.content_h)
                    if args.jpeg:
                        png = Path(tmp) / "input.jpg"
                        Image.fromarray(rgba).convert("RGB").save(png, quality=args.jpeg)
                        rgba = np.asarray(Image.open(png).convert("RGBA"))   # what Inkvec is given
                    else:
                        png = Path(tmp) / "input.png"
                        Image.fromarray(rgba).save(png)
                    data = trace_map(args.exe, png, args.mode)
                    if kept is not None:
                        np.savez_compressed(kept, rgba=rgba, map=np.frombuffer(data, dtype=np.uint8))
                b = graph_from_map(data, rgba)
                verdict = compare(a, b, stats)
            except Exception as exc:  # noqa: BLE001 - reported, a broken bridge is a finding
                skipped[f"bridge: {type(exc).__name__}: {str(exc)[:50]}"] += 1
                continue
            verdicts.append((file.parent.name + "/" + file.name, *verdict))
            quota[file.parent.name] += 1
            if not verdict[1]:
                details.append({"file": file.parent.name + "/" + file.name,
                                "svg regions": len(a["regions"]), "inkvec regions": len(b["regions"]),
                                "svg spans": len(a["spans"]), "inkvec spans": len(b["spans"])})
            per_corpus[file.parent.name][0] += 1
            per_corpus[file.parent.name][1] += verdict[1]
            stats["counts"]["drawings with the border margin"] += b["pad"] > 0

    def summary(values):
        v = np.asarray(values, dtype=float)
        return {"n": len(v), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                "max": float(v.max()), "mean": float(v.mean())} if len(v) else {"n": 0}

    n = len(verdicts)
    report = {
        "mode": args.mode, "drawings": n, "skipped": dict(skipped),
        "same regions (every non-sliver svg region has a twin, no extra inkvec region)":
            sum(v[1] for v in verdicts),
        "same graph (regions, neighbours and span counts)": sum(v[2] for v in verdicts),
        "same region count": sum(v[3] for v in verdicts),
        "same graph by corpus": {k: f"{same}/{total}" for k, (total, same) in sorted(per_corpus.items())},
        "counts": dict(stats.pop("counts")),
        "measures": {name: summary(values) for name, values in sorted(stats.items())},
        "different": [v[0] for v in verdicts if not v[2]][:60],
        "different regions": details[:80],
    }
    counts, measures = report["counts"], report["measures"]
    ends = np.asarray(stats.get("span direction at a junction, degrees apart", [0.0]))
    report["score"] = {
        "same graph": report["same graph (regions, neighbours and span counts)"],
        "same regions": report["same regions (every non-sliver svg region has a twin, no extra inkvec region)"],
        "regions without a twin": counts.get("svg regions without an inkvec twin", 0)
        + counts.get("inkvec regions without an svg twin", 0),
        "neighbour pairs on one side only": counts.get("neighbour pairs only in svg", 0)
        + counts.get("neighbour pairs only in inkvec", 0),
        "junction directions over 20 degrees, %": round(float((ends > 20).mean() * 100), 2),
        "junction moved, px p95": round(measures["junction position difference, px"]["p95"], 2),
    }
    print("SCORE", json.dumps(report["score"]))
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("measures", "different", "different regions")}, indent=1))
    for name, s in report["measures"].items():
        if s["n"]:
            print(f"{name:76s} n {s['n']:6d}  median {s['median']:9.4f}  p95 {s['p95']:9.4f}  max {s['max']:9.3f}")


if __name__ == "__main__":
    main()
