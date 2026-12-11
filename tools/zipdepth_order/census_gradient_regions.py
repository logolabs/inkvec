"""How does Inkvec's own map show a shape that is filled with a gradient?

The training graphs come from SVG files and take a gradient-filled shape as one region. The
model will be given Inkvec's map. This counts, for the bench drawings that have gradients,
into how many Inkvec regions each gradient-filled SVG region falls, and how often the two
graphs still agree region for region.

    python census_gradient_regions.py <inkvec.exe> <svg dir> <report.json> [--cache DIR]
        [--trace-size 512] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image

from eval_inkvec_equivalence import FRAME, match_regions, region_labels
from inkvec_graph import graph_from_map, trace_map
from prepare_layer_graphs import MAX_REGIONS, MAX_SPANS
from render_labels import _render_svg_bytes_rgba, compute_letterbox_transform
from svg_vector_graph import gradient_colours, vector_graph_from_svg

MIN_AREA = 20      # pixels at the frame: smaller Inkvec regions are specks, not bands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("svgs", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--trace-size", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    refused, rows = Counter(), []
    with tempfile.TemporaryDirectory() as tmp:
        for file in sorted(args.svgs.rglob("*.svg")):
            if args.limit and len(rows) >= args.limit:
                break
            raw = file.read_bytes()
            if b"Gradient" not in raw:
                continue
            try:
                vector_graph_from_svg(raw, FRAME, trace_size=args.trace_size)
                continue        # built without gradient support: its gradients are unused
            except ValueError:
                pass
            except Exception:  # noqa: BLE001
                continue
            try:
                a = vector_graph_from_svg(raw, FRAME, trace_size=args.trace_size, gradients=True)
            except Exception as error:  # noqa: BLE001
                refused[str(error)[:60]] += 1
                continue
            if not 2 <= len(a["regions"]) <= MAX_REGIONS or len(a["spans"]) > MAX_SPANS:
                refused["too many or too few regions"] += 1
                continue
            means = {tuple(int(colour[k:k + 2], 16) for k in (1, 3, 5))
                     for colour in gradient_colours(etree.fromstring(raw)).values()}
            kept = (args.cache / f"{file.parent.name}__{file.stem}.{args.trace_size}.npz"
                    if args.cache else None)
            try:
                if kept is not None and kept.exists():
                    stored = np.load(kept)
                    rgba, data = stored["rgba"], stored["map"].tobytes()
                else:
                    root = etree.fromstring(raw)
                    t = compute_letterbox_transform(root, target_size=args.trace_size)
                    root.set("viewBox", f"{t.vb_x} {t.vb_y} {t.vb_w} {t.vb_h}")
                    rgba = _render_svg_bytes_rgba(etree.tostring(root), t.content_w, t.content_h)
                    image = Path(tmp) / "input.png"
                    Image.fromarray(rgba).save(image)
                    data = trace_map(args.exe, image, "quality")
                    if kept is not None:
                        np.savez_compressed(kept, rgba=rgba, map=np.frombuffer(data, dtype=np.uint8))
                b = graph_from_map(data, rgba)
            except Exception as error:  # noqa: BLE001
                refused["trace: " + str(error)[:50]] += 1
                continue
            la, lb = region_labels(a), region_labels(b)
            na, nb = len(a["regions"]) + 1, len(b["regions"]) + 1
            joint = np.bincount((la * nb + lb).ravel(), minlength=na * nb).reshape(na, nb)[1:, 1:]
            area_b = joint.sum(axis=0)
            home = joint.argmax(axis=0)                 # the SVG region each Inkvec region lies in
            inside = joint.max(axis=0) > 0.5 * np.maximum(area_b, 1)
            pieces = []
            for index, region in enumerate(a["regions"]):
                if tuple(region["rgba"][:3]) in means and region["rgba"][3] > 0 and region["area"] >= MIN_AREA:
                    pieces.append(int(((home == index) & inside & (area_b >= MIN_AREA)).sum()))
            matches, agreed = match_regions(a, b)
            rows.append({"file": f"{file.parent.name}/{file.name}", "svg regions": len(a["regions"]),
                         "inkvec regions": len(b["regions"]), "twins": len(matches),
                         "pixels that agree": round(agreed, 4), "gradient regions": pieces})
    pieces = [count for row in rows for count in row["gradient regions"]]
    spread = Counter("none" if count == 0 else "one" if count == 1 else "2 to 3" if count <= 3
                     else "4 to 8" if count <= 8 else "9 or more" for count in pieces)
    report = {
        "drawings": len(rows), "refused": dict(refused.most_common()),
        "gradient regions": len(pieces),
        "inkvec regions per gradient region": dict(spread),
        "median inkvec regions per gradient region": float(np.median(pieces)) if pieces else None,
        "svg regions": sum(row["svg regions"] for row in rows),
        "inkvec regions": sum(row["inkvec regions"] for row in rows),
        "regions with a twin": sum(row["twins"] for row in rows),
        "drawings with the same number of regions": sum(
            row["svg regions"] == row["inkvec regions"] for row in rows),
        "by drawing": rows,
    }
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "by drawing"}, indent=1))


if __name__ == "__main__":
    main()
