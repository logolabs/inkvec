"""Where is the completion trial weak? Variants scored on cached traces (no model, no GPU).

    python amodal_dev.py <export.npz> <inkvec.exe> <cache_dir> [--gate 0.4]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.ops import unary_union

sys.path.insert(0, "M:/AI STORAGE/SVGIfication/tools/zipdepth_order")
import amodal_inkvec as A
from inkvec_graph import graph_from_map, trace_map


def load(table, index, info, exe, cache, size):
    file = cache / f"t{index:03d}.pkl"
    if file.exists():
        return pickle.loads(file.read_bytes())
    rgb = table[f"rgb_{index}"]
    picture = cache / f"t{index:03d}.png"
    Image.fromarray(rgb).save(picture)
    try:
        graph = graph_from_map(trace_map(exe, picture), np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]), frame=size)
        polygons = A.region_polygons(graph)
        labels = A.label_raster(graph, size, size)
        item = {"polygons": polygons, "labels": labels, "ground": A.ground_region(labels),
                "fills": [r["rgba"][:3] for r in graph["regions"]]}
    except Exception as error:
        item = {"failed": repr(error)[:200]}
    picture.unlink(missing_ok=True)
    file.write_bytes(pickle.dumps(item))
    return item


def raster(shape, size):
    return A.paint([shape], [0], size, size) == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path)
    parser.add_argument("exe", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--gate", type=float, default=0.4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    rows = []          # one per covered true shape: drawing, variant scores
    for index, info in enumerate(infos):
        item = load(table, index, info, args.exe, args.cache, size)
        if "failed" in item:
            continue
        polygons, labels, ground = item["polygons"], item["labels"], item["ground"]
        pred = table[f"pred_{index}"].astype(np.float32)
        owner = table[f"owner_{index}"].astype(np.int32)
        full = A.unpack(table, "full", index, (info["shapes"], size, size))
        heights, _ = A.heights_of(pred, labels, ground)
        shown = np.bincount(owner[owner >= 0], minlength=len(full)).astype(np.float64)
        covered = 1 - shown / np.maximum(full.reshape(len(full), -1).sum(1), 1)
        twin = {}
        for region in range(len(polygons)):
            inside = (labels == region) & (owner >= 0)
            if region == ground or inside.sum() < 4:
                continue
            counts = np.bincount(owner[inside], minlength=len(full))
            if counts.max() >= 0.5 * (labels == region).sum():
                twin[region] = int(counts.argmax())
        regions = [r for r in range(len(polygons)) if r != ground and np.isfinite(heights[r]) and not polygons[r].is_empty]

        def model_over(a, gate=args.gate):
            return [b for b in regions if b != a and heights[b] - heights[a] >= gate]

        def true_over(a):
            if a not in twin:
                return []
            t = twin[a]
            return [b for b in regions if b != a and b in twin and twin[b] > t
                    and (full[t] & (owner == twin[b])).sum() >= 4]

        variants = {}
        for name, over_of, mode in (("hull, model order", model_over, "hull"), ("hull, true order", true_over, "hull"),
                                    ("group, model order", model_over, "group"), ("group, true order", true_over, "group"),
                                    ("fit, model order", model_over, "fit"),
                                    ("group+fit, model order", model_over, "groupfit"), ("group+fit, true order", true_over, "groupfit")):
            sets = {a: set(over_of(a)) for a in regions}
            done, _ = A.complete(polygons, heights, ground, args.gate, mode, fills=item["fills"], over_sets=sets)
            variants[name] = {a: done[a] for a in regions}
        for shape in range(len(full)):
            if covered[shape] < 0.02 or shown[shape] < 8:
                continue
            mine = [r for r in regions if twin.get(r) == shape]
            if not mine:
                continue
            visible = np.isin(labels, mine)
            others = (labels >= 0) & ~visible & (labels != ground)
            row = {"drawing": index, "domain": info["domain"], "covered": float(covered[shape]),
                   "visible only": A.iou(visible, full[shape]),
                   "ceiling (truth under other regions)": A.iou(visible | (full[shape] & others), full[shape])}
            for name, done in variants.items():
                whole = np.zeros((size, size), dtype=bool)
                for r in mine:
                    whole |= raster(done[r], size)
                row[name] = A.iou(whole, full[shape])
            rows.append(row)
    names = [k for k in rows[0] if k not in ("drawing", "domain", "covered")]
    rng = np.random.default_rng(0)
    drawing = np.array([r["drawing"] for r in rows])
    ids = np.unique(drawing)
    base = np.array([r["visible only"] for r in rows])
    print(f"{len(rows)} covered shapes in {len(ids)} drawings")
    for name in names:
        value = np.array([r[name] for r in rows])
        gain = value - base
        boots = []
        for _ in range(1000):
            pick = rng.choice(ids, len(ids))
            mask = np.concatenate([np.flatnonzero(drawing == d) for d in pick])
            boots.append(gain[mask].mean())
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  {name:38s} IoU {value.mean():.3f}  gain {gain.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  "
              f"better {int((gain > 0.01).sum()):3d}  worse {int((gain < -0.01).sum()):3d}")
    if args.out:
        args.out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
