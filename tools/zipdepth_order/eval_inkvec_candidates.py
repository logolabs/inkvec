"""Measure next-peel candidate coverage and selection on real inkvec traces."""

import argparse
import json
from pathlib import Path
import time

import inkvec
import numpy as np
import torch

from build_order_graph import build_order_graph
from scipy import ndimage
from render_labels import render_svg_labels
from zipdepth_order import ZipDepthOrderStudent


def matches_valid_peel(candidate, truth, min_iou, max_spill):
    area = np.count_nonzero(candidate)
    if not area:
        return False
    for mask in truth:
        intersection = np.count_nonzero(candidate & mask)
        union = area + np.count_nonzero(mask) - intersection
        if intersection / union >= min_iou and (area - intersection) / area <= max_spill:
            return True
    return False


def select_candidate(scores, masks, min_support=4):
    """Rank regions by their interior scores, skipping pairwise occluder construction."""
    best_id, best_score = None, -np.inf
    for idx, mask in enumerate(masks):
        if np.count_nonzero(mask) < min_support:
            continue
        interior = ndimage.binary_erosion(mask)
        values = scores[interior] if np.count_nonzero(interior) >= min_support else scores[mask]
        if values.size >= 10:
            lo, hi = np.percentile(values, (10, 90))
            trimmed = values[(values >= lo) & (values <= hi)]
            if trimmed.size:
                values = trimmed
        score = values.mean()
        if score > best_score:
            best_id, best_score = idx, score
    return best_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--mode", default="fast")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1 or args.size < 64 or args.size % 64:
        parser.error("Count must be positive and size must be a multiple of 64")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = ZipDepthOrderStudent(upsample_unfold=checkpoint["upsample_unfold"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device).eval()
        model.fuse_for_inference()
        with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
            warmup = torch.zeros((1, 3, args.size, args.size), device=device)
            for _ in range(5):
                model(warmup, normalize_input=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    records = []
    with args.manifest.open(encoding="utf-8") as manifest:
        for line in manifest:
            rec = json.loads(line)
            if rec["split"] == "test":
                records.append(rec)
    np.random.default_rng(42).shuffle(records)
    rows = []
    for rec in records:
        gt = render_svg_labels(rec["svg_text"], target_size=args.size, supersample=2)
        if gt is None:
            continue
        graph = build_order_graph(gt.full_masks, gt.visible_masks, gt.owner_id, gt.valid_mask, gt.rgb)
        if not graph.observable_edges.size or not graph.valid_top_layers.size:
            continue
        truth = gt.visible_masks[graph.valid_top_layers] & gt.valid_mask
        started = time.perf_counter()
        traced = inkvec.trace(gt.rgb, mode=args.mode)
        traced_at = time.perf_counter()
        candidate = render_svg_labels(traced.svg, target_size=args.size, supersample=1, max_operations=256)
        if candidate is None:
            masks = np.zeros((0, args.size, args.size), dtype=bool)
        else:
            masks = candidate.visible_masks & gt.valid_mask
        candidates_at = time.perf_counter()
        selected = None
        if model is not None and len(masks):
            rgb = torch.from_numpy(gt.rgb.copy()).to(device).permute(2, 0, 1)[None].float() / 255
            with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                scores = model(rgb, normalize_input=True)[0, 0].float().cpu().numpy()
            sync()
            selected = select_candidate(scores, masks)
        scored_at = time.perf_counter()
        valid = [matches_valid_peel(mask, truth, 0.8, 0.05) for mask in masks]
        rows.append({
            "source_id": rec["source_id"], "domain": rec.get("domain"), "peel_depth": rec.get("peel_depth", 0),
            "observable_edges": len(graph.observable_edges), "num_candidates": len(masks),
            "candidate_coverage": any(valid),
            "selected_correctly": valid[selected] if selected is not None else (False if model else None),
            "trace_ms": (traced_at - started) * 1000,
            "candidate_raster_ms": (candidates_at - traced_at) * 1000,
            "model_and_pool_ms": (scored_at - candidates_at) * 1000 if model else None,
            "prototype_ms": (scored_at - started) * 1000,
        })
        if len(rows) == args.count:
            break
    if not rows:
        raise RuntimeError("No eligible overlapping test scenes")
    covered = sum(row["candidate_coverage"] for row in rows)
    correct = sum(bool(row["selected_correctly"]) for row in rows)
    report = {
        "size": args.size, "mode": args.mode, "device": str(device), "samples": len(rows),
        "candidate_coverage": covered / len(rows),
        "selection_accuracy_given_coverage": correct / covered if model and covered else None,
        "end_to_end_accuracy": correct / len(rows) if model else None,
        "ms_p50": float(np.median([row["prototype_ms"] for row in rows])),
        "ms_p95": float(np.percentile([row["prototype_ms"] for row in rows], 95)),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({key: value for key, value in report.items() if key != "rows"})


if __name__ == "__main__":
    main()
