"""Score one pixel-model checkpoint on the held-out validation set: ordering and grouping.

    python eval_pixel_checkpoint.py <report.json> --shards_dir DIR [--checkpoint FILE]
        [--dav2 DIR | --da3_source DIR --da3_weights DIR] [--split val]

The ordering scores are the trainer's own (`evaluate_model_on_loader`). The grouping score asks
whether the separate visible pieces of one shape get the same value (`pixel_grouping_score`).
Without --checkpoint the released weights are scored: the starting point of a fine-tune, and
the check that a depth network's sign is the trainer's (larger = above). The stored scores of
a checkpoint are printed beside the recomputed ones, which checks this script against the
trainer. `--shards_dir` is the run's own descriptor folder: the one with all peel states gives
the 3,197 validation pictures the fine-tunes were scored on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluate_order import evaluate_model_on_loader
from pixel_grouping_score import grouping_by_value
from pixel_pick_score import top_bottom_picks
from svg_order_dataset import SVGOrderDataset, collate_order_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--dav2", type=str, default="", help="Depth Anything V2 Small folder")
    parser.add_argument("--da3_source", type=str, default="")
    parser.add_argument("--da3_weights", type=str, default="")
    parser.add_argument("--shards_dir", type=str, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--no_grouping", action="store_true", help="skip the slower grouping score")
    args = parser.parse_args()
    device = torch.device("cuda")
    if args.da3_source:
        from layer_da3 import DepthAnything3Order

        model = DepthAnything3Order(args.da3_source, args.da3_weights)
    elif args.dav2:
        from train_full_corpus_ddp import DepthAnythingPeel

        model = DepthAnythingPeel(args.dav2)
    else:
        from zipdepth_order import ZipDepthOrderStudent

        model = ZipDepthOrderStudent(upsample_unfold=False)
    saved = {}
    if args.checkpoint is not None:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
    model = model.to(device).eval()
    data = SVGOrderDataset(Path(args.shards_dir), split=args.split, augment=False)
    loader = DataLoader(data, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_order_batch)
    started = time.perf_counter()
    ordering = evaluate_model_on_loader(model, loader, device=device, use_bf16=True)
    ordering_seconds = time.perf_counter() - started
    picks = top_bottom_picks(model, loader, device)
    grouping = {} if args.no_grouping else grouping_by_value(model, loader, device)
    stored = saved.get("val_metrics") or {}
    report = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else "released weights",
        "architecture": saved.get("architecture") or type(model).__name__,
        "split": args.split, "drawings": len(data),
        "seconds": {"ordering": round(ordering_seconds, 1),
                    "grouping": round(time.perf_counter() - started - ordering_seconds, 1)},
        "stored_in_checkpoint": {k: stored.get(k) for k in
                                 ("eligible_edge_acc", "tiny_edge_acc", "valid_next_peel_acc")},
        "ordering": {k: v for k, v in ordering.items() if not k.startswith("_")
                     and isinstance(v, (int, float, str, list))},
        "grouping": grouping,
        "picks": picks,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    keep = ("eligible_edge_acc", "tiny_edge_acc", "valid_next_peel_acc", "inkvec_boundary_peel_acc")
    print("[PIXEL EVAL] " + json.dumps({"architecture": report["architecture"],
                                        "checkpoint": report["checkpoint"], "drawings": len(data),
                                        "seconds": report["seconds"],
                                        "stored": report["stored_in_checkpoint"],
                                        **{k: report["ordering"].get(k) for k in keep},
                                        **grouping, **picks}), flush=True)


if __name__ == "__main__":
    main()
