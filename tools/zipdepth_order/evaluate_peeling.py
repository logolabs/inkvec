#!/usr/bin/env python3
"""
Iterative Layer-Peeling Evaluator (`evaluate_peeling.py`)
=========================================================
Implements Section 8 Phase D and Section 9.1 of the Engineering Handoff:
1. `compute_peel_prefix_depth`: Measures how many consecutive top-down peel
   steps (`argmax s_k` among remaining visible layers) remain conflict-free
   against the ground-truth overlap DAG before the first ordering violation.
2. Evaluates both single-render prefix peeling and multi-step re-rendered peeled
   SVG states (`peel_depth = 0, 1, 2, ...`), where removing top layers exposes
   previously occluded operations.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from order_losses import pool_region_scores, valid_foreground_norm
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from zipdepth_order import ZipDepthOrderStudent


def compute_peel_prefix_depth(
    op_scores: np.ndarray,
    visible_op_ids: np.ndarray,
    structural_edges: np.ndarray,
) -> Tuple[int, int, float]:
    """
    Simulate greedy top-down peeling from `op_scores` over `visible_op_ids`:
    At each step, pick the remaining visible operation `k*` with highest `op_scores[k*]`.
    Check whether any remaining operation `j` in `remaining` satisfies `(k* -> j)` in
    `structural_edges` (meaning `j` is above `k*` and still unpeeled).
    If no such `j` exists, `k*` is a valid peel; remove `k*` and continue.
    Otherwise stop.

    Returns:
        `(valid_prefix_steps, total_peelable_ops, prefix_fraction)`
    """
    remaining: Set[int] = [int(k) for k in visible_op_ids]
    if len(remaining) <= 1:
        return len(remaining), len(remaining), 1.0

    rem_set = set(remaining)
    # Build adjacency: blockers[u] = set of v > u that overlap u
    blockers: Dict[int, Set[int]] = defaultdict(set)
    for e_i in range(structural_edges.shape[0]):
        u = int(structural_edges[e_i, 0])
        v = int(structural_edges[e_i, 1])
        if u in rem_set and v in rem_set and u < v:
            blockers[u].add(v)

    # Sort candidates by descending predicted score (topmost first)
    ranked = sorted(rem_set, key=lambda k: float(op_scores[k]), reverse=True)
    peeled_so_far: Set[int] = set()
    valid_steps = 0

    for cand in ranked:
        active_blockers = blockers[cand] - peeled_so_far
        if len(active_blockers) == 0:
            peeled_so_far.add(cand)
            valid_steps += 1
        else:
            break

    total_ops = len(rem_set)
    return valid_steps, total_ops, float(valid_steps) / float(max(1, total_ops))


@torch.no_grad()
def evaluate_peeling_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_ops: int = 64,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate single-render peel prefix depth and re-rendered peeled-state accuracy.
    """
    model.eval()

    prefix_steps_list: List[int] = []
    prefix_frac_list: List[float] = []
    full_peel_success_list: List[int] = []

    by_depth: Dict[int, Dict[str, float]] = defaultdict(
        lambda: {
            "count": 0.0,
            "peel_top1_correct": 0.0,
            "peel_top1_total": 0.0,
            "obs_edge_correct": 0.0,
            "obs_edge_total": 0.0,
            "prefix_frac_sum": 0.0,
        }
    )

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        owner_id = batch["owner_id"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        boundary_mask = batch["boundary_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
            pred = model(rgb, normalize_input=True)

        pred_f32 = pred[:, 0].float() if pred.dim() == 4 else pred.float()
        fg_mask = valid_mask.bool() & (owner_id >= 0) & (owner_id < max_ops)
        norm_pred, _ = valid_foreground_norm(pred_f32, fg_mask)

        op_scores, op_has_support, _ = pool_region_scores(
            norm_pred=norm_pred,
            owner_id=owner_id,
            valid_mask=valid_mask,
            boundary_mask=boundary_mask,
            max_ops=max_ops,
        )

        op_scores_np = op_scores.cpu().numpy()
        op_supp_np = op_has_support.cpu().numpy()

        B = rgb.shape[0]
        for b in range(B):
            meta = batch["eval_meta"][b]
            p_depth = int(meta.get("peel_depth", 0))
            s_b = op_scores_np[b]
            supp_b = op_supp_np[b]

            vis_ops = np.array(
                [int(op) for op in meta["visible_op_ids"] if int(op) < max_ops and supp_b[int(op)]],
                dtype=np.int32,
            )
            struct_edges = meta["structural_edges"]
            obs_edges = meta["observable_edges"]
            valid_top = set(int(x) for x in meta["valid_top_layers"])

            steps, total_ops, frac = compute_peel_prefix_depth(
                op_scores=s_b,
                visible_op_ids=vis_ops,
                structural_edges=struct_edges,
            )
            if total_ops >= 2:
                prefix_steps_list.append(steps)
                prefix_frac_list.append(frac)
                full_peel_success_list.append(1 if steps == total_ops else 0)

            d_rec = by_depth[p_depth]
            d_rec["count"] += 1.0
            d_rec["prefix_frac_sum"] += frac

            if len(vis_ops) >= 2 and len(valid_top) >= 1:
                best_op = int(max(vis_ops, key=lambda k: float(s_b[k])))
                d_rec["peel_top1_total"] += 1.0
                if best_op in valid_top:
                    d_rec["peel_top1_correct"] += 1.0

            for e_i in range(obs_edges.shape[0]):
                u = int(obs_edges[e_i, 0])
                v = int(obs_edges[e_i, 1])
                if u < max_ops and v < max_ops and supp_b[u] and supp_b[v]:
                    d_rec["obs_edge_total"] += 1.0
                    if s_b[v] > s_b[u]:
                        d_rec["obs_edge_correct"] += 1.0

    depth_breakdown = {}
    for d, st in sorted(by_depth.items()):
        depth_breakdown[f"peel_depth_{d}"] = {
            "num_samples": int(st["count"]),
            "valid_next_peel_acc": float(st["peel_top1_correct"] / max(1.0, st["peel_top1_total"])),
            "eligible_edge_acc": float(st["obs_edge_correct"] / max(1.0, st["obs_edge_total"])),
            "mean_peel_prefix_fraction": float(st["prefix_frac_sum"] / max(1.0, st["count"])),
        }

    # Aggregate specifically over peeled states (peel_depth >= 1)
    peeled_top1_c = sum(st["peel_top1_correct"] for d, st in by_depth.items() if d >= 1)
    peeled_top1_t = sum(st["peel_top1_total"] for d, st in by_depth.items() if d >= 1)
    peeled_edge_c = sum(st["obs_edge_correct"] for d, st in by_depth.items() if d >= 1)
    peeled_edge_t = sum(st["obs_edge_total"] for d, st in by_depth.items() if d >= 1)

    return {
        "mean_peel_prefix_steps": float(np.mean(prefix_steps_list)) if prefix_steps_list else 0.0,
        "mean_peel_prefix_fraction": float(np.mean(prefix_frac_list)) if prefix_frac_list else 0.0,
        "complete_scene_peel_rate": float(np.mean(full_peel_success_list)) if full_peel_success_list else 0.0,
        "peeled_states_valid_next_peel_acc": float(peeled_top1_c / max(1.0, peeled_top1_t)) if peeled_top1_t > 0 else None,
        "peeled_states_eligible_edge_acc": float(peeled_edge_c / max(1.0, peeled_edge_t)) if peeled_edge_t > 0 else None,
        "num_peeled_state_samples": int(sum(st["count"] for d, st in by_depth.items() if d >= 1)),
        "by_peel_depth": depth_breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate iterative layer peeling")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--shards_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--upsample_unfold", action="store_true")
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ZipDepthOrderStudent(upsample_unfold=args.upsample_unfold).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    model.load_state_dict({k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}, strict=False)

    ds = SVGOrderDataset(args.shards_dir, split=args.split, augment=False, include_peeled=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_order_batch)
    res = evaluate_peeling_on_loader(model, loader, device=device)
    print(json.dumps(res, indent=2), flush=True)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
