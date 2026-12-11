#!/usr/bin/env python3
"""
Layer-Order Evaluation Protocol & Family-Cluster Bootstrap CIs (`evaluate_order.py`)
====================================================================================
Implements Section 9 of the Engineering Handoff:
1. Eligible overlap-edge accuracy (`eligible_edge_acc`) + explicit `edge_coverage_ratio`
2. Stratified accuracy by endpoint area (`tiny_edge_acc` <128px, `medium_edge_acc`, `large_edge_acc`)
3. Valid-next-peel top-1 accuracy (`valid_next_peel_acc`)
4. Within-region score dispersion (`within_region_std`)
5. Teacher disagreement analysis (`teacher_svg_agreement`, `student_acc_on_teacher_errors`)
6. Per-domain breakdown (curated `corpus_svg`, `icons`, `emoji`, `diagrams`, `stack`, `synthetic`)
7. Family-clustered bootstrap 95% confidence intervals (`bootstrap_family_ci`)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from order_losses import pool_region_scores, valid_foreground_norm
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from zipdepth_order import ZipDepthOrderStudent


def select_top_layer_inkvec_boundary(
    norm_pred_2d: np.ndarray,
    owner_2d: np.ndarray,
    vis_ops: List[int],
    global_scores: np.ndarray,
    penalty_weight: float = 1.5,
) -> int:
    """
    `inkvec` Local Shared-Boundary Tournament Top-Layer Selector:
    Instead of relying solely on global canvas-wide region means (which can drift across
    distant corners of the canvas), inspects adjacent region pairs `(u, v)` directly in the
    visible segmentation map `owner_2d` (available at `inkvec` inference time without GT!).
    Along each shared boundary `d(R_u, R_v)` (within a 3-pixel local band), compares the
    local boundary scores of `u` and `v`. Any candidate region `k` that is locally outscored
    by an adjacent neighbor `m` receives an occlusion penalty, so truly unoccluded top layers
    (`out-degree == 0`) win the tournament!
    """
    if len(vis_ops) <= 1:
        return vis_ops[0] if vis_ops else 0

    vis_set = set(vis_ops)
    # Extract horizontal and vertical 2-pixel straddle pairs across region boundaries
    o_left = owner_2d[:, :-2]
    o_right = owner_2d[:, 2:]
    p_left = norm_pred_2d[:, :-2]
    p_right = norm_pred_2d[:, 2:]
    mask_h = (o_left != o_right) & (o_left >= 0) & (o_right >= 0)

    o_top = owner_2d[:-2, :]
    o_bot = owner_2d[2:, :]
    p_top = norm_pred_2d[:-2, :]
    p_bot = norm_pred_2d[2:, :]
    mask_v = (o_top != o_bot) & (o_top >= 0) & (o_bot >= 0)

    u_all = np.concatenate([o_left[mask_h], o_top[mask_v]])
    v_all = np.concatenate([o_right[mask_h], o_bot[mask_v]])
    pu_all = np.concatenate([p_left[mask_h], p_top[mask_v]])
    pv_all = np.concatenate([p_right[mask_h], p_bot[mask_v]])

    if u_all.size == 0:
        return max(vis_ops, key=lambda k: float(global_scores[k]))

    # Canonicalize undirected boundary pairs (a < b) and accumulate local score differences
    swap = u_all > v_all
    a_id = np.where(swap, v_all, u_all).astype(np.int64)
    b_id = np.where(swap, u_all, v_all).astype(np.int64)
    diff_b_minus_a = np.where(swap, pu_all - pv_all, pv_all - pu_all).astype(np.float64)

    pair_keys = a_id * 1024 + b_id
    uniq_keys, inv_idx, counts = np.unique(pair_keys, return_inverse=True, return_counts=True)
    sum_diffs = np.bincount(inv_idx, weights=diff_b_minus_a)
    mean_diffs = sum_diffs / np.maximum(1, counts)

    max_occluder_excess: Dict[int, float] = {k: 0.0 for k in vis_ops}
    for pk, cnt, local_d in zip(uniq_keys.tolist(), counts.tolist(), mean_diffs.tolist()):
        if cnt < 3:
            continue
        a = int(pk // 1024)
        b = int(pk % 1024)
        if a not in vis_set or b not in vis_set:
            continue
        # Blend 65% local boundary diff + 35% global region score diff
        glob_d = float(global_scores[b] - global_scores[a])
        comb_d = 0.65 * float(local_d) + 0.35 * glob_d
        if comb_d > 0.0:
            # b is locally above a -> a is occluded by b
            if comb_d > max_occluder_excess[a]:
                max_occluder_excess[a] = comb_d
        else:
            # a is locally above b -> b is occluded by a
            exc = -comb_d
            if exc > max_occluder_excess[b]:
                max_occluder_excess[b] = exc

    return max(
        vis_ops,
        key=lambda k: float(global_scores[k]) - penalty_weight * max_occluder_excess.get(k, 0.0),
    )


@torch.no_grad()
def evaluate_model_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_ops: int = 64,
    use_bf16: bool = True,
) -> Dict[str, Any]:
    """
    Run full evaluation over `loader` and return aggregate metrics, per-domain metrics,
    and per-family records for bootstrap confidence intervals.
    """
    model.eval()

    total_obs_correct = 0
    total_obs_edges = 0
    total_struct_edges = 0
    total_struct_eval_correct = 0
    total_struct_eval_edges = 0
    total_amb_correct = 0
    total_amb_edges = 0

    area_buckets_correct = {"tiny": 0, "medium": 0, "large": 0}
    area_buckets_total = {"tiny": 0, "medium": 0, "large": 0}

    peel_correct = 0
    inkvec_peel_correct = 0
    peel_total = 0

    region_stds: List[float] = []

    teacher_edges_checked = 0
    teacher_svg_agreed = 0
    student_teacher_agreed = 0
    student_correct_on_teacher_err = 0
    teacher_err_total = 0

    domain_stats: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"obs_correct": 0.0, "obs_total": 0.0, "peel_correct": 0.0, "peel_total": 0.0}
    )
    family_records: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"obs_correct": 0.0, "obs_total": 0.0, "peel_correct": 0.0, "peel_total": 0.0}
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

        op_scores, op_has_support, op_counts = pool_region_scores(
            norm_pred=norm_pred,
            owner_id=owner_id,
            valid_mask=valid_mask,
            boundary_mask=boundary_mask,
            max_ops=max_ops,
        )

        # Also pool teacher scores if available in batch
        has_teacher = "teacher_score" in batch and batch["teacher_valid"].any()
        if has_teacher:
            t_score_gpu = batch["teacher_score"].to(device, non_blocking=True).float()
            t_valid_gpu = batch["teacher_valid"].to(device, non_blocking=True).bool()
            norm_t, _ = valid_foreground_norm(t_score_gpu, t_valid_gpu)
            t_op_scores, t_op_supp, _ = pool_region_scores(
                norm_pred=norm_t,
                owner_id=owner_id,
                valid_mask=t_valid_gpu,
                boundary_mask=boundary_mask,
                max_ops=max_ops,
            )
            t_scores_np = t_op_scores.cpu().numpy()
            t_supp_np = t_op_supp.cpu().numpy()
        else:
            t_scores_np = None
            t_supp_np = None

        op_scores_np = op_scores.cpu().numpy()
        op_supp_np = op_has_support.cpu().numpy()
        op_counts_np = op_counts.cpu().numpy()
        norm_pred_np = norm_pred.cpu().numpy()
        owner_np = owner_id.cpu().numpy()
        valid_np = valid_mask.cpu().numpy()
        bound_np = boundary_mask.cpu().numpy()

        B = rgb.shape[0]
        for b in range(B):
            meta = batch["eval_meta"][b]
            fam_id = str(meta["family_id"])
            dom = str(meta.get("domain", "unknown"))

            s_b = op_scores_np[b]
            supp_b = op_supp_np[b]
            cnt_b = op_counts_np[b]

            struct_edges = meta["structural_edges"]
            obs_edges = meta["observable_edges"]
            amb_edges = meta["ambiguous_edges"]
            valid_top = set(int(x) for x in meta["valid_top_layers"])

            total_struct_edges += int(struct_edges.shape[0])

            # 1. Observable edges
            for e_i in range(obs_edges.shape[0]):
                u = int(obs_edges[e_i, 0])
                v = int(obs_edges[e_i, 1])
                if u < max_ops and v < max_ops and supp_b[u] and supp_b[v]:
                    is_ok = bool(s_b[v] > s_b[u])
                    c_int = 1 if is_ok else 0
                    total_obs_edges += 1
                    total_obs_correct += c_int

                    domain_stats[dom]["obs_total"] += 1.0
                    domain_stats[dom]["obs_correct"] += float(c_int)
                    family_records[fam_id]["obs_total"] += 1.0
                    family_records[fam_id]["obs_correct"] += float(c_int)

                    min_a = float(min(cnt_b[u], cnt_b[v]))
                    if min_a < 128.0:
                        b_key = "tiny"
                    elif min_a < 1024.0:
                        b_key = "medium"
                    else:
                        b_key = "large"
                    area_buckets_total[b_key] += 1
                    area_buckets_correct[b_key] += c_int

                    # Teacher comparison on this edge
                    if t_scores_np is not None and t_supp_np is not None:
                        if t_supp_np[b, u] and t_supp_np[b, v]:
                            t_ok = bool(t_scores_np[b, v] > t_scores_np[b, u])
                            teacher_edges_checked += 1
                            if t_ok:
                                teacher_svg_agreed += 1
                            else:
                                teacher_err_total += 1
                                if is_ok:
                                    student_correct_on_teacher_err += 1
                            if is_ok == t_ok:
                                student_teacher_agreed += 1

            # 2. All structural edges with visible support
            for e_i in range(struct_edges.shape[0]):
                u = int(struct_edges[e_i, 0])
                v = int(struct_edges[e_i, 1])
                if u < max_ops and v < max_ops and supp_b[u] and supp_b[v]:
                    total_struct_eval_edges += 1
                    if s_b[v] > s_b[u]:
                        total_struct_eval_correct += 1

            # 3. Ambiguous same-color edges (tracked separately)
            for e_i in range(amb_edges.shape[0]):
                u = int(amb_edges[e_i, 0])
                v = int(amb_edges[e_i, 1])
                if u < max_ops and v < max_ops and supp_b[u] and supp_b[v]:
                    total_amb_edges += 1
                    if s_b[v] > s_b[u]:
                        total_amb_correct += 1

            # 4. Valid-next-peel top-1 accuracy (global mean vs inkvec local boundary tournament)
            vis_ops = [int(op) for op in meta["visible_op_ids"] if int(op) < max_ops and supp_b[int(op)]]
            if len(vis_ops) >= 2 and len(valid_top) >= 1:
                best_op = max(vis_ops, key=lambda k: float(s_b[k]))
                peel_ok = 1 if best_op in valid_top else 0
                inkvec_best_op = select_top_layer_inkvec_boundary(
                    norm_pred_2d=norm_pred_np[b],
                    owner_2d=owner_np[b],
                    vis_ops=vis_ops,
                    global_scores=s_b,
                )
                inkvec_peel_ok = 1 if inkvec_best_op in valid_top else 0
                peel_total += 1
                peel_correct += peel_ok
                inkvec_peel_correct += inkvec_peel_ok
                domain_stats[dom]["peel_total"] += 1.0
                domain_stats[dom]["peel_correct"] += float(peel_ok)
                family_records[fam_id]["peel_total"] += 1.0
                family_records[fam_id]["peel_correct"] += float(peel_ok)

            # 5. Within-region score dispersion (interior pixels)
            int_mask_b = valid_np[b] & (~bound_np[b]) & (owner_np[b] >= 0)
            for k in vis_ops:
                reg_m = int_mask_b & (owner_np[b] == k)
                if reg_m.sum() >= 8:
                    region_stds.append(float(np.std(norm_pred_np[b][reg_m])))

    # Compute bootstrap 95% CIs over family_id clusters
    obs_ci_low, obs_ci_high = bootstrap_family_ci(
        family_records, num_key="obs_correct", den_key="obs_total"
    )
    peel_ci_low, peel_ci_high = bootstrap_family_ci(
        family_records, num_key="peel_correct", den_key="peel_total"
    )

    per_domain_out = {}
    for dom, st in sorted(domain_stats.items()):
        per_domain_out[dom] = {
            "eligible_edge_acc": float(st["obs_correct"] / max(1.0, st["obs_total"])),
            "num_observable_edges": int(st["obs_total"]),
            "valid_next_peel_acc": float(st["peel_correct"] / max(1.0, st["peel_total"])),
            "num_peel_eval": int(st["peel_total"]),
        }

    return {
        "eligible_edge_acc": float(total_obs_correct / max(1, total_obs_edges)),
        "eligible_edge_acc_ci95": [obs_ci_low, obs_ci_high],
        "num_observable_edges": total_obs_edges,
        "num_structural_edges": total_struct_edges,
        "edge_coverage_ratio": float(total_obs_edges / max(1, total_struct_edges)),
        "structural_visible_edge_acc": float(total_struct_eval_correct / max(1, total_struct_eval_edges)),
        "ambiguous_same_color_edge_acc": float(total_amb_correct / max(1, total_amb_edges)) if total_amb_edges > 0 else None,
        "num_ambiguous_edges": total_amb_edges,
        "tiny_edge_acc": float(area_buckets_correct["tiny"] / max(1, area_buckets_total["tiny"])),
        "num_tiny_edges": area_buckets_total["tiny"],
        "medium_edge_acc": float(area_buckets_correct["medium"] / max(1, area_buckets_total["medium"])),
        "num_medium_edges": area_buckets_total["medium"],
        "large_edge_acc": float(area_buckets_correct["large"] / max(1, area_buckets_total["large"])),
        "num_large_edges": area_buckets_total["large"],
        "valid_next_peel_acc": float(peel_correct / max(1, peel_total)),
        "valid_next_peel_acc_ci95": [peel_ci_low, peel_ci_high],
        "inkvec_boundary_peel_acc": float(inkvec_peel_correct / max(1, peel_total)),
        "num_peel_candidates": peel_total,
        "within_region_std": float(np.mean(region_stds)) if region_stds else 0.0,
        "teacher_svg_agreement_rate": float(teacher_svg_agreed / max(1, teacher_edges_checked)) if teacher_edges_checked > 0 else None,
        "student_teacher_agreement_rate": float(student_teacher_agreed / max(1, teacher_edges_checked)) if teacher_edges_checked > 0 else None,
        "student_acc_on_teacher_errors": float(student_correct_on_teacher_err / max(1, teacher_err_total)) if teacher_err_total > 0 else None,
        "per_domain": per_domain_out,
        "num_families": len(family_records),
        "_family_records": dict(family_records),
    }


def bootstrap_family_ci(
    family_records: Dict[str, Dict[str, float]],
    num_key: str,
    den_key: str,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Compute 95% confidence interval by resampling `family_id` clusters with replacement.
    """
    fams = [v for v in family_records.values() if v.get(den_key, 0.0) > 0]
    if not fams:
        return 0.0, 0.0
    nums = np.array([f[num_key] for f in fams], dtype=np.float64)
    dens = np.array([f[den_key] for f in fams], dtype=np.float64)
    if len(fams) == 1:
        val = float(nums[0] / max(1.0, dens[0]))
        return val, val

    rng = np.random.default_rng(seed)
    n_f = len(fams)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    boot_nums = nums[idx].sum(axis=1)
    boot_dens = np.maximum(1.0, dens[idx].sum(axis=1))
    ratios = boot_nums / boot_dens
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def paired_bootstrap_family_diff(
    fam_a: Dict[str, Dict[str, float]],
    fam_b: Dict[str, Dict[str, float]],
    num_key: str = "obs_correct",
    den_key: str = "obs_total",
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired family-cluster bootstrap comparing Model B minus Model A.
    """
    common = sorted(set(fam_a.keys()) & set(fam_b.keys()))
    common = [k for k in common if fam_a[k].get(den_key, 0.0) > 0 and fam_b[k].get(den_key, 0.0) > 0]
    if not common:
        return {"diff_mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "p_b_greater_a": 0.5}

    na = np.array([fam_a[k][num_key] for k in common], dtype=np.float64)
    da = np.array([fam_a[k][den_key] for k in common], dtype=np.float64)
    nb = np.array([fam_b[k][num_key] for k in common], dtype=np.float64)
    db = np.array([fam_b[k][den_key] for k in common], dtype=np.float64)

    rng = np.random.default_rng(seed)
    n_f = len(common)
    idx = rng.integers(0, n_f, size=(n_boot, n_f))
    acc_a = na[idx].sum(axis=1) / np.maximum(1.0, da[idx].sum(axis=1))
    acc_b = nb[idx].sum(axis=1) / np.maximum(1.0, db[idx].sum(axis=1))
    diffs = acc_b - acc_a

    return {
        "diff_mean": float(np.mean(diffs)),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
        "p_b_greater_a": float(np.mean(diffs > 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ZipDepth Order Student")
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

    ds = SVGOrderDataset(args.shards_dir, split=args.split, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_order_batch)
    res = evaluate_model_on_loader(model, loader, device=device)
    res_clean = {k: v for k, v in res.items() if not k.startswith("_")}
    print(json.dumps(res_clean, indent=2), flush=True)
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(res_clean, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
