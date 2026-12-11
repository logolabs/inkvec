#!/usr/bin/env python3
"""
Vectorized Branchless FP32 Losses for SVG Layer Ordering (`order_losses.py`)
============================================================================
Combines:
1. Section 7 Overlap-DAG Ranking (`L_order` + `L_flat` + optional conflict-gated `L_teacher`)
2. Illustrator's Depth (`arXiv:2511.17454`) `loss_inverse_median` + `loss_l1_grad_median`
   on compacted draw-order depth (`_, ngt = np.unique(owner_id, return_inverse=True)`)
3. ZipDepth (`arXiv:2607.08771`) `ZipDepthLoss`: Median/MAD Scale-and-Shift Invariant L1
   (`alpha_ssi=1.0`) + 4-scale pyramid spatial gradient matching (`alpha_grad=2.0, grad_scales=4`).

Optimized with `perf_kit` zero-host-sync principles:
- Zero Python branches on GPU tensors (`if tensor.any():`) or `.item()` calls inside
  `forward_async`, eliminating all per-step CPU-GPU stream synchronizations and
  allowing full `torch.compile` graph capture.
- All normalization, scatter-pooling, and reductions execute in FP32 to prevent
  underflow/overflow under BF16 mixed precision.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def valid_foreground_norm(
    pred: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Branchless FP32 mean/std normalization of `pred` `(B, H, W)` or `(B, 1, H, W)`
    over `valid_mask` `(B, H, W)`:
        norm(D) = (D - mean_valid(D)) / max(std_valid(D), eps)
    """
    d = pred[:, 0].float() if pred.dim() == 4 else pred.float()
    m = valid_mask.bool()
    m_float = m.float()
    counts = m_float.sum(dim=(1, 2), keepdim=True)  # (B, 1, 1)
    has_valid = counts[:, 0, 0] >= 2.0

    safe_counts = torch.clamp(counts, min=1.0)
    masked_d = torch.where(m, d, torch.zeros_like(d))
    mean = masked_d.sum(dim=(1, 2), keepdim=True) / safe_counts

    diff = torch.where(m, d - mean, torch.zeros_like(d))
    var = (diff * diff).sum(dim=(1, 2), keepdim=True) / safe_counts
    std = torch.clamp(torch.sqrt(var + 1e-8), min=eps)

    norm_d = torch.where(m & has_valid[:, None, None], (d - mean) / std, torch.zeros_like(d))
    return norm_d, has_valid


def median_mad_norm(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact Median/MAD normalization shared by Illustrator's Depth (`reg_median` in
    `arXiv:2511.17454`) and ZipDepth (`ZipDepthLoss._normalize` in `arXiv:2607.08771`):
        p_hat = (p - median_M(p)) / max(MAD_M(p), eps)
        t_hat = (t - median_M(t)) / max(MAD_M(t), eps)
    Branchless FP32 implementation safe for all-zero/empty masks.
    """
    p = pred[:, 0].float() if pred.dim() == 4 else pred.float()
    t = target[:, 0].float() if target.dim() == 4 else target.float()
    m = mask.bool()
    m_f = m.float()
    B = p.shape[0]

    counts = m_f.sum(dim=(1, 2), keepdim=True)
    has_valid = counts[:, 0, 0] >= 4.0
    safe_M = torch.clamp(counts, min=1.0)

    p_nan = torch.where(m, p, torch.full_like(p, float("nan")))
    t_nan = torch.where(m, t, torch.full_like(t, float("nan")))

    p_med = torch.nanmedian(p_nan.reshape(B, -1), dim=1).values.reshape(B, 1, 1)
    t_med = torch.nanmedian(t_nan.reshape(B, -1), dim=1).values.reshape(B, 1, 1)
    p_med = torch.nan_to_num(p_med, nan=0.0)
    t_med = torch.nan_to_num(t_med, nan=0.0)

    p_mad = (torch.where(m, (p - p_med).abs(), torch.zeros_like(p))).sum(
        dim=(1, 2), keepdim=True
    ) / safe_M
    t_mad = (torch.where(m, (t - t_med).abs(), torch.zeros_like(t))).sum(
        dim=(1, 2), keepdim=True
    ) / safe_M

    # Ensure non-degenerate target MAD > eps for active samples
    valid_b = has_valid & (t_mad[:, 0, 0] > eps)
    p_hat = torch.where(
        m & valid_b[:, None, None],
        (p - p_med) / torch.clamp(p_mad, min=eps),
        torch.zeros_like(p),
    )
    t_hat = torch.where(
        m & valid_b[:, None, None],
        (t - t_med) / torch.clamp(t_mad, min=eps),
        torch.zeros_like(t),
    )
    return p_hat, t_hat, valid_b


def compute_compacted_svg_depth_target(
    owner_id: torch.Tensor,
    op_counts: torch.Tensor,
    dag_levels: Optional[torch.Tensor] = None,
    max_ops: int = 64,
    blend_dag_weight: float = 0.25,
) -> torch.Tensor:
    """
    Vectorized GPU version of Illustrator's Depth (`arXiv:2511.17454`)
    `_, ngt = np.unique(depth_img, return_inverse=True)`:
    Maps each visible operation `k in 0..K-1` to its compacted visible rank `1..V`
    (computed via cumulative count of visible operations `op_counts > 0`),
    with background `owner_id < 0` at `0.0`.
    Optionally blends with longest-path `dag_levels` so disjoint co-level shapes
    are softly regularized while strict paint order is preserved on overlaps.
    """
    B, H, W = owner_id.shape
    vis_flag = (op_counts > 0.0).float()  # (B, max_ops)
    compacted_rank = torch.cumsum(vis_flag, dim=1)  # (B, max_ops) in 1..V
    total_vis = torch.clamp(compacted_rank[:, -1:], min=1.0)
    norm_rank = compacted_rank / total_vis  # (B, max_ops) in (0, 1]

    if dag_levels is not None and blend_dag_weight > 0.0:
        op_target = (1.0 - blend_dag_weight) * norm_rank + blend_dag_weight * dag_levels.float()
    else:
        op_target = norm_rank

    own_clamped = torch.clamp(owner_id.long(), 0, max_ops - 1)
    fg_px = (owner_id >= 0) & (owner_id < max_ops)
    gathered = torch.gather(op_target, 1, own_clamped.reshape(B, -1)).reshape(B, H, W)
    # Foreground is in [0.1, 1.0], background is 0.0 (larger = visually above)
    dense_gt = torch.where(fg_px, 0.1 + 0.9 * gathered, torch.zeros_like(gathered))
    return dense_gt


def compute_id_zipdepth_ssi_and_grad_loss(
    pred: torch.Tensor,
    dense_gt: torch.Tensor,
    valid_mask: torch.Tensor,
    alpha_ssi: float = 1.0,
    alpha_grad: float = 2.0,
    grad_scales: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Combined loss from Illustrator's Depth (`arXiv:2511.17454`: `loss_inverse_median` +
    `loss_l1_grad_median`) and ZipDepth (`arXiv:2607.08771`: `ZipDepthLoss` with
    `alpha_ssi=1.0, alpha_grad=2.0, grad_scales=4`):
      1. Normalizes `pred` and `dense_gt` via Median/MAD (`reg_median`).
      2. Computes masked L1 (`ssi_loss` / `loss_inverse_median`).
      3. Computes 4-scale pyramid L1 spatial gradient matching (`grad_loss`).
    Returns `(total_ssi_grad_loss, ssi_loss, grad_loss)` as branchless FP32 tensors.
    """
    zero_anchor = pred.sum() * 0.0
    p_hat, t_hat, valid_b = median_mad_norm(pred, dense_gt, valid_mask)
    m = (valid_mask.bool() & valid_b[:, None, None]).float()
    M_sum = m.sum()

    # 1. SSI / Inverse-Median L1 loss
    ssi_loss = torch.where(
        M_sum > 0.0,
        ((p_hat - t_hat).abs() * m).sum() / torch.clamp(M_sum, min=1.0),
        zero_anchor,
    )

    # 2. Multi-scale pyramid gradient L1 loss (k = 1, 2, 4, 8)
    grad_total = zero_anchor
    for scale in range(grad_scales):
        k = 1 << scale
        if k > 1:
            p_s = F.avg_pool2d(p_hat.unsqueeze(1), kernel_size=k, stride=k).squeeze(1)
            t_s = F.avg_pool2d(t_hat.unsqueeze(1), kernel_size=k, stride=k).squeeze(1)
            m_s = (F.avg_pool2d(m.unsqueeze(1), kernel_size=k, stride=k).squeeze(1) > 0.99).float()
        else:
            p_s, t_s, m_s = p_hat, t_hat, m

        p_dx = p_s[:, :, 1:] - p_s[:, :, :-1]
        p_dy = p_s[:, 1:, :] - p_s[:, :-1, :]
        t_dx = t_s[:, :, 1:] - t_s[:, :, :-1]
        t_dy = t_s[:, 1:, :] - t_s[:, :-1, :]

        m_x = m_s[:, :, 1:] * m_s[:, :, :-1]
        m_y = m_s[:, 1:, :] * m_s[:, :-1, :]

        loss_x = ((p_dx - t_dx).abs() * m_x).sum()
        loss_y = ((p_dy - t_dy).abs() * m_y).sum()
        denom = m_x.sum() + m_y.sum()
        scale_grad = torch.where(
            denom > 0.0,
            (loss_x + loss_y) / torch.clamp(denom, min=1.0),
            zero_anchor,
        )
        grad_total = grad_total + scale_grad

    grad_loss = grad_total / float(max(1, grad_scales))
    total = alpha_ssi * ssi_loss + alpha_grad * grad_loss
    return total, ssi_loss, grad_loss


def precompute_pool_metadata(
    owner_id: torch.Tensor,
    valid_mask: torch.Tensor,
    boundary_mask: Optional[torch.Tensor] = None,
    max_ops: int = 64,
    min_support_px: int = 1,
) -> Dict[str, torch.Tensor]:
    """
    `perf_kit` side-stream pre-indexer for region pooling and flatness loss:
    Computes the single combined `scatter_add_` target index `pool_idx` `(B, H*W)`
    (using interior pixels for regions with >= 4 interior pixels and all valid pixels
    otherwise, routing background/excluded pixels to `sink_idx = max_ops`), along
    with `inv_final_cnt` `(B, max_ops)`, `op_has_support`, `final_cnt`, and `fg_mask`
    on the asynchronous side stream so the main compute stream executes only ONE
    `scatter_add_` on `d_flat` (with no `torch.where` full-image copies)!
    """
    B, H, W = owner_id.shape
    device = owner_id.device
    own_flat = owner_id.long().reshape(B, -1)
    fg_mask = valid_mask.bool() & (owner_id >= 0) & (owner_id < max_ops)
    fg_valid = fg_mask.reshape(B, -1)

    sink_idx = max_ops
    idx_all = torch.where(fg_valid, own_flat, torch.full_like(own_flat, sink_idx))
    cnt_all = torch.zeros((B, max_ops + 1), dtype=torch.float32, device=device)
    cnt_all.scatter_add_(1, idx_all, fg_valid.float())
    cnt_all = cnt_all[:, :max_ops]

    if boundary_mask is not None:
        int_mask = fg_mask & (~boundary_mask.bool())
        int_valid = int_mask.reshape(B, -1)
        idx_int = torch.where(int_valid, own_flat, torch.full_like(own_flat, sink_idx))
        cnt_int = torch.zeros((B, max_ops + 1), dtype=torch.float32, device=device)
        cnt_int.scatter_add_(1, idx_int, int_valid.float())
        cnt_int = cnt_int[:, :max_ops]

        use_interior = cnt_int >= 4.0  # (B, max_ops)
        final_cnt = torch.where(use_interior, cnt_int, cnt_all)
        own_clamped = torch.clamp(own_flat, 0, max_ops - 1)
        px_use_int = torch.gather(use_interior, 1, own_clamped)
        pool_idx = torch.where(px_use_int, idx_int, idx_all)
    else:
        int_mask = fg_mask
        final_cnt = cnt_all
        pool_idx = idx_all

    op_has_support = final_cnt >= float(min_support_px)
    inv_final_cnt = torch.where(
        op_has_support,
        1.0 / torch.clamp(final_cnt, min=1.0),
        torch.zeros_like(final_cnt),
    )
    fg_counts = fg_mask.float().sum(dim=(1, 2), keepdim=True)
    return {
        "pool_idx": pool_idx,
        "inv_final_cnt": inv_final_cnt,
        "op_has_support": op_has_support,
        "final_cnt": final_cnt,
        "fg_mask": fg_mask,
        "fg_counts": fg_counts,
        "int_mask": int_mask,
    }


def pool_region_scores_preindexed(
    norm_pred: torch.Tensor,
    pool_idx: torch.Tensor,
    inv_final_cnt: torch.Tensor,
    max_ops: int = 64,
) -> torch.Tensor:
    """
    Single-scatter region score pooling using side-stream precomputed `pool_idx`
    and `inv_final_cnt`. Cuts main-stream atomic `scatter_add_` calls from 4 to 1
    and eliminates all intermediate masked copies of `norm_pred`!
    """
    B = norm_pred.shape[0]
    d_flat = norm_pred.float().reshape(B, -1)
    sum_buf = torch.zeros((B, max_ops + 1), dtype=torch.float32, device=norm_pred.device)
    sum_buf.scatter_add_(1, pool_idx, d_flat)
    return sum_buf[:, :max_ops] * inv_final_cnt


def pool_region_scores(
    norm_pred: torch.Tensor,
    owner_id: torch.Tensor,
    valid_mask: torch.Tensor,
    boundary_mask: Optional[torch.Tensor] = None,
    max_ops: int = 64,
    min_support_px: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Branchless vectorized FP32 region score pooling using `scatter_add_`.
    """
    meta = precompute_pool_metadata(
        owner_id=owner_id,
        valid_mask=valid_mask,
        boundary_mask=boundary_mask,
        max_ops=max_ops,
        min_support_px=min_support_px,
    )
    op_scores = pool_region_scores_preindexed(
        norm_pred=norm_pred,
        pool_idx=meta["pool_idx"],
        inv_final_cnt=meta["inv_final_cnt"],
        max_ops=max_ops,
    )
    return op_scores, meta["op_has_support"], meta["final_cnt"]


def compute_order_loss_branchless(
    norm_pred: torch.Tensor,
    op_scores: torch.Tensor,
    op_has_support: torch.Tensor,
    observable_edges: torch.Tensor,
    edge_valid: torch.Tensor,
    edge_weights: Optional[torch.Tensor] = None,
    boundary_pairs: Optional[torch.Tensor] = None,
    pair_valid: Optional[torch.Tensor] = None,
    margin: float = 0.2,
    temperature: float = 1.0,
    hard_violation_boost: float = 1.5,
    boundary_pair_weight: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    100% branchless directed overlap ranking loss `L_order` (zero CPU-GPU syncs).
    """
    B, max_ops = op_scores.shape
    zero_anchor = norm_pred.sum() * 0.0

    i_idx = torch.clamp(observable_edges[:, :, 0].long(), 0, max_ops - 1)
    j_idx = torch.clamp(observable_edges[:, :, 1].long(), 0, max_ops - 1)

    s_i = torch.gather(op_scores, 1, i_idx)
    s_j = torch.gather(op_scores, 1, j_idx)
    supp_i = torch.gather(op_has_support, 1, i_idx)
    supp_j = torch.gather(op_has_support, 1, j_idx)

    active_e = edge_valid.bool() & supp_i & supp_j & (i_idx != j_idx)
    active_e_f = active_e.float()
    diff = s_j - s_i
    raw_loss = F.softplus(-(diff - margin) / temperature)

    weights = edge_weights.float() if edge_weights is not None else torch.ones_like(raw_loss)
    violation_mult = torch.where(
        diff < margin,
        torch.full_like(weights, hard_violation_boost),
        torch.ones_like(weights),
    )
    eff_w = torch.where(active_e, weights * violation_mult, torch.zeros_like(weights))
    w_sum = eff_w.sum()

    edge_loss = torch.where(
        w_sum > 0.0,
        (raw_loss * eff_w).sum() / torch.clamp(w_sum, min=1e-6),
        zero_anchor,
    )
    num_active_edges = active_e_f.sum()
    num_correct_edges = ((diff > 0.0) & active_e).float().sum()

    if boundary_pairs is not None and pair_valid is not None and boundary_pair_weight > 0.0:
        _, H, W = norm_pred.shape
        yi = torch.clamp(boundary_pairs[:, :, 2].long(), 0, H - 1)
        xi = torch.clamp(boundary_pairs[:, :, 3].long(), 0, W - 1)
        yj = torch.clamp(boundary_pairs[:, :, 4].long(), 0, H - 1)
        xj = torch.clamp(boundary_pairs[:, :, 5].long(), 0, W - 1)

        flat_pred = norm_pred.reshape(B, H * W)
        p_i = torch.gather(flat_pred, 1, yi * W + xi)
        p_j = torch.gather(flat_pred, 1, yj * W + xj)

        active_p_f = pair_valid.bool().float()
        p_sum = active_p_f.sum()
        p_diff = p_j - p_i
        p_raw = F.softplus(-(p_diff - margin) / temperature)
        pair_loss = torch.where(
            p_sum > 0.0,
            (p_raw * active_p_f).sum() / torch.clamp(p_sum, min=1.0),
            zero_anchor,
        )
    else:
        pair_loss = zero_anchor

    total_order_loss = edge_loss + boundary_pair_weight * pair_loss
    return total_order_loss, edge_loss, pair_loss, num_correct_edges, num_active_edges


def compute_order_loss(
    norm_pred: torch.Tensor,
    op_scores: torch.Tensor,
    op_has_support: torch.Tensor,
    observable_edges: torch.Tensor,
    edge_valid: torch.Tensor,
    edge_weights: Optional[torch.Tensor] = None,
    boundary_pairs: Optional[torch.Tensor] = None,
    pair_valid: Optional[torch.Tensor] = None,
    margin: float = 0.2,
    temperature: float = 1.0,
    hard_violation_boost: float = 1.5,
    boundary_pair_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    tot, el, pl, corr, act = compute_order_loss_branchless(
        norm_pred=norm_pred,
        op_scores=op_scores,
        op_has_support=op_has_support,
        observable_edges=observable_edges,
        edge_valid=edge_valid,
        edge_weights=edge_weights,
        boundary_pairs=boundary_pairs,
        pair_valid=pair_valid,
        margin=margin,
        temperature=temperature,
        hard_violation_boost=hard_violation_boost,
        boundary_pair_weight=boundary_pair_weight,
    )
    act_val = float(act.detach().item())
    corr_val = float(corr.detach().item())
    return tot, {
        "edge_loss": float(el.detach().item()),
        "pair_loss": float(pl.detach().item()),
        "observable_edge_acc": corr_val / max(1.0, act_val) if act_val > 0 else 1.0,
        "num_active_edges": act_val,
    }


def compute_teacher_loss(
    pred: torch.Tensor,
    teacher_score: torch.Tensor,
    teacher_valid: torch.Tensor,
    teacher_conflict_free: Optional[torch.Tensor],
    owner_id: torch.Tensor,
    op_counts: torch.Tensor,
    conflict_gating: bool = True,
    smooth_l1_beta: float = 1.0,
    max_ops: int = 64,
) -> torch.Tensor:
    """
    Branchless scale-free, region-balanced teacher distillation loss `L_teacher`
    plus multi-scale gradient matching on non-conflicting teacher support.
    """
    zero_anchor = pred.sum() * 0.0
    if conflict_gating and teacher_conflict_free is not None:
        t_mask = teacher_valid.bool() & teacher_conflict_free.bool()
    else:
        t_mask = teacher_valid.bool()

    t_mask = t_mask & (owner_id >= 0) & (owner_id < max_ops)
    norm_s, s_ok = valid_foreground_norm(pred, t_mask)
    norm_t, t_ok = valid_foreground_norm(teacher_score, t_mask)
    active_b = s_ok & t_ok
    eff_mask = t_mask & active_b[:, None, None]

    B, H, W = norm_s.shape
    own_clamped = torch.clamp(owner_id.long(), 0, max_ops - 1)
    area_per_px = torch.gather(
        op_counts, 1, own_clamped.reshape(B, -1)
    ).reshape(B, H, W)
    px_weight = torch.clamp(16.0 / torch.sqrt(torch.clamp(area_per_px, min=16.0)), min=0.1, max=2.0)
    px_weight = torch.where(eff_mask, px_weight, torch.zeros_like(px_weight))

    w_sum = px_weight.sum()
    pointwise = F.smooth_l1_loss(norm_s, norm_t, beta=smooth_l1_beta, reduction="none")
    return torch.where(
        w_sum > 0.0,
        (pointwise * px_weight).sum() / torch.clamp(w_sum, min=1e-6),
        zero_anchor,
    )


def compute_flat_loss(
    norm_pred: torch.Tensor,
    op_scores: torch.Tensor,
    op_has_support: torch.Tensor,
    owner_id: torch.Tensor,
    valid_mask: torch.Tensor,
    boundary_mask: Optional[torch.Tensor] = None,
    max_ops: int = 64,
    smooth_l1_beta: float = 0.5,
) -> torch.Tensor:
    """
    Branchless within-operation smoothness/flatness loss `L_flat`.
    """
    zero_anchor = norm_pred.sum() * 0.0
    B, H, W = norm_pred.shape
    int_mask = valid_mask.bool() & (owner_id >= 0) & (owner_id < max_ops)
    if boundary_mask is not None:
        int_mask = int_mask & (~boundary_mask.bool())

    own_clamped = torch.clamp(owner_id.long(), 0, max_ops - 1)
    own_flat = own_clamped.reshape(B, -1)
    target_mean = torch.gather(op_scores.detach(), 1, own_flat).reshape(B, H, W)
    supp_px = torch.gather(op_has_support, 1, own_flat).reshape(B, H, W)

    eff_mask_f = (int_mask & supp_px).float()
    m_sum = eff_mask_f.sum()
    dev = F.smooth_l1_loss(norm_pred, target_mean, beta=smooth_l1_beta, reduction="none")
    return torch.where(
        m_sum > 0.0,
        (dev * eff_mask_f).sum() / torch.clamp(m_sum, min=1.0),
        zero_anchor,
    )


def compute_dag_loss(
    op_scores: torch.Tensor,
    op_has_support: torch.Tensor,
    dag_levels: torch.Tensor,
) -> torch.Tensor:
    zero_anchor = op_scores.sum() * 0.0
    m = op_has_support.float()
    cnt = m.sum(dim=1, keepdim=True)
    valid_b = cnt[:, 0] >= 2.0
    safe_cnt = torch.clamp(cnt, min=1.0)
    mu = (dag_levels * m).sum(dim=1, keepdim=True) / safe_cnt
    var = (((dag_levels - mu) * m) ** 2).sum(dim=1, keepdim=True) / safe_cnt
    std = torch.clamp(torch.sqrt(var + 1e-6), min=1e-3)
    norm_dag = (dag_levels - mu) / std

    active_f = (op_has_support & valid_b[:, None]).float()
    a_sum = active_f.sum()
    loss = F.smooth_l1_loss(op_scores, norm_dag, beta=0.5, reduction="none")
    return torch.where(
        a_sum > 0.0,
        (loss * active_f).sum() / torch.clamp(a_sum, min=1.0),
        zero_anchor,
    )


def compute_top_peel_loss(
    op_scores: torch.Tensor,
    op_has_support: torch.Tensor,
    valid_top_mask: torch.Tensor,
    margin: float = 0.25,
) -> torch.Tensor:
    """
    Branchless Top-Layer Margin Ranking Loss (`L_top_peel`) for `inkvec` layer peeling:
    Ensures every visible valid topmost layer `v in valid_top_layers` (out-degree 0 in the
    occlusion DAG) outscores all visible blocked/occluded layers `u not in valid_top_layers`
    by at least `margin`, preventing any occluded shape from winning `argmax` during peeling!
    """
    zero_anchor = op_scores.sum() * 0.0
    top_m = op_has_support.bool() & valid_top_mask.bool()  # (B, max_ops)
    non_top_m = op_has_support.bool() & (~valid_top_mask.bool())  # (B, max_ops)

    has_both = top_m.any(dim=1) & non_top_m.any(dim=1)  # (B,)
    # Pairwise difference: s_top (B, K, 1) - s_non_top (B, 1, K)
    diff = op_scores.unsqueeze(2) - op_scores.unsqueeze(1)
    pair_active = (
        top_m.unsqueeze(2)
        & non_top_m.unsqueeze(1)
        & has_both[:, None, None]
    )
    pair_loss = F.softplus(-(diff - margin))
    active_f = pair_active.float()
    a_sum = active_f.sum()
    return torch.where(
        a_sum > 0.0,
        (pair_loss * active_f).sum() / torch.clamp(a_sum, min=1.0),
        zero_anchor,
    )


class SVGOrderCriterion(nn.Module):
    """
    Unified loss module supporting:
      1. Section 7 Overlap-Graph runs (`Run A`, `Run B`, `Run C`, `Run D`)
      2. The combined Illustrator's Depth (`arXiv:2511.17454`) + ZipDepth (`arXiv:2607.08771`)
         direct SVG training recipe (`w_id_ssi=1.0, w_id_grad=2.0, grad_scales=4`),
         enabling high-speed training from scratch or from ZipDepth init without needing
         the slow 1536x1536 teacher!
      3. `L_top_peel` (`w_top_peel`) top-layer margin ranking for `inkvec` layer peeling.
    """

    def __init__(
        self,
        w_order: float = 1.0,
        w_teacher_max: float = 0.25,
        teacher_warmup_frac: float = 0.10,
        conflict_gating: bool = True,
        w_flat: float = 0.10,
        w_dag: float = 0.0,
        w_id_ssi: float = 0.0,
        w_id_grad: float = 0.0,
        grad_scales: int = 4,
        w_top_peel: float = 0.0,
        margin: float = 0.2,
        boundary_pair_weight: float = 0.25,
        max_ops: int = 64,
        pool_half_res: bool = False,
    ) -> None:
        super().__init__()
        self.w_order = w_order
        self.w_teacher_max = w_teacher_max
        self.teacher_warmup_frac = teacher_warmup_frac
        self.conflict_gating = conflict_gating
        self.w_flat = w_flat
        self.w_dag = w_dag
        self.w_id_ssi = w_id_ssi
        self.w_id_grad = w_id_grad
        self.grad_scales = grad_scales
        self.w_top_peel = w_top_peel
        self.margin = margin
        self.boundary_pair_weight = boundary_pair_weight
        self.max_ops = max_ops
        self.pool_half_res = pool_half_res

    def get_teacher_weight(self, progress: float) -> float:
        if self.w_teacher_max <= 0.0:
            return 0.0
        if self.w_order <= 0.0 or self.teacher_warmup_frac <= 0.0:
            return self.w_teacher_max
        ramp = min(1.0, max(0.0, progress / self.teacher_warmup_frac))
        return float(self.w_teacher_max * ramp)

    def forward_async(
        self,
        pred: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        w_t: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Zero-host-sync forward pass (`perf_kit` style).
        When `self.pool_half_res` is True and `H >= 128`, region score pooling and
        flatness loss operate on 2x strided interior subgrids (4x fewer atomic scatter_add_
        operations) while boundary_pairs still index the full-resolution prediction map.
        If `_pool_idx_sub` was precomputed on `side_stream`, uses single-scatter pre-indexed
        pooling (`1` scatter_add_ instead of `4`).
        """
        pred_f32 = pred[:, 0].float() if pred.dim() == 4 else pred.float()
        owner_id = batch["owner_id"]
        valid_mask = batch["valid_mask"]
        boundary_mask = batch.get("boundary_mask")

        if self.pool_half_res and pred_f32.shape[1] >= 128:
            pred_sub = pred_f32[:, ::2, ::2]
            if "_pool_idx_sub" in batch:
                fg_sub = batch["_fg_sub"]
                counts_sub = batch["_fg_counts_sub"]
                has_val_sub = counts_sub[:, 0, 0] >= 2.0
                safe_c = torch.clamp(counts_sub, min=1.0)
                mu_sub = torch.where(fg_sub, pred_sub, torch.zeros_like(pred_sub)).sum(dim=(1, 2), keepdim=True) / safe_c
                diff_sub = torch.where(fg_sub, pred_sub - mu_sub, torch.zeros_like(pred_sub))
                std_sub = torch.clamp(torch.sqrt((diff_sub * diff_sub).sum(dim=(1, 2), keepdim=True) / safe_c + 1e-8), min=1e-4)
                norm_sub = torch.where(fg_sub & has_val_sub[:, None, None], (pred_sub - mu_sub) / std_sub, torch.zeros_like(pred_sub))
                norm_pred = (pred_f32 - mu_sub) / std_sub

                op_scores = pool_region_scores_preindexed(
                    norm_pred=norm_sub,
                    pool_idx=batch["_pool_idx_sub"],
                    inv_final_cnt=batch["_inv_final_cnt_sub"],
                    max_ops=self.max_ops,
                )
                op_has_support = batch["_op_has_support_sub"]
                op_counts = batch["_final_cnt_sub"]
                flat_norm_pred = norm_sub
                flat_owner_id = batch["_owner_sub"]
                flat_valid_mask = batch["_valid_sub"]
                flat_boundary_mask = batch.get("_bound_sub")
            else:
                owner_sub = owner_id[:, ::2, ::2]
                valid_sub = valid_mask[:, ::2, ::2]
                bound_sub = boundary_mask[:, ::2, ::2] if boundary_mask is not None else None

                fg_sub = valid_sub.bool() & (owner_sub >= 0) & (owner_sub < self.max_ops)
                m_f = fg_sub.float()
                counts_sub = m_f.sum(dim=(1, 2), keepdim=True)
                has_val_sub = counts_sub[:, 0, 0] >= 2.0
                safe_c = torch.clamp(counts_sub, min=1.0)
                mu_sub = torch.where(fg_sub, pred_sub, torch.zeros_like(pred_sub)).sum(dim=(1, 2), keepdim=True) / safe_c
                diff_sub = torch.where(fg_sub, pred_sub - mu_sub, torch.zeros_like(pred_sub))
                std_sub = torch.clamp(torch.sqrt((diff_sub * diff_sub).sum(dim=(1, 2), keepdim=True) / safe_c + 1e-8), min=1e-4)
                norm_sub = torch.where(fg_sub & has_val_sub[:, None, None], (pred_sub - mu_sub) / std_sub, torch.zeros_like(pred_sub))
                norm_pred = (pred_f32 - mu_sub) / std_sub

                op_scores, op_has_support, op_counts = pool_region_scores(
                    norm_pred=norm_sub,
                    owner_id=owner_sub,
                    valid_mask=valid_sub,
                    boundary_mask=bound_sub,
                    max_ops=self.max_ops,
                )
                flat_norm_pred = norm_sub
                flat_owner_id = owner_sub
                flat_valid_mask = valid_sub
                flat_boundary_mask = bound_sub
        else:
            fg_mask = valid_mask.bool() & (owner_id >= 0) & (owner_id < self.max_ops)
            norm_pred, _ = valid_foreground_norm(pred_f32, fg_mask)

            op_scores, op_has_support, op_counts = pool_region_scores(
                norm_pred=norm_pred,
                owner_id=owner_id,
                valid_mask=valid_mask,
                boundary_mask=boundary_mask,
                max_ops=self.max_ops,
            )
            flat_norm_pred = norm_pred
            flat_owner_id = owner_id
            flat_valid_mask = valid_mask
            flat_boundary_mask = boundary_mask

        zero_anchor = pred_f32.sum() * 0.0

        # 1. L_order
        if self.w_order > 0.0:
            l_order, _, _, corr_edges, act_edges = compute_order_loss_branchless(
                norm_pred=norm_pred,
                op_scores=op_scores,
                op_has_support=op_has_support,
                observable_edges=batch["observable_edges"],
                edge_valid=batch["edge_valid"],
                edge_weights=batch.get("edge_weights"),
                boundary_pairs=batch.get("boundary_pairs"),
                pair_valid=batch.get("pair_valid"),
                margin=self.margin,
                boundary_pair_weight=self.boundary_pair_weight,
            )
        else:
            with torch.no_grad():
                _, _, _, corr_edges, act_edges = compute_order_loss_branchless(
                    norm_pred=norm_pred,
                    op_scores=op_scores,
                    op_has_support=op_has_support,
                    observable_edges=batch["observable_edges"],
                    edge_valid=batch["edge_valid"],
                    edge_weights=batch.get("edge_weights"),
                    boundary_pairs=batch.get("boundary_pairs"),
                    pair_valid=batch.get("pair_valid"),
                    margin=self.margin,
                    boundary_pair_weight=0.0,
                )
            l_order = zero_anchor

        # 2. L_teacher (offline teacher distillation)
        if self.w_teacher_max > 0.0 and "teacher_score" in batch and "teacher_valid" in batch:
            l_teacher = compute_teacher_loss(
                pred=pred_f32,
                teacher_score=batch["teacher_score"],
                teacher_valid=batch["teacher_valid"],
                teacher_conflict_free=batch.get("teacher_conflict_free"),
                owner_id=owner_id,
                op_counts=op_counts,
                conflict_gating=self.conflict_gating,
                max_ops=self.max_ops,
            )
        else:
            l_teacher = zero_anchor

        # 3. Illustrator's Depth (2511.17454) + ZipDepth (2607.08771) Median/MAD SSI + Multi-Scale Gradient Loss
        if self.w_id_ssi > 0.0 or self.w_id_grad > 0.0:
            compacted_gt = compute_compacted_svg_depth_target(
                owner_id=owner_id,
                op_counts=op_counts,
                dag_levels=batch.get("dag_levels"),
                max_ops=self.max_ops,
            )
            l_id_zipdepth, _, _ = compute_id_zipdepth_ssi_and_grad_loss(
                pred=pred_f32,
                dense_gt=compacted_gt,
                valid_mask=valid_mask,
                alpha_ssi=self.w_id_ssi,
                alpha_grad=self.w_id_grad,
                grad_scales=self.grad_scales,
            )
        else:
            l_id_zipdepth = zero_anchor

        # 4. L_flat
        if self.w_flat > 0.0:
            l_flat = compute_flat_loss(
                norm_pred=flat_norm_pred,
                op_scores=op_scores,
                op_has_support=op_has_support,
                owner_id=flat_owner_id,
                valid_mask=flat_valid_mask,
                boundary_mask=flat_boundary_mask,
                max_ops=self.max_ops,
            )
        else:
            l_flat = zero_anchor

        # 5. L_dag
        if self.w_dag > 0.0 and "dag_levels" in batch:
            l_dag = compute_dag_loss(op_scores, op_has_support, batch["dag_levels"])
        else:
            l_dag = zero_anchor

        # 6. L_top_peel (Top-layer margin loss for inkvec peeling)
        if self.w_top_peel > 0.0 and "valid_top_mask" in batch:
            l_top_peel = compute_top_peel_loss(
                op_scores=op_scores,
                op_has_support=op_has_support,
                valid_top_mask=batch["valid_top_mask"],
                margin=max(self.margin, 0.25),
            )
        else:
            l_top_peel = zero_anchor

        raw_total = (
            self.w_order * l_order
            + w_t * l_teacher
            + l_id_zipdepth
            + self.w_flat * l_flat
            + self.w_dag * l_dag
            + self.w_top_peel * l_top_peel
        )
        total_loss = torch.where(torch.isfinite(raw_total), raw_total, zero_anchor)

        step_vec = torch.stack(
            [
                total_loss.detach(),
                l_order.detach(),
                l_teacher.detach(),
                l_flat.detach(),
                l_dag.detach(),
                corr_edges.detach(),
                act_edges.detach(),
                l_id_zipdepth.detach(),
            ]
        )
        return total_loss, step_vec

    def forward(
        self,
        pred: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        progress: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        w_t = self.get_teacher_weight(progress)
        total_loss, step_vec = self.forward_async(pred, batch, w_t=w_t)
        vals = step_vec.tolist()
        corr_e, act_e = vals[5], vals[6]
        edge_acc = corr_e / max(1.0, act_e) if act_e > 0 else 1.0
        metrics = {
            "loss_total": float(vals[0]),
            "loss_order": float(vals[1]),
            "loss_teacher": float(vals[2]),
            "loss_flat": float(vals[3]),
            "loss_dag": float(vals[4]),
            "loss_id_zipdepth": float(vals[7]),
            "w_teacher_cur": float(w_t),
            "observable_edge_acc": float(edge_acc),
            "num_active_edges": float(act_e),
        }
        return total_loss, metrics
