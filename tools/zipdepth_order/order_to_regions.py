#!/usr/bin/env python3
"""
Downstream Region Pooling, Peeling & Constrained Completion Interface (`order_to_regions.py`)
=============================================================================================
Implements Section 10 of the Engineering Handoff:
1. Pools pixel-wise continuous layer-order scores (`score_map`) over candidate
   visible region masks `V_0 .. V_{K-1}` (either SVG visible masks or Inkvec
   vectorization/segmentation proposals) using boundary-eroded trimmed means.
2. Ranks visible regions top-down (`larger = visually above`) to select the
   next layer to peel and identify each region's predicted upper occluders.
3. Defines the strict interface to the separate Silhouette-Completion module
   and enforces the hard non-modification constraint outside `editable_mask`:
       output = (1 - editable_mask) * original + editable_mask * prediction
   guaranteeing that 100% of non-occluded visible pixels are preserved verbatim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage


@dataclass
class RegionOrderSummary:
    region_id: int
    score_trimmed_mean: float
    score_median: float
    score_std: float
    visible_area_px: int
    interior_area_px: int
    has_valid_support: bool
    predicted_occluders: List[int]  # Region IDs j in contact with i that have s_j > s_i


@dataclass
class CompletionInterfacePacket:
    target_region_id: int
    visible_mask: np.ndarray         # (H, W) bool: known visible mask V_i (MUST be preserved)
    occluder_union_mask: np.ndarray  # (H, W) bool: union of predicted upper occluders V_j
    editable_mask: np.ndarray        # (H, W) bool: permitted occlusion zone (occluder_union & ~visible_mask)
    crop_bbox: Tuple[int, int, int, int]  # (y0, y1, x0, x1) context window


def pool_scores_for_regions(
    score_map: np.ndarray,
    visible_masks: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    erode_px: int = 1,
    min_support_px: int = 4,
    contact_radius: int = 3,
    occluder_margin: float = -0.05,
) -> Tuple[List[RegionOrderSummary], List[int]]:
    """
    Pool `score_map` `(H, W)` over `visible_masks` `(K, H, W)` and determine
    top-down peel ranking and per-region predicted occluders.

    Returns:
        `(region_summaries, ranked_peel_order_top_to_bottom)`
    """
    K, H, W = visible_masks.shape
    if valid_mask is None:
        valid_mask = np.ones((H, W), dtype=bool)

    struct = ndimage.generate_binary_structure(2, 1)
    summaries: List[RegionOrderSummary] = []

    for i in range(K):
        vis_i = visible_masks[i].astype(bool) & valid_mask
        vis_area = int(vis_i.sum())
        if vis_area < min_support_px:
            summaries.append(
                RegionOrderSummary(
                    region_id=i,
                    score_trimmed_mean=-1e9,
                    score_median=-1e9,
                    score_std=0.0,
                    visible_area_px=vis_area,
                    interior_area_px=0,
                    has_valid_support=False,
                    predicted_occluders=[],
                )
            )
            continue

        if erode_px > 0:
            eroded = ndimage.binary_erosion(vis_i, structure=struct, iterations=erode_px)
        else:
            eroded = vis_i

        int_area = int(eroded.sum())
        pool_mask = eroded if int_area >= min_support_px else vis_i
        vals = score_map[pool_mask].astype(np.float64)

        if vals.size >= 10:
            lo, hi = np.percentile(vals, [10.0, 90.0])
            trimmed = vals[(vals >= lo) & (vals <= hi)]
            t_mean = float(trimmed.mean()) if trimmed.size > 0 else float(vals.mean())
        else:
            t_mean = float(vals.mean())

        summaries.append(
            RegionOrderSummary(
                region_id=i,
                score_trimmed_mean=t_mean,
                score_median=float(np.median(vals)),
                score_std=float(np.std(vals)),
                visible_area_px=vis_area,
                interior_area_px=int_area,
                has_valid_support=True,
                predicted_occluders=[],
            )
        )

    # Identify adjacent regions j that are predicted above region i
    dilated_masks = [
        ndimage.binary_dilation(visible_masks[i].astype(bool), structure=struct, iterations=contact_radius)
        if summaries[i].has_valid_support
        else np.zeros((H, W), dtype=bool)
        for i in range(K)
    ]

    for i in range(K):
        if not summaries[i].has_valid_support:
            continue
        occluders_i: List[int] = []
        for j in range(K):
            if i == j or not summaries[j].has_valid_support:
                continue
            # Check spatial contact between V_i and V_j
            if np.any(dilated_masks[i] & visible_masks[j]):
                if summaries[j].score_trimmed_mean > summaries[i].score_trimmed_mean + occluder_margin:
                    occluders_i.append(j)
        summaries[i].predicted_occluders = occluders_i

    # Rank supported regions from highest score (topmost / peel first) to lowest
    supported_ids = [s.region_id for s in summaries if s.has_valid_support]
    ranked_top_down = sorted(
        supported_ids,
        key=lambda rid: summaries[rid].score_trimmed_mean,
        reverse=True,
    )
    return summaries, ranked_top_down


def build_completion_packet(
    target_region_id: int,
    visible_masks: np.ndarray,
    summaries: Sequence[RegionOrderSummary],
    context_pad_px: int = 16,
) -> CompletionInterfacePacket:
    """
    Construct the `CompletionInterfacePacket` for `target_region_id`, defining the
    exact `editable_mask` where silhouette completion is permitted to reconstruct
    hidden contours.
    """
    K, H, W = visible_masks.shape
    vis_i = visible_masks[target_region_id].astype(bool).copy()
    occluder_union = np.zeros((H, W), dtype=bool)

    for occ_id in summaries[target_region_id].predicted_occluders:
        if 0 <= occ_id < K and occ_id != target_region_id:
            occluder_union |= visible_masks[occ_id].astype(bool)

    # Completion may ONLY modify pixels inside the permitted occlusion region
    # and NEVER overwrite visible pixels of target_region_id
    editable_mask = occluder_union & (~vis_i)

    union_roi = vis_i | editable_mask
    ys, xs = np.nonzero(union_roi)
    if ys.size > 0:
        y0 = max(0, int(ys.min()) - context_pad_px)
        y1 = min(H, int(ys.max()) + 1 + context_pad_px)
        x0 = max(0, int(xs.min()) - context_pad_px)
        x1 = min(W, int(xs.max()) + 1 + context_pad_px)
    else:
        y0, y1, x0, x1 = 0, H, 0, W

    return CompletionInterfacePacket(
        target_region_id=target_region_id,
        visible_mask=vis_i,
        occluder_union_mask=occluder_union,
        editable_mask=editable_mask,
        crop_bbox=(y0, y1, x0, x1),
    )


def apply_completion_constraint(
    original: np.ndarray,
    prediction: np.ndarray,
    editable_mask: np.ndarray,
    visible_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Enforce the hard silhouette-completion constraint (Section 10):
        output = (1 - editable_mask) * original + editable_mask * prediction

    If `visible_mask` is provided, explicitly strips `visible_mask` from
    `editable_mask` first so non-occluded visible pixels of the object can
    never be altered under any circumstance.
    """
    eff_edit = editable_mask.astype(bool)
    if visible_mask is not None:
        eff_edit = eff_edit & (~visible_mask.astype(bool))

    if original.ndim == 3 and eff_edit.ndim == 2:
        mask_arr = eff_edit[:, :, None]
    else:
        mask_arr = eff_edit

    out = np.where(mask_arr, prediction, original)
    return out.astype(original.dtype)
