#!/usr/bin/env python3
"""
Partial-Order Overlap DAG and Observable Edge Builder (`build_order_graph.py`)
=============================================================================
Constructs the directed overlap graph from per-operation `full_masks` and
`visible_masks` rendered by `render_labels.py`.

Separates:
1. `structural_edges`: All ground-truth overlaps (i -> j, i < j) where
   `full_masks[i] & full_masks[j]` is non-empty. Forms a strict DAG.
   Disjoint objects (even if adjacent) produce NO edges.
2. `observable_edges`: Subset of structural edges that have:
   - Sufficient visible support for both endpoints (`vis_i >= min_visible_px`,
     `vis_j >= min_visible_px`),
   - Visible occlusion evidence inside the current frame/crop
     (`visible_masks[j] & full_masks[i]` non-empty and local visible contact),
   - Distinguishable RGB contrast across the occlusion boundary
     (`color_diff_l2 >= min_color_diff_l2`).
3. `ambiguous_edges`: Structural edges with visible contact but near-identical
   RGB color (`color_diff_l2 < min_color_diff_l2`), tracked separately so they
   do not corrupt rank loss or inflate/deflate metrics silently.
4. `valid_top_layers`: Visible operations that have out-degree 0 in the active
   visible occlusion graph (i.e. valid candidates to peel next).
5. `dag_levels` and `dense_dag_target`: Longest-path depth in the structural
   DAG, normalized to [0, 1] per image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage


@dataclass
class OrderGraphResult:
    num_ops: int
    structural_edges: np.ndarray        # (E_struct, 2) int32 [lower_i, upper_j]
    observable_edges: np.ndarray        # (E_obs, 2) int32 [lower_i, upper_j]
    observable_edge_weights: np.ndarray # (E_obs,) float32 importance weights
    ambiguous_edges: np.ndarray         # (E_amb, 2) int32 same-color overlaps
    occluded_edges: np.ndarray          # (E_occ, 2) int32 hidden/unobservable overlaps
    boundary_mask: np.ndarray           # (H, W) bool reliable occlusion contact zone
    boundary_pairs: np.ndarray          # (P, 6) int32 [i, j, y_i, x_i, y_j, x_j]
    dag_levels: np.ndarray              # (K,) float32 normalized longest-path level
    dense_dag_target: np.ndarray        # (H, W) float32 per-pixel normalized DAG level
    visible_op_ids: np.ndarray          # (V,) int32 operations with >= min_visible_px
    valid_top_layers: np.ndarray        # (T,) int32 visible ops unoccluded from above
    visible_areas: np.ndarray           # (K,) int32 pixel count per op
    edge_coverage_ratio: float          # |observable_edges| / max(1, |structural_edges|)


def compute_longest_path_levels(
    num_ops: int,
    edges: np.ndarray,
) -> np.ndarray:
    """
    Compute longest-path topological depth in the acyclic graph `edges` (i -> j with i < j).
    Returns normalized float32 levels in [0, 1] of shape (num_ops,).
    """
    if num_ops <= 0:
        return np.zeros((0,), dtype=np.float32)

    levels = np.zeros((num_ops,), dtype=np.int32)
    if edges.shape[0] > 0:
        # Since i < j for all edges, a single pass in topological order 0..K-1 is exact
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        for idx in order:
            u = int(edges[idx, 0])
            v = int(edges[idx, 1])
            if u < v:
                if levels[u] + 1 > levels[v]:
                    levels[v] = levels[u] + 1

    max_lvl = int(levels.max()) if levels.size > 0 else 0
    if max_lvl > 0:
        return (levels.astype(np.float32) / float(max_lvl)).astype(np.float32)
    return np.zeros((num_ops,), dtype=np.float32)


def build_order_graph(
    full_masks: np.ndarray,
    visible_masks: np.ndarray,
    owner_id: np.ndarray,
    valid_mask: np.ndarray,
    rgb: np.ndarray,
    min_overlap_px: int = 1,
    min_visible_px: int = 4,
    contact_radius: int = 3,
    min_color_diff_l2: float = 6.0,
    max_pairs_per_edge: int = 8,
    max_total_pairs: int = 256,
    rng_seed: int = 0,
) -> OrderGraphResult:
    """
    Build the structural overlap DAG, filter to currently observable training edges,
    extract boundary contact masks & interior pixel pairs, and identify valid top layers.
    """
    K, H, W = full_masks.shape
    rng = np.random.default_rng(rng_seed)

    # Effective visible masks on valid foreground pixels
    # (render_labels.py already preserves thin shapes in valid_mask)
    eff_vis = visible_masks & valid_mask[None, :, :]
    visible_areas = eff_vis.reshape(K, -1).sum(axis=1).astype(np.int32)

    visible_op_ids = np.nonzero(visible_areas >= min_visible_px)[0].astype(np.int32)

    structural_list: List[Tuple[int, int]] = []
    observable_list: List[Tuple[int, int]] = []
    observable_weights: List[float] = []
    ambiguous_list: List[Tuple[int, int]] = []
    occluded_list: List[Tuple[int, int]] = []
    boundary_pairs_list: List[Tuple[int, int, int, int, int, int]] = []

    boundary_mask = np.zeros((H, W), dtype=bool)
    struct_disk = ndimage.generate_binary_structure(2, 1)

    # Track active visible occlusions (i -> j where i is visible and j visibly covers part of i)
    # to identify valid next layers to peel.
    vis_out_degree = np.zeros((K,), dtype=np.int32)

    # Precompute bounding boxes of full_masks for fast pair rejection
    bboxes = np.zeros((K, 4), dtype=np.int32)
    has_full = np.zeros((K,), dtype=bool)
    for k in range(K):
        ys, xs = np.nonzero(full_masks[k])
        if ys.size > 0:
            has_full[k] = True
            bboxes[k] = [ys.min(), ys.max() + 1, xs.min(), xs.max() + 1]

    for i in range(K):
        if not has_full[i]:
            continue
        yi0, yi1, xi0, xi1 = bboxes[i]
        for j in range(i + 1, K):
            if not has_full[j]:
                continue
            yj0, yj1, xj0, xj1 = bboxes[j]
            # Fast bounding-box intersection check
            y0 = max(yi0, yj0)
            y1 = min(yi1, yj1)
            x0 = max(xi0, xj0)
            x1 = min(xi1, xj1)
            if y0 >= y1 or x0 >= x1:
                continue

            sub_full_i = full_masks[i, y0:y1, x0:x1]
            sub_full_j = full_masks[j, y0:y1, x0:x1]
            overlap_sub = sub_full_i & sub_full_j
            overlap_px = int(overlap_sub.sum())
            if overlap_px < min_overlap_px:
                # Disjoint shapes (even if touching at 0-area boundary) -> NO edge
                continue

            structural_list.append((i, j))

            # Check whether j visibly covers part of i's full footprint
            sub_vis_j_on_i = eff_vis[j, y0:y1, x0:x1] & sub_full_i
            vis_occlusion_px = int(sub_vis_j_on_i.sum())

            # If i is currently visible and j visibly covers part of i, j blocks i from being peeled first
            if visible_areas[i] >= min_visible_px and vis_occlusion_px >= min_overlap_px:
                vis_out_degree[i] += 1

            # Check single-image observability criteria for training edge (i -> j)
            if visible_areas[i] < min_visible_px or visible_areas[j] < min_visible_px:
                occluded_list.append((i, j))
                continue

            if vis_occlusion_px < min_overlap_px:
                # Overlap between i and j is completely hidden under some later op k > j
                occluded_list.append((i, j))
                continue

            # Expand crop window by contact_radius to check local visible boundary contact
            cy0 = max(0, y0 - contact_radius - 1)
            cy1 = min(H, y1 + contact_radius + 1)
            cx0 = max(0, x0 - contact_radius - 1)
            cx1 = min(W, x1 + contact_radius + 1)

            vis_i_crop = eff_vis[i, cy0:cy1, cx0:cx1]
            vis_j_crop = eff_vis[j, cy0:cy1, cx0:cx1]
            ov_crop = full_masks[i, cy0:cy1, cx0:cx1] & full_masks[j, cy0:cy1, cx0:cx1]

            if not (vis_i_crop.any() and vis_j_crop.any()):
                occluded_list.append((i, j))
                continue

            dil_i = ndimage.binary_dilation(vis_i_crop, structure=struct_disk, iterations=contact_radius)
            dil_j = ndimage.binary_dilation(vis_j_crop, structure=struct_disk, iterations=contact_radius)
            dil_ov = ndimage.binary_dilation(ov_crop, structure=struct_disk, iterations=contact_radius)

            # Local occlusion contact zone on both sides of the boundary
            contact_zone = (dil_i & dil_j & dil_ov) & valid_mask[cy0:cy1, cx0:cx1]
            side_i = vis_i_crop & dil_j & dil_ov
            side_j = vis_j_crop & dil_i & dil_ov

            contact_px = int((side_i | side_j).sum())
            if not (side_i.any() and side_j.any()):
                occluded_list.append((i, j))
                continue

            # Check local RGB contrast across the occlusion boundary
            rgb_crop = rgb[cy0:cy1, cx0:cx1].astype(np.float32)
            mean_rgb_i = rgb_crop[side_i].mean(axis=0)
            mean_rgb_j = rgb_crop[side_j].mean(axis=0)
            color_diff = float(np.linalg.norm(mean_rgb_i - mean_rgb_j))

            if color_diff < min_color_diff_l2:
                ambiguous_list.append((i, j))
                continue

            # Valid observable training edge!
            observable_list.append((i, j))
            boundary_mask[cy0:cy1, cx0:cx1] |= contact_zone

            # Edge importance weight: boost small regions and strong contact boundaries
            min_area = float(min(visible_areas[i], visible_areas[j]))
            small_region_boost = float(np.clip(64.0 / np.sqrt(max(min_area, 4.0)), 1.0, 4.0))
            contact_boost = float(np.clip(np.log1p(contact_px) / 3.0, 0.5, 2.0))
            observable_weights.append(small_region_boost * contact_boost)

            # Sample interior boundary pixel pairs (p_i in side_i, p_j in side_j)
            yi_pts, xi_pts = np.nonzero(side_i)
            yj_pts, xj_pts = np.nonzero(side_j)
            num_sample = min(max_pairs_per_edge, yi_pts.size, yj_pts.size)
            if num_sample > 0:
                idx_i = rng.choice(yi_pts.size, size=num_sample, replace=False)
                idx_j = rng.choice(yj_pts.size, size=num_sample, replace=False)
                for k_s in range(num_sample):
                    boundary_pairs_list.append((
                        i,
                        j,
                        int(cy0 + yi_pts[idx_i[k_s]]),
                        int(cx0 + xi_pts[idx_i[k_s]]),
                        int(cy0 + yj_pts[idx_j[k_s]]),
                        int(cx0 + xj_pts[idx_j[k_s]]),
                    ))

    structural_edges = (
        np.array(structural_list, dtype=np.int32)
        if structural_list
        else np.zeros((0, 2), dtype=np.int32)
    )
    observable_edges = (
        np.array(observable_list, dtype=np.int32)
        if observable_list
        else np.zeros((0, 2), dtype=np.int32)
    )
    observable_edge_weights = (
        np.array(observable_weights, dtype=np.float32)
        if observable_weights
        else np.zeros((0,), dtype=np.float32)
    )
    ambiguous_edges = (
        np.array(ambiguous_list, dtype=np.int32)
        if ambiguous_list
        else np.zeros((0, 2), dtype=np.int32)
    )
    occluded_edges = (
        np.array(occluded_list, dtype=np.int32)
        if occluded_list
        else np.zeros((0, 2), dtype=np.int32)
    )

    if len(boundary_pairs_list) > max_total_pairs:
        chosen = rng.choice(len(boundary_pairs_list), size=max_total_pairs, replace=False)
        boundary_pairs_list = [boundary_pairs_list[c] for c in chosen]
    boundary_pairs = (
        np.array(boundary_pairs_list, dtype=np.int32)
        if boundary_pairs_list
        else np.zeros((0, 6), dtype=np.int32)
    )

    dag_levels = compute_longest_path_levels(K, structural_edges)
    dense_dag_target = np.zeros((H, W), dtype=np.float32)
    fg_mask = valid_mask & (owner_id >= 0) & (owner_id < K)
    if fg_mask.any() and K > 0:
        dense_dag_target[fg_mask] = dag_levels[owner_id[fg_mask]]

    # Valid top layers to peel next: visible operations with out-degree 0 in active visible occlusions
    valid_top_layers = np.array(
        [op for op in visible_op_ids if vis_out_degree[op] == 0],
        dtype=np.int32,
    )

    edge_coverage_ratio = (
        float(observable_edges.shape[0]) / float(structural_edges.shape[0])
        if structural_edges.shape[0] > 0
        else 1.0
    )

    return OrderGraphResult(
        num_ops=K,
        structural_edges=structural_edges,
        observable_edges=observable_edges,
        observable_edge_weights=observable_edge_weights,
        ambiguous_edges=ambiguous_edges,
        occluded_edges=occluded_edges,
        boundary_mask=boundary_mask,
        boundary_pairs=boundary_pairs,
        dag_levels=dag_levels,
        dense_dag_target=dense_dag_target,
        visible_op_ids=visible_op_ids,
        valid_top_layers=valid_top_layers,
        visible_areas=visible_areas,
        edge_coverage_ratio=edge_coverage_ratio,
    )


def recompute_graph_for_crop(
    full_masks: np.ndarray,
    visible_masks: np.ndarray,
    owner_id: np.ndarray,
    valid_mask: np.ndarray,
    rgb: np.ndarray,
    crop_box: Tuple[int, int, int, int],
    **kwargs,
) -> OrderGraphResult:
    """
    Slice all spatial masks/renders to `crop_box = (y0, y1, x0, x1)` and
    recompute visibility, observable edge eligibility, and valid top layers
    strictly from the cropped evidence.
    """
    y0, y1, x0, x1 = crop_box
    return build_order_graph(
        full_masks=full_masks[:, y0:y1, x0:x1],
        visible_masks=visible_masks[:, y0:y1, x0:x1],
        owner_id=owner_id[y0:y1, x0:x1],
        valid_mask=valid_mask[y0:y1, x0:x1],
        rgb=rgb[y0:y1, x0:x1],
        **kwargs,
    )
