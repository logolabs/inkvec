#!/usr/bin/env python3
"""
High-MFU SVG Layer-Order Dataset & Synchronized Augmentations (`svg_order_dataset.py`)
======================================================================================
Loads pre-rendered `.pt` shards (built by `cache_teacher.py`) or in-memory sample
lists, applies synchronized geometric and photometric augmentations (including
crop-aware visibility & edge re-eligibility), and collates fixed-shape tensors
for zero-recompilation GPU training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import Dataset

from build_order_graph import recompute_graph_for_crop
from render_labels import resize_owner_id_nearest


def unpack_1d_bool(packed: torch.Tensor, H: int, W: int) -> np.ndarray:
    hw = H * W
    arr = np.unpackbits(packed.numpy())[:hw]
    return arr.reshape(H, W).astype(bool)


def unpack_2d_bool(packed: torch.Tensor, K: int, H: int, W: int) -> np.ndarray:
    hw = H * W
    arr = np.unpackbits(packed.numpy(), axis=1)[:, :hw]
    return arr.reshape(K, H, W).astype(bool)


def apply_photometric_augmentations(
    rgb_float: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Mild RGB augmentations (brightness/contrast jitter, Gaussian blur, mild
    compression/quantization noise) while keeping clean geometry labels.
    `rgb_float` has shape (H, W, 3) in [0.0, 1.0].
    """
    out = rgb_float.copy()

    # 1. Mild brightness & contrast jitter
    if rng.random() < 0.5:
        alpha = float(rng.uniform(0.90, 1.10))
        beta = float(rng.uniform(-0.04, 0.04))
        out = np.clip(out * alpha + beta, 0.0, 1.0)

    # 2. Mild Gaussian blur
    if rng.random() < 0.20:
        sigma = float(rng.uniform(0.3, 0.8))
        out = ndimage.gaussian_filter(out, sigma=(sigma, sigma, 0.0))

    # 3. Mild resampling / quantization noise
    if rng.random() < 0.30:
        noise_std = float(rng.uniform(0.003, 0.015))
        out = np.clip(out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32), 0.0, 1.0)

    return out.astype(np.float32)


def transform_boundary_pairs(
    pairs: np.ndarray,
    H: int,
    W: int,
    hflip: bool,
    vflip: bool,
    rot_k: int,
) -> np.ndarray:
    """
    Transform boundary pixel coordinates `[i, j, yi, xi, yj, xj]` under
    horizontal flip, vertical flip, and `np.rot90(..., k=rot_k)`.
    """
    if pairs.shape[0] == 0:
        return pairs
    out = pairs.copy()
    yi = out[:, 2].copy()
    xi = out[:, 3].copy()
    yj = out[:, 4].copy()
    xj = out[:, 5].copy()

    if hflip:
        xi = (W - 1) - xi
        xj = (W - 1) - xj
    if vflip:
        yi = (H - 1) - yi
        yj = (H - 1) - yj

    # np.rot90 rotates counter-clockwise by k * 90 degrees
    for _ in range(rot_k % 4):
        yi_new = (W - 1) - xi
        xi_new = yi
        yj_new = (W - 1) - xj
        xj_new = yj
        yi, xi, yj, xj = yi_new, xi_new, yj_new, xj_new
        H, W = W, H

    out[:, 2] = np.clip(yi, 0, H - 1)
    out[:, 3] = np.clip(xi, 0, W - 1)
    out[:, 4] = np.clip(yj, 0, H - 1)
    out[:, 5] = np.clip(xj, 0, W - 1)
    return out


class SVGOrderDataset(Dataset):
    """
    PyTorch Dataset for SVG compositing order prediction and teacher distillation.
    Loads pre-built `.pt` shards into memory for high-MFU training on GH200 GPUs.
    """

    def __init__(
        self,
        shard_dir_or_samples: str | Path | Sequence[Dict[str, Any]],
        split: str = "train",
        augment: bool = False,
        crop_prob: float = 0.10,
        max_samples: Optional[int] = None,
        include_peeled: bool = True,
        max_ops: int = 64,
        max_edges: int = 256,
        max_pairs: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.split = split
        self.augment = augment
        self.crop_prob = crop_prob if augment else 0.0
        self.max_ops = max_ops
        self.max_edges = max_edges
        self.max_pairs = max_pairs
        self.seed = seed

        self.samples: List[Dict[str, Any]] = []
        if isinstance(shard_dir_or_samples, (str, Path)):
            base = Path(shard_dir_or_samples)
            if (base / "zero_disk_vello.json").is_file():
                from vello_zerodisk import build_zero_disk_vello_samples

                self.samples = build_zero_disk_vello_samples(
                    base / "zero_disk_vello.json",
                    split=split,
                    include_peeled=include_peeled,
                    max_samples=max_samples,
                    max_ops=max_ops,
                )
            else:
                split_dir = base / split if (base / split).is_dir() else base
                shard_files = sorted(split_dir.glob("shard_*.pt"))
                for sf in shard_files:
                    payload = torch.load(sf, map_location="cpu", weights_only=False)
                    for item in payload.get("samples", []):
                        if not include_peeled and item.get("is_peeled", False):
                            continue
                        self.samples.append(item)
                        if max_samples is not None and len(self.samples) >= max_samples:
                            break
                    if max_samples is not None and len(self.samples) >= max_samples:
                        break
        else:
            for item in shard_dir_or_samples:
                if not include_peeled and item.get("is_peeled", False):
                    continue
                self.samples.append(item)
                if max_samples is not None and len(self.samples) >= max_samples:
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        H = int(item["H"])
        W = int(item["W"])
        K = min(int(item["num_ops"]), self.max_ops)

        rgb = item["rgb"].numpy().astype(np.uint8)  # (H, W, 3)
        owner_id = item["owner_id"].numpy().astype(np.int32)  # (H, W)
        valid_mask = (
            item["valid_mask_bool"].numpy()
            if "valid_mask_bool" in item
            else unpack_1d_bool(item["valid_mask_packed"], H, W)
        )
        boundary_mask = (
            item["boundary_mask_bool"].numpy()
            if "boundary_mask_bool" in item
            else unpack_1d_bool(item["boundary_mask_packed"], H, W)
        )

        obs_edges = item["observable_edges"].numpy().astype(np.int32)
        obs_weights = item["observable_edge_weights"].numpy().astype(np.float32)
        struct_edges = item["structural_edges"].numpy().astype(np.int32)
        amb_edges = item["ambiguous_edges"].numpy().astype(np.int32)
        boundary_pairs = item["boundary_pairs"].numpy().astype(np.int32)
        dag_levels = item["dag_levels"].numpy().astype(np.float32)
        valid_top_layers = item["valid_top_layers"].numpy().astype(np.int32)
        visible_op_ids = item["visible_op_ids"].numpy().astype(np.int32)

        has_teacher = "teacher_score" in item and item["teacher_score"] is not None
        if has_teacher:
            teacher_score = item["teacher_score"].numpy().astype(np.float32)
            teacher_valid = unpack_1d_bool(item["teacher_valid_packed"], H, W)
            teacher_conflict_free = unpack_1d_bool(item["teacher_conflict_free_packed"], H, W)
        else:
            teacher_score = np.zeros((H, W), dtype=np.float32)
            teacher_valid = np.zeros((H, W), dtype=bool)
            teacher_conflict_free = np.zeros((H, W), dtype=bool)

        rng = np.random.default_rng(self.seed + idx * 9973 + np.random.randint(0, 100000))

        # Optional crop augmentation: recompute visibility and edge eligibility on crop!
        if (
            self.augment
            and self.crop_prob > 0.0
            and "full_masks_packed" in item
            and item["full_masks_packed"].numel() > 0
            and rng.random() < self.crop_prob
        ):
            full_masks = unpack_2d_bool(item["full_masks_packed"], int(item["num_ops"]), H, W)[:K]
            visible_masks = unpack_2d_bool(item["visible_masks_packed"], int(item["num_ops"]), H, W)[:K]
            scale = float(rng.uniform(0.75, 0.92))
            ch = max(64, int(round(H * scale)))
            cw = max(64, int(round(W * scale)))
            y0 = int(rng.integers(0, max(1, H - ch + 1)))
            x0 = int(rng.integers(0, max(1, W - cw + 1)))
            y1, x1 = y0 + ch, x0 + cw

            crop_graph = recompute_graph_for_crop(
                full_masks=full_masks,
                visible_masks=visible_masks,
                owner_id=owner_id,
                valid_mask=valid_mask,
                rgb=rgb,
                crop_box=(y0, y1, x0, x1),
                rng_seed=int(rng.integers(0, 100000)),
            )
            if crop_graph.observable_edges.shape[0] > 0:
                # Resize cropped RGB bilinearly and integer owner_id via nearest-neighbor + boundary mask
                rgb_crop_t = (
                    torch.from_numpy(rgb[y0:y1, x0:x1])
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .float()
                )
                rgb = (
                    F.interpolate(rgb_crop_t, size=(H, W), mode="bilinear", align_corners=False)[0]
                    .permute(1, 2, 0)
                    .clamp(0, 255)
                    .byte()
                    .numpy()
                )
                owner_id, valid_mask = resize_owner_id_nearest(
                    owner_id[y0:y1, x0:x1],
                    valid_mask[y0:y1, x0:x1],
                    (H, W),
                )
                boundary_crop, _ = resize_owner_id_nearest(
                    crop_graph.boundary_mask.astype(np.int32),
                    np.ones((ch, cw), dtype=bool),
                    (H, W),
                )
                boundary_mask = (boundary_crop > 0) & valid_mask

                if has_teacher:
                    ts_t = torch.from_numpy(teacher_score[y0:y1, x0:x1])[None, None].float()
                    teacher_score = (
                        F.interpolate(ts_t, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
                        .numpy()
                    )
                    tv_crop, _ = resize_owner_id_nearest(
                        teacher_valid[y0:y1, x0:x1].astype(np.int32),
                        valid_mask[y0:y1, x0:x1],
                        (H, W),
                    )
                    tcf_crop, _ = resize_owner_id_nearest(
                        teacher_conflict_free[y0:y1, x0:x1].astype(np.int32),
                        valid_mask[y0:y1, x0:x1],
                        (H, W),
                    )
                    teacher_valid = (tv_crop > 0) & valid_mask & (~boundary_mask)
                    teacher_conflict_free = (tcf_crop > 0) & teacher_valid

                obs_edges = crop_graph.observable_edges
                obs_weights = crop_graph.observable_edge_weights
                struct_edges = crop_graph.structural_edges
                amb_edges = crop_graph.ambiguous_edges
                valid_top_layers = crop_graph.valid_top_layers
                visible_op_ids = crop_graph.visible_op_ids
                dag_levels = crop_graph.dag_levels
                # Rescale boundary pair coordinates to (H, W)
                bp = crop_graph.boundary_pairs.copy()
                if bp.shape[0] > 0:
                    bp[:, 2] = np.clip((bp[:, 2].astype(np.float32) * H / ch).astype(np.int32), 0, H - 1)
                    bp[:, 3] = np.clip((bp[:, 3].astype(np.float32) * W / cw).astype(np.int32), 0, W - 1)
                    bp[:, 4] = np.clip((bp[:, 4].astype(np.float32) * H / ch).astype(np.int32), 0, H - 1)
                    bp[:, 5] = np.clip((bp[:, 5].astype(np.float32) * W / cw).astype(np.int32), 0, W - 1)
                boundary_pairs = bp

        # Synchronized flips and 90-degree rotations
        if self.augment:
            hflip = bool(rng.random() < 0.5)
            vflip = bool(rng.random() < 0.25)
            rot_k = int(rng.integers(0, 4)) if (H == W and rng.random() < 0.5) else 0

            if hflip:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                owner_id = np.ascontiguousarray(owner_id[:, ::-1])
                valid_mask = np.ascontiguousarray(valid_mask[:, ::-1])
                boundary_mask = np.ascontiguousarray(boundary_mask[:, ::-1])
                teacher_score = np.ascontiguousarray(teacher_score[:, ::-1])
                teacher_valid = np.ascontiguousarray(teacher_valid[:, ::-1])
                teacher_conflict_free = np.ascontiguousarray(teacher_conflict_free[:, ::-1])

            if vflip:
                rgb = np.ascontiguousarray(rgb[::-1, :, :])
                owner_id = np.ascontiguousarray(owner_id[::-1, :])
                valid_mask = np.ascontiguousarray(valid_mask[::-1, :])
                boundary_mask = np.ascontiguousarray(boundary_mask[::-1, :])
                teacher_score = np.ascontiguousarray(teacher_score[::-1, :])
                teacher_valid = np.ascontiguousarray(teacher_valid[::-1, :])
                teacher_conflict_free = np.ascontiguousarray(teacher_conflict_free[::-1, :])

            if rot_k > 0:
                rgb = np.ascontiguousarray(np.rot90(rgb, k=rot_k, axes=(0, 1)))
                owner_id = np.ascontiguousarray(np.rot90(owner_id, k=rot_k, axes=(0, 1)))
                valid_mask = np.ascontiguousarray(np.rot90(valid_mask, k=rot_k, axes=(0, 1)))
                boundary_mask = np.ascontiguousarray(np.rot90(boundary_mask, k=rot_k, axes=(0, 1)))
                teacher_score = np.ascontiguousarray(np.rot90(teacher_score, k=rot_k, axes=(0, 1)))
                teacher_valid = np.ascontiguousarray(np.rot90(teacher_valid, k=rot_k, axes=(0, 1)))
                teacher_conflict_free = np.ascontiguousarray(
                    np.rot90(teacher_conflict_free, k=rot_k, axes=(0, 1))
                )

            boundary_pairs = transform_boundary_pairs(
                boundary_pairs, H, W, hflip=hflip, vflip=vflip, rot_k=rot_k
            )

        rgb_float = rgb.astype(np.float32) / 255.0
        if self.augment:
            rgb_float = apply_photometric_augmentations(rgb_float, rng)

        # Clamp op indices to [0, max_ops - 1]
        owner_id_clamped = np.where((owner_id >= 0) & (owner_id < self.max_ops), owner_id, -1)

        # Pad observable_edges to (max_edges, 2)
        pad_edges = np.full((self.max_edges, 2), -1, dtype=np.int64)
        pad_edge_valid = np.zeros((self.max_edges,), dtype=bool)
        pad_edge_weights = np.zeros((self.max_edges,), dtype=np.float32)
        if obs_edges.shape[0] > 0:
            valid_e = (obs_edges[:, 0] < self.max_ops) & (obs_edges[:, 1] < self.max_ops)
            obs_e = obs_edges[valid_e]
            obs_w = obs_weights[valid_e] if obs_weights.shape[0] == obs_edges.shape[0] else np.ones((obs_e.shape[0],), dtype=np.float32)
            n_e = min(obs_e.shape[0], self.max_edges)
            if n_e > 0:
                pad_edges[:n_e] = obs_e[:n_e]
                pad_edge_valid[:n_e] = True
                pad_edge_weights[:n_e] = obs_w[:n_e]

        # Pad boundary_pairs to (max_pairs, 6)
        pad_pairs = np.zeros((self.max_pairs, 6), dtype=np.int64)
        pad_pair_valid = np.zeros((self.max_pairs,), dtype=bool)
        if boundary_pairs.shape[0] > 0:
            valid_p = (boundary_pairs[:, 0] < self.max_ops) & (boundary_pairs[:, 1] < self.max_ops)
            bp = boundary_pairs[valid_p]
            n_p = min(bp.shape[0], self.max_pairs)
            if n_p > 0:
                pad_pairs[:n_p] = bp[:n_p]
                pad_pair_valid[:n_p] = True

        # Pad dag_levels to (max_ops,)
        pad_dag = np.zeros((self.max_ops,), dtype=np.float32)
        if dag_levels.shape[0] > 0:
            n_d = min(dag_levels.shape[0], self.max_ops)
            pad_dag[:n_d] = dag_levels[:n_d]

        return {
            "source_id": item["source_id"],
            "family_id": item["family_id"],
            "domain": item.get("domain", "unknown"),
            "is_peeled": bool(item.get("is_peeled", False)),
            "peel_depth": int(item.get("peel_depth", 0)),
            "num_ops": K,
            "rgb": torch.from_numpy(rgb_float).permute(2, 0, 1).contiguous(),  # (3, H, W)
            "owner_id": torch.from_numpy(owner_id_clamped.astype(np.int64)),   # (H, W)
            "valid_mask": torch.from_numpy(valid_mask),                        # (H, W) bool
            "boundary_mask": torch.from_numpy(boundary_mask),                  # (H, W) bool
            "observable_edges": torch.from_numpy(pad_edges),                   # (max_edges, 2)
            "edge_valid": torch.from_numpy(pad_edge_valid),                    # (max_edges,)
            "edge_weights": torch.from_numpy(pad_edge_weights),                # (max_edges,)
            "boundary_pairs": torch.from_numpy(pad_pairs),                     # (max_pairs, 6)
            "pair_valid": torch.from_numpy(pad_pair_valid),                    # (max_pairs,)
            "dag_levels": torch.from_numpy(pad_dag),                           # (max_ops,)
            "teacher_score": torch.from_numpy(teacher_score.astype(np.float32)),
            "teacher_valid": torch.from_numpy(teacher_valid),
            "teacher_conflict_free": torch.from_numpy(teacher_conflict_free),
            # Retain variable-length evaluation arrays in metadata dict
            "eval_meta": {
                "source_id": item["source_id"],
                "family_id": item["family_id"],
                "domain": item.get("domain", "unknown"),
                "is_peeled": bool(item.get("is_peeled", False)),
                "peel_depth": int(item.get("peel_depth", 0)),
                "num_ops": K,
                "structural_edges": struct_edges,
                "observable_edges": obs_edges,
                "ambiguous_edges": amb_edges,
                "valid_top_layers": valid_top_layers,
                "visible_op_ids": visible_op_ids,
                "edge_coverage_ratio": float(item.get("edge_coverage_ratio", 1.0)),
            },
        }


def collate_order_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate a list of dataset dicts into fixed-shape batch tensors plus an `eval_meta` list.
    """
    tensor_keys = [
        "rgb",
        "owner_id",
        "valid_mask",
        "boundary_mask",
        "observable_edges",
        "edge_valid",
        "edge_weights",
        "boundary_pairs",
        "pair_valid",
        "dag_levels",
        "teacher_score",
        "teacher_valid",
        "teacher_conflict_free",
    ]
    out: Dict[str, Any] = {}
    for k in tensor_keys:
        out[k] = torch.stack([b[k] for b in batch], dim=0)

    out["num_ops"] = torch.tensor([b["num_ops"] for b in batch], dtype=torch.int64)
    out["eval_meta"] = [b["eval_meta"] for b in batch]
    return out
