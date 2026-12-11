#!/usr/bin/env python3
"""
Offline Frozen Teacher Target Generator & Dataset Shard Builder (`cache_teacher.py`)
====================================================================================
Implements Section 5 of the Engineering Handoff:
1. Loads the official Illustrator's Depth checkpoint (`id_model.ckpt`) into a
   frozen pure-PyTorch `DepthPro` wrapper (`input_size=1536`, `mean=[0.5]*3`,
   `std=[0.5]*3`) without requiring `pytorch_lightning` or `lpips`.
2. Validates spatial alignment and establishes the score sign convention once on
   hand-constructed two-shape SVGs so `larger = visually above`.
3. Computes numeric float32 `teacher_score` maps, excludes boundary discontinuities
   in `teacher_valid`, and computes `teacher_conflict_free_mask` by checking
   pooled teacher scores against trusted SVG `observable_edges`.
4. Measures teacher-vs-SVG edge agreement and horizontal flip consistency on a
   validation subset.
5. Supports building pre-rendered training/validation/test `.pt` shards both
   WITH teacher targets (for Research Distillation Runs B/C/D) and WITHOUT
   teacher targets (for the strictly separated Teacher-Free Route Run A).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_order_graph import OrderGraphResult, build_order_graph
from render_labels import RenderConfig, RenderedRecord, render_svg_labels


@dataclass
class TeacherMetadata:
    repo_revision: str
    submodule_revision: str
    checkpoint_path: str
    checkpoint_sha256: str
    input_size: int
    norm_mean: Tuple[float, float, float]
    norm_std: Tuple[float, float, float]
    raw_formula: str
    sign_multiplier: float
    sign_convention: str  # Always "larger_is_above" after applying sign_multiplier
    two_shape_alignment_passed: bool
    two_shape_margin: float


def compute_file_sha256(path: Path, max_bytes: Optional[int] = None) -> str:
    h = hashlib.sha256()
    read_bytes = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            if max_bytes is not None and read_bytes + len(chunk) > max_bytes:
                h.update(chunk[: max_bytes - read_bytes])
                break
            h.update(chunk)
            read_bytes += len(chunk)
    return h.hexdigest()


class FrozenIllustratorsDepthTeacher(nn.Module):
    """
    Pure-PyTorch wrapper around Illustrator's Depth (`DepthPro` architecture at 1536x1536).
    Loads `id_model.ckpt` directly without importing `pytorch_lightning` or `lpips`.
    """

    def __init__(
        self,
        illustrators_depth_root: str | Path,
        checkpoint_path: str | Path,
        device: str | torch.device = "cuda",
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(illustrators_depth_root)
        self.ckpt_path = Path(checkpoint_path)
        self.device_obj = torch.device(device)
        self.use_bf16 = use_bf16 and (self.device_obj.type == "cuda")
        self.input_size = 1536

        cand_paths = [
            self.root / "ml-depth-pro" / "src",
            self.root / "submodules" / "ml-depth-pro" / "src",
        ]
        for cp in cand_paths:
            if cp.is_dir() and str(cp) not in sys.path:
                sys.path.insert(0, str(cp))

        if "pillow_heif" not in sys.modules:
            import types
            _ph = types.ModuleType("pillow_heif")
            _ph.register_heif_opener = lambda *a, **kw: None  # type: ignore[attr-defined]
            sys.modules["pillow_heif"] = _ph

        from depth_pro.depth_pro import (
            DEFAULT_MONODEPTH_CONFIG_DICT,
            DepthPro,
            DepthProEncoder,
            MultiresConvDecoder,
            create_backbone_model,
        )

        config = DEFAULT_MONODEPTH_CONFIG_DICT
        patch_encoder, patch_encoder_config = create_backbone_model(
            preset=config.patch_encoder_preset
        )
        image_encoder, _ = create_backbone_model(
            preset=config.image_encoder_preset
        )

        dims_encoder = patch_encoder_config.encoder_feature_dims
        hook_block_ids = patch_encoder_config.encoder_feature_layer_ids
        encoder = DepthProEncoder(
            dims_encoder=dims_encoder,
            patch_encoder=patch_encoder,
            image_encoder=image_encoder,
            hook_block_ids=hook_block_ids,
            decoder_features=config.decoder_features,
        )
        decoder = MultiresConvDecoder(
            dims_encoder=[config.decoder_features] + list(encoder.dims_encoder),
            dim_decoder=config.decoder_features,
        )
        model = DepthPro(
            encoder=encoder,
            decoder=decoder,
            last_dims=(32, 1),
            use_fov_head=False,
            fov_encoder=None,
        )

        # Load state_dict from Lightning checkpoint
        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        cleaned_sd = {}
        for k, v in state_dict.items():
            clean_k = k[len("model."):] if k.startswith("model.") else k
            if not clean_k.startswith("fov."):
                cleaned_sd[clean_k] = v

        missing, unexpected = model.load_state_dict(cleaned_sd, strict=False)
        missing_non_fov = [m for m in missing if not m.startswith("fov.")]
        if len(missing_non_fov) > 0:
            raise RuntimeError(f"Missing keys when loading Illustrator's Depth teacher: {missing_non_fov[:10]}")

        self.model = model.to(self.device_obj).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # Default sign multiplier (+1.0 because -1.0 / clamp(inv_depth) makes larger = closer/above)
        # Confirmed/calibrated by `verify_teacher_alignment_and_sign`.
        self.sign_multiplier: float = 1.0

    @torch.no_grad()
    def forward_raw(self, rgb_uint8_or_float: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        """
        Run teacher inference on RGB tensor of shape (B, 3, H, W) in [0, 1] or [0, 255].
        Returns numeric float32 score map of shape (B, H_out, W_out) with sign_multiplier applied.
        """
        x = rgb_uint8_or_float.to(self.device_obj, dtype=torch.float32)
        if x.max() > 1.5:
            x = x / 255.0

        # Illustrator's Depth preprocessing: resize to 1536x1536, normalize with mean=0.5, std=0.5
        if x.shape[-2:] != (self.input_size, self.input_size):
            x_1536 = F.interpolate(
                x,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
            )
        else:
            x_1536 = x

        x_norm = (x_1536 - 0.5) / 0.5

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            encodings = self.model.encoder(x_norm)
            features, _ = self.model.decoder(encodings)
            canonical_inverse_depth = self.model.head(features)
            # Illustrator's Depth official formula (`src/model/illustrators_depth_model.py` line 55):
            # pred_depth = -1.0 / torch.clamp(inverse_depth, min=1e-4, max=1e4)
            inv_clamped = torch.clamp(canonical_inverse_depth.float(), min=1e-4, max=1e4)
            raw_score = -1.0 / inv_clamped  # (B, 1, 1536, 1536)

        if raw_score.shape[-2:] != target_hw:
            raw_score = F.interpolate(
                raw_score,
                size=target_hw,
                mode="bilinear",
                align_corners=False,
            )
        score = (self.sign_multiplier * raw_score[:, 0]).float()
        return score


def build_two_shape_calibration_svgs() -> List[str]:
    """
    Construct 3 canonical two-shape overlapping SVGs where op 0 is behind op 1.
    Used to verify teacher spatial alignment and calibrate score direction (`larger = above`).
    """
    return [
        # Case 1: Large blue rectangle (op 0, bottom) occluded in the center by a red circle (op 1, top)
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 384" width="384" height="384">
            <rect x="48" y="64" width="288" height="256" rx="16" fill="#1d4ed8"/>
            <circle cx="192" cy="192" r="88" fill="#dc2626"/>
        </svg>""",
        # Case 2: Left green circle (op 0, bottom) overlapped on the right by an orange square (op 1, top)
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 384" width="384" height="384">
            <circle cx="148" cy="192" r="96" fill="#15803d"/>
            <rect x="160" y="108" width="168" height="168" fill="#ea580c"/>
        </svg>""",
        # Case 3: Dark purple rounded panel (op 0, bottom) crossed by a bright yellow diagonal bar (op 1, top)
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 384 384" width="384" height="384">
            <rect x="64" y="64" width="256" height="256" rx="28" fill="#4c1d95"/>
            <polygon points="44,140 340,180 340,244 44,204" fill="#facc15"/>
        </svg>""",
    ]


def verify_teacher_alignment_and_sign(
    predict_fn: Callable[[torch.Tensor, Tuple[int, int]], torch.Tensor],
    target_size: int = 384,
) -> Tuple[float, bool, float]:
    """
    Validate input/output alignment and establish sign direction (`sign_multiplier` in {+1.0, -1.0})
    on hand-constructed two-shape SVGs so that `sign_multiplier * teacher_output` has
    `score(top_shape) > score(bottom_shape)`.

    Returns:
      `(sign_multiplier, alignment_passed, mean_normalized_margin)`
    """
    svgs = build_two_shape_calibration_svgs()
    cfg = RenderConfig(target_size=target_size, supersample=2, bg_mode="white")

    raw_diffs: List[float] = []
    boundary_aligned_count = 0

    for idx, svg_str in enumerate(svgs):
        rec = render_svg_labels(
            svg_text=svg_str,
            source_id=f"calib_{idx}",
            family_id=f"calib_{idx}",
            split="val",
            render_seed=idx,
            config=cfg,
        )
        assert rec is not None and rec.num_ops == 2
        rgb_t = torch.from_numpy(rec.rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        raw_pred = predict_fn(rgb_t, (target_size, target_size))[0].detach().cpu().numpy()

        vis0 = rec.visible_masks[0] & rec.valid_mask
        vis1 = rec.visible_masks[1] & rec.valid_mask
        assert vis0.sum() > 50 and vis1.sum() > 50

        # Normalize raw_pred over valid foreground for scale-free margin measurement
        fg = rec.valid_mask & (rec.owner_id >= 0)
        fg_vals = raw_pred[fg]
        std = float(np.std(fg_vals)) + 1e-6
        norm_pred = (raw_pred - float(np.mean(fg_vals))) / std

        mean0 = float(norm_pred[vis0].mean())
        mean1 = float(norm_pred[vis1].mean())
        raw_diffs.append(mean1 - mean0)

        # Verify spatial alignment: gradient magnitude inside the true occlusion boundary
        # should exceed gradient magnitude in the interior of the shapes
        gy, gx = np.gradient(norm_pred)
        grad_mag = np.hypot(gy, gx)
        graph = build_order_graph(
            rec.full_masks, rec.visible_masks, rec.owner_id, rec.valid_mask, rec.rgb
        )
        b_mask = graph.boundary_mask
        interior_mask = fg & (~b_mask)
        if b_mask.any() and interior_mask.any():
            if float(grad_mag[b_mask].mean()) > float(grad_mag[interior_mask].mean()):
                boundary_aligned_count += 1

    mean_diff = float(np.mean(raw_diffs))
    sign_multiplier = 1.0 if mean_diff >= 0.0 else -1.0
    calibrated_diffs = [sign_multiplier * d for d in raw_diffs]
    all_positive = all(d > 0.05 for d in calibrated_diffs)
    alignment_passed = all_positive and (boundary_aligned_count >= 2)
    return sign_multiplier, alignment_passed, float(np.mean(calibrated_diffs))


def process_teacher_map_and_conflict_gate(
    teacher_score: np.ndarray,
    visible_masks: np.ndarray,
    owner_id: np.ndarray,
    valid_mask: np.ndarray,
    boundary_mask: np.ndarray,
    observable_edges: np.ndarray,
    discontinuity_quantile: float = 0.98,
    conflict_margin: float = 0.0,
) -> Dict[str, Any]:
    """
    Given a raw 2D `teacher_score` map (already oriented so larger = above):
    1. Builds `teacher_valid`: valid foreground pixels excluding the occlusion
       `boundary_mask` and sharp teacher discontinuity pixels.
    2. Normalizes `teacher_score` over `teacher_valid` to zero-mean, unit-std.
    3. Pools per-operation teacher scores over `visible_masks[k] & teacher_valid`
       and checks agreement against trusted SVG `observable_edges` (i -> j).
    4. Builds `teacher_conflict_free_mask`: zeroes out `teacher_valid` on regions
       participating in an edge where the teacher contradicts the SVG order
       (`t_j - t_i < -conflict_margin`).
    """
    K, H, W = visible_masks.shape
    fg_mask = valid_mask & (owner_id >= 0) & (~boundary_mask)

    # Exclude sharp teacher spatial discontinuities near edges
    gy, gx = np.gradient(teacher_score.astype(np.float32))
    grad_mag = np.hypot(gy, gx)
    if fg_mask.sum() > 32:
        thresh = float(np.quantile(grad_mag[fg_mask], discontinuity_quantile))
        smooth_mask = grad_mag <= max(thresh, 1e-4)
    else:
        smooth_mask = np.ones((H, W), dtype=bool)

    teacher_valid = fg_mask & smooth_mask
    if teacher_valid.sum() < 16:
        teacher_valid = valid_mask & (owner_id >= 0)

    # Foreground normalization (mean 0, unit std over teacher_valid)
    t_norm = np.zeros((H, W), dtype=np.float32)
    if teacher_valid.sum() >= 4:
        vals = teacher_score[teacher_valid].astype(np.float32)
        mu = float(vals.mean())
        sigma = float(vals.std())
        t_norm = ((teacher_score.astype(np.float32) - mu) / max(sigma, 1e-4)).astype(np.float32)

    # Pool per-operation teacher scores
    op_scores = np.zeros((K,), dtype=np.float32)
    op_has_score = np.zeros((K,), dtype=bool)
    for k in range(K):
        m = visible_masks[k] & teacher_valid
        if m.sum() < 2:
            m = visible_masks[k] & valid_mask
        if m.sum() >= 1:
            op_scores[k] = float(t_norm[m].mean())
            op_has_score[k] = True

    # Check agreement with trusted SVG observable edges (i -> j means j is above i)
    conflicting_ops = np.zeros((K,), dtype=bool)
    num_checked = 0
    num_agreed = 0
    for e_idx in range(observable_edges.shape[0]):
        i = int(observable_edges[e_idx, 0])
        j = int(observable_edges[e_idx, 1])
        if op_has_score[i] and op_has_score[j]:
            num_checked += 1
            diff = float(op_scores[j] - op_scores[i])
            if diff > 0.0:
                num_agreed += 1
            if diff < -conflict_margin:
                conflicting_ops[i] = True
                conflicting_ops[j] = True

    agreement_rate = float(num_agreed) / float(num_checked) if num_checked > 0 else 1.0

    # Conflict-free pixel mask for gated teacher distillation
    conflict_pixel_mask = np.zeros((H, W), dtype=bool)
    for k in np.nonzero(conflicting_ops)[0]:
        conflict_pixel_mask |= visible_masks[k]

    teacher_conflict_free_mask = teacher_valid & (~conflict_pixel_mask)

    return {
        "teacher_score": t_norm,
        "teacher_valid": teacher_valid,
        "teacher_conflict_free_mask": teacher_conflict_free_mask,
        "teacher_op_scores": op_scores,
        "teacher_conflicting_ops": conflicting_ops,
        "teacher_edge_agreement_rate": agreement_rate,
        "teacher_num_edges_checked": num_checked,
        "teacher_num_edges_agreed": num_agreed,
    }


def _render_single_manifest_task(args_tuple: Tuple[Dict[str, Any], int, int, str, int]) -> Optional[Dict[str, Any]]:
    """
    Worker function for parallel CPU rendering of SVG records + overlap graphs.
    Packs binary masks with `np.packbits` to keep `.pt` shards compact and fast to load.
    """
    rec_meta, variant_idx, target_size, bg_mode, supersample = args_tuple
    svg_text = rec_meta.get("svg_text")
    if not svg_text and rec_meta.get("svg_path"):
        try:
            svg_text = Path(rec_meta["svg_path"]).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return None
    if not svg_text:
        return None

    seed = int(hashlib.sha256(f"{rec_meta['source_id']}_{variant_idx}".encode()).hexdigest()[:8], 16)
    cfg = RenderConfig(
        target_size=target_size,
        supersample=supersample,
        bg_mode=bg_mode,
        max_ops=64,
    )
    try:
        rendered = render_svg_labels(
            svg_text=svg_text,
            source_id=rec_meta["source_id"],
            family_id=rec_meta["family_id"],
            split=rec_meta["split"],
            render_seed=seed,
            config=cfg,
            peel_depth=int(rec_meta.get("peel_depth", 0)),
            peeled_op_indices=rec_meta.get("peeled_op_indices"),
        )
    except (Exception, MemoryError):
        return None
    if rendered is None:
        return None

    graph = build_order_graph(
        full_masks=rendered.full_masks,
        visible_masks=rendered.visible_masks,
        owner_id=rendered.owner_id,
        valid_mask=rendered.valid_mask,
        rgb=rendered.rgb,
        rng_seed=seed,
    )

    # Require at least 1 structural edge for non-trivial training examples
    if graph.structural_edges.shape[0] == 0:
        return None

    K, H, W = rendered.full_masks.shape
    return {
        "source_id": rendered.source_id,
        "family_id": rendered.family_id,
        "split": rendered.split,
        "domain": rec_meta.get("domain", "unknown"),
        "is_peeled": bool(rec_meta.get("is_peeled", False)),
        "peel_depth": int(rec_meta.get("peel_depth", 0)),
        "source_hash": rendered.source_hash,
        "renderer_version": rendered.renderer_version,
        "render_seed": rendered.render_seed,
        "num_ops": K,
        "H": H,
        "W": W,
        "rgb": torch.from_numpy(rendered.rgb),  # (H, W, 3) uint8
        "owner_id": torch.from_numpy(rendered.owner_id.astype(np.int16)),  # (H, W) int16
        "valid_mask_packed": torch.from_numpy(np.packbits(rendered.valid_mask)),
        "boundary_mask_packed": torch.from_numpy(np.packbits(graph.boundary_mask)),
        "full_masks_packed": torch.from_numpy(np.packbits(rendered.full_masks.reshape(K, -1), axis=1)),
        "visible_masks_packed": torch.from_numpy(np.packbits(rendered.visible_masks.reshape(K, -1), axis=1)),
        "structural_edges": torch.from_numpy(graph.structural_edges.astype(np.int16)),
        "observable_edges": torch.from_numpy(graph.observable_edges.astype(np.int16)),
        "observable_edge_weights": torch.from_numpy(graph.observable_edge_weights.astype(np.float32)),
        "ambiguous_edges": torch.from_numpy(graph.ambiguous_edges.astype(np.int16)),
        "occluded_edges": torch.from_numpy(graph.occluded_edges.astype(np.int16)),
        "boundary_pairs": torch.from_numpy(graph.boundary_pairs.astype(np.int16)),
        "dag_levels": torch.from_numpy(graph.dag_levels.astype(np.float32)),
        "valid_top_layers": torch.from_numpy(graph.valid_top_layers.astype(np.int16)),
        "visible_op_ids": torch.from_numpy(graph.visible_op_ids.astype(np.int16)),
        "visible_areas": torch.from_numpy(graph.visible_areas.astype(np.int32)),
        "edge_coverage_ratio": float(graph.edge_coverage_ratio),
    }


def unpack_sample_masks(sample: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Unpack `valid_mask`, `boundary_mask`, `full_masks`, `visible_masks` from a packed shard item.
    """
    K = int(sample["num_ops"])
    H = int(sample["H"])
    W = int(sample["W"])
    hw = H * W

    valid_mask = np.unpackbits(sample["valid_mask_packed"].numpy())[:hw].reshape(H, W).astype(bool)
    boundary_mask = np.unpackbits(sample["boundary_mask_packed"].numpy())[:hw].reshape(H, W).astype(bool)
    full_masks = np.unpackbits(sample["full_masks_packed"].numpy(), axis=1)[:, :hw].reshape(K, H, W).astype(bool)
    visible_masks = np.unpackbits(sample["visible_masks_packed"].numpy(), axis=1)[:, :hw].reshape(K, H, W).astype(bool)
    return valid_mask, boundary_mask, full_masks, visible_masks


def build_dataset_shards(
    manifest_path: Path,
    output_dir: Path,
    target_size: int = 384,
    supersample: int = 4,
    variants_per_train_svg: int = 2,
    shard_size: int = 256,
    num_workers: int = 16,
    with_teacher: bool = False,
    illustrators_depth_root: Optional[Path] = None,
    teacher_ckpt_path: Optional[Path] = None,
    teacher_batch_size: int = 8,
    max_records_per_split: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Render SVGs from `manifest_path`, build partial-order graphs, optionally run
    the frozen `Illustrator's Depth` teacher in BF16 batches, and save `.pt` shards
    per split (`train`, `val`, `test`).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    records_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sp = rec.get("split", "train")
            if sp in records_by_split:
                if max_records_per_split and sp in max_records_per_split:
                    if len(records_by_split[sp]) >= max_records_per_split[sp]:
                        continue
                records_by_split[sp].append(rec)

    teacher: Optional[FrozenIllustratorsDepthTeacher] = None
    teacher_meta: Optional[TeacherMetadata] = None
    if with_teacher:
        assert illustrators_depth_root is not None and teacher_ckpt_path is not None
        teacher = FrozenIllustratorsDepthTeacher(
            illustrators_depth_root=illustrators_depth_root,
            checkpoint_path=teacher_ckpt_path,
            device="cuda" if torch.cuda.is_available() else "cpu",
            use_bf16=True,
        )
        sign_mult, align_ok, margin = verify_teacher_alignment_and_sign(
            teacher.forward_raw, target_size=target_size
        )
        teacher.sign_multiplier = sign_mult
        if not align_ok:
            raise RuntimeError(
                f"Teacher two-shape alignment/sign verification failed! margin={margin:.4f}"
            )
        ckpt_sha = compute_file_sha256(teacher_ckpt_path, max_bytes=64 * 1024 * 1024)
        teacher_meta = TeacherMetadata(
            repo_revision="d73b30c7def04666094cce46f6de12dc5f306adb",
            submodule_revision="9efe5c1def37a26c5367a71df664b18e1306c708",
            checkpoint_path=str(teacher_ckpt_path),
            checkpoint_sha256=ckpt_sha,
            input_size=1536,
            norm_mean=(0.5, 0.5, 0.5),
            norm_std=(0.5, 0.5, 0.5),
            raw_formula="-1.0 / clamp(canonical_inverse_depth, 1e-4, 1e4)",
            sign_multiplier=sign_mult,
            sign_convention="larger_is_above",
            two_shape_alignment_passed=align_ok,
            two_shape_margin=margin,
        )
        print(
            f"[cache_teacher] Verified teacher alignment & sign: sign={sign_mult:+.1f}, "
            f"two_shape_margin={margin:.4f}, passed={align_ok}",
            flush=True,
        )

    summary_stats: Dict[str, Any] = {
        "target_size": target_size,
        "supersample": supersample,
        "with_teacher": with_teacher,
        "teacher_metadata": asdict(teacher_meta) if teacher_meta else None,
        "splits": {},
    }

    for split_name in ["train", "val", "test"]:
        split_recs = records_by_split[split_name]
        if not split_recs:
            continue

        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        tasks = []
        n_vars = variants_per_train_svg if split_name == "train" else 1
        for rec in split_recs:
            # Peeled states only need 1 variant
            v_count = 1 if rec.get("is_peeled", False) else n_vars
            for v_idx in range(v_count):
                bg_mode = "random" if (split_name == "train" and v_idx > 0) else "contrast"
                tasks.append((rec, v_idx, target_size, bg_mode, supersample))

        print(
            f"[cache_teacher] Rendering split='{split_name}': {len(tasks)} render tasks "
            f"across { num_workers } CPU workers...",
            flush=True,
        )
        t0 = time.time()
        rendered_samples: List[Dict[str, Any]] = []
        if num_workers > 1:
            mp_ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp_ctx) as ex:
                for res in ex.map(_render_single_manifest_task, tasks, chunksize=8):
                    if res is not None:
                        rendered_samples.append(res)
        else:
            for t in tasks:
                res = _render_single_manifest_task(t)
                if res is not None:
                    rendered_samples.append(res)

        render_sec = time.time() - t0
        print(
            f"[cache_teacher] Rendered {len(rendered_samples)}/{len(tasks)} valid samples "
            f"for '{split_name}' in {render_sec:.1f}s.",
            flush=True,
        )

        # Optionally compute teacher predictions in batches
        agreement_rates: List[float] = []
        flip_agreements: List[float] = []
        if with_teacher and teacher is not None and len(rendered_samples) > 0:
            t_teacher_start = time.time()
            for b_start in range(0, len(rendered_samples), teacher_batch_size):
                batch_items = rendered_samples[b_start : b_start + teacher_batch_size]
                rgb_batch = torch.stack(
                    [item["rgb"].permute(2, 0, 1) for item in batch_items], dim=0
                )
                pred_batch = teacher.forward_raw(rgb_batch, (target_size, target_size)).cpu().numpy()

                # On first 32 validation items, also check horizontal flip consistency
                do_flip_check = (split_name == "val") and (b_start < 32)
                if do_flip_check:
                    rgb_flip = torch.flip(rgb_batch, dims=[3])
                    pred_flip = (
                        torch.flip(
                            teacher.forward_raw(rgb_flip, (target_size, target_size)),
                            dims=[2],
                        )
                        .cpu()
                        .numpy()
                    )

                for idx_in_b, item in enumerate(batch_items):
                    t_map = pred_batch[idx_in_b]
                    valid_mask, boundary_mask, _, visible_masks = unpack_sample_masks(item)
                    owner_id = item["owner_id"].numpy().astype(np.int32)
                    obs_edges = item["observable_edges"].numpy().astype(np.int32)

                    t_info = process_teacher_map_and_conflict_gate(
                        teacher_score=t_map,
                        visible_masks=visible_masks,
                        owner_id=owner_id,
                        valid_mask=valid_mask,
                        boundary_mask=boundary_mask,
                        observable_edges=obs_edges,
                    )
                    item["teacher_score"] = torch.from_numpy(
                        t_info["teacher_score"].astype(np.float16)
                    )
                    item["teacher_valid_packed"] = torch.from_numpy(
                        np.packbits(t_info["teacher_valid"])
                    )
                    item["teacher_conflict_free_packed"] = torch.from_numpy(
                        np.packbits(t_info["teacher_conflict_free_mask"])
                    )
                    item["teacher_edge_agreement_rate"] = float(
                        t_info["teacher_edge_agreement_rate"]
                    )
                    if t_info["teacher_num_edges_checked"] > 0:
                        agreement_rates.append(float(t_info["teacher_edge_agreement_rate"]))

                    if do_flip_check:
                        t_flip_map = pred_flip[idx_in_b]
                        fg = t_info["teacher_valid"]
                        if fg.sum() > 16:
                            v1 = t_map[fg]
                            v2 = t_flip_map[fg]
                            corr = float(np.corrcoef(v1, v2)[0, 1]) if np.std(v1) > 1e-5 and np.std(v2) > 1e-5 else 1.0
                            flip_agreements.append(corr)

            print(
                f"[cache_teacher] Cached teacher targets for '{split_name}' in "
                f"{time.time() - t_teacher_start:.1f}s | mean SVG agreement="
                f"{np.mean(agreement_rates) if agreement_rates else 1.0:.4f}",
                flush=True,
            )

        # Save shards
        shard_paths: List[str] = []
        for s_idx, start_i in enumerate(range(0, len(rendered_samples), shard_size)):
            chunk = rendered_samples[start_i : start_i + shard_size]
            shard_file = split_dir / f"shard_{s_idx:04d}.pt"
            torch.save(
                {
                    "split": split_name,
                    "target_size": target_size,
                    "with_teacher": with_teacher,
                    "teacher_metadata": asdict(teacher_meta) if teacher_meta else None,
                    "samples": chunk,
                },
                shard_file,
            )
            shard_paths.append(str(shard_file))

        summary_stats["splits"][split_name] = {
            "num_samples": len(rendered_samples),
            "num_shards": len(shard_paths),
            "mean_edge_coverage_ratio": float(
                np.mean([s["edge_coverage_ratio"] for s in rendered_samples])
            )
            if rendered_samples
            else 0.0,
            "mean_teacher_edge_agreement": float(np.mean(agreement_rates))
            if agreement_rates
            else None,
            "mean_teacher_flip_pearson_r": float(np.mean(flip_agreements))
            if flip_agreements
            else None,
        }

    stats_path = output_dir / "shards_summary.json"
    stats_path.write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")
    print(f"[cache_teacher] Wrote shard summary to {stats_path}", flush=True)
    return summary_stats


def _teacher_gpu_worker(
    gpu_id: int,
    samples_slice: List[Dict[str, Any]],
    illustrators_depth_root: str,
    teacher_ckpt_path: str,
    target_size: int,
    sign_multiplier: float,
    batch_size: int,
    do_flip_check: bool,
) -> Tuple[List[Dict[str, Any]], List[float], List[float]]:
    """
    Top-level picklable worker running frozen Illustrator's Depth teacher at 1536x1536 on `cuda:{gpu_id}`.
    """
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    teacher = FrozenIllustratorsDepthTeacher(
        illustrators_depth_root=illustrators_depth_root,
        checkpoint_path=teacher_ckpt_path,
        device=device,
        use_bf16=True,
    )
    teacher.sign_multiplier = sign_multiplier

    agreement_rates: List[float] = []
    flip_corrs: List[float] = []

    for b_start in range(0, len(samples_slice), batch_size):
        batch_items = samples_slice[b_start : b_start + batch_size]
        rgb_batch = torch.stack(
            [item["rgb"].permute(2, 0, 1) for item in batch_items], dim=0
        )
        pred_batch = teacher.forward_raw(rgb_batch, (target_size, target_size)).cpu().numpy()

        run_flip = do_flip_check and (b_start < 32)
        if run_flip:
            rgb_flip = torch.flip(rgb_batch, dims=[3])
            pred_flip = (
                torch.flip(
                    teacher.forward_raw(rgb_flip, (target_size, target_size)),
                    dims=[2],
                )
                .cpu()
                .numpy()
            )

        for idx_in_b, item in enumerate(batch_items):
            t_map = pred_batch[idx_in_b]
            valid_mask, boundary_mask, _, visible_masks = unpack_sample_masks(item)
            owner_id = item["owner_id"].numpy().astype(np.int32)
            obs_edges = item["observable_edges"].numpy().astype(np.int32)

            t_info = process_teacher_map_and_conflict_gate(
                teacher_score=t_map,
                visible_masks=visible_masks,
                owner_id=owner_id,
                valid_mask=valid_mask,
                boundary_mask=boundary_mask,
                observable_edges=obs_edges,
            )
            item["teacher_score"] = torch.from_numpy(
                t_info["teacher_score"].astype(np.float16)
            )
            item["teacher_valid_packed"] = torch.from_numpy(
                np.packbits(t_info["teacher_valid"])
            )
            item["teacher_conflict_free_packed"] = torch.from_numpy(
                np.packbits(t_info["teacher_conflict_free_mask"])
            )
            item["teacher_edge_agreement_rate"] = float(
                t_info["teacher_edge_agreement_rate"]
            )
            if t_info["teacher_num_edges_checked"] > 0:
                agreement_rates.append(float(t_info["teacher_edge_agreement_rate"]))

            if run_flip:
                t_flip_map = pred_flip[idx_in_b]
                fg = t_info["teacher_valid"]
                if fg.sum() > 16:
                    v1 = t_map[fg]
                    v2 = t_flip_map[fg]
                    if np.std(v1) > 1e-5 and np.std(v2) > 1e-5:
                        flip_corrs.append(float(np.corrcoef(v1, v2)[0, 1]))

    return samples_slice, agreement_rates, flip_corrs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SVG order shards and cache frozen teacher targets")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--target_size", type=int, default=384)
    parser.add_argument("--supersample", type=int, default=4)
    parser.add_argument("--variants_per_train_svg", type=int, default=2)
    parser.add_argument("--shard_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--with_teacher", action="store_true")
    parser.add_argument(
        "--illustrators_depth_root",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/illustrators_depth",
    )
    parser.add_argument(
        "--teacher_ckpt",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/illustrators_depth/checkpoints/mmsvg_model/checkpoints/id_model.ckpt",
    )
    parser.add_argument("--teacher_batch_size", type=int, default=8)
    args = parser.parse_args()

    build_dataset_shards(
        manifest_path=Path(args.manifest),
        output_dir=Path(args.output_dir),
        target_size=args.target_size,
        supersample=args.supersample,
        variants_per_train_svg=args.variants_per_train_svg,
        shard_size=args.shard_size,
        num_workers=args.num_workers,
        with_teacher=args.with_teacher,
        illustrators_depth_root=Path(args.illustrators_depth_root),
        teacher_ckpt_path=Path(args.teacher_ckpt),
        teacher_batch_size=args.teacher_batch_size,
    )


if __name__ == "__main__":
    main()
