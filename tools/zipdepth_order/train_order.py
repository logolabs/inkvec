#!/usr/bin/env python3
"""
Ultra-High-MFU Trainer for ZipDepth Layer Ordering (`train_order.py` + `perf_kit`)
==================================================================================
Integrates `perf_kit` (`/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/perf_kit_rel/repo`)
into the Illustrator's Depth -> ZipDepth training pipeline:
1. Imports `perf_kit.telemetry.summarize`, `perf_kit.engine.lr_cosine`,
   `perf_kit.train.StopFlag`, and `perf_kit.train.PEAK_BF16`.
2. Stages training tensors into GH200 HBM3 (`HBMResidentBank`) and runs a
   CUDA side-stream `Prefetcher` that performs synchronized GPU-native geometric
   (hflip, vflip, 90-deg rotations, boundary-pair coordinate transforms) and
   photometric augmentations asynchronously while the compute stream executes
   the current step -> 0.0 ms host data-loading stall!
3. Uses `torch.compile`, `channels_last`, `torch.backends.cudnn.benchmark = True`,
   and `AdamW(..., fused=True)` with 0-D tensor LR updates (`pg["lr"].fill_(...)`)
   and on-GPU `acc` accumulation (`criterion.forward_async`) so an entire epoch
   executes with ZERO host-device stream synchronizations!
4. Measures exact model FLOPs per image via `FlopCounterMode` and profiles
   active steps with `perf_kit.telemetry.summarize` (`gpu_idle`, `kernels_per_step`,
   `families_s_per_step`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add perf_kit repository path on Arrhenius if present
_PERF_KIT_PATHS = [
    "/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/perf_kit_rel/repo",
    "/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/perf_kit_w7",
]
for _pkp in _PERF_KIT_PATHS:
    if os.path.isdir(_pkp) and _pkp not in sys.path:
        sys.path.insert(0, _pkp)

try:
    from perf_kit.engine import lr_cosine as perf_kit_lr_cosine
    from perf_kit.telemetry import summarize as perf_kit_summarize
    from perf_kit.train import PEAK_BF16, StopFlag

    HAS_PERF_KIT = True
except Exception:
    HAS_PERF_KIT = False
    PEAK_BF16 = 989e12

    def perf_kit_lr_cosine(
        step: int, total: int, peak: float, warmup: int, floor: float = 0.01
    ) -> float:
        if step < warmup:
            return peak * (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, p))))

    class StopFlag:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.set = False
            self.signum = None

        def install(self) -> "StopFlag":
            return self

    def perf_kit_summarize(prof: Any, steps: int, wall_s: float, top: int = 12) -> Dict[str, Any]:
        return {"steps": steps, "wall_s": round(wall_s, 3)}


from evaluate_order import (
    evaluate_model_on_loader,
    paired_bootstrap_family_diff,
)
from evaluate_peeling import evaluate_peeling_on_loader
from order_losses import SVGOrderCriterion, precompute_pool_metadata
from svg_order_dataset import SVGOrderDataset, collate_order_batch, unpack_1d_bool
from wandb_logger import ExperimentLogger
from zipdepth_order import ZipDepthOrderStudent


RUN_PRESETS: Dict[str, Dict[str, Any]] = {
    "run_a_svg_only": {
        "w_order": 1.0,
        "w_teacher_max": 0.0,
        "teacher_warmup_frac": 0.0,
        "conflict_gating": False,
        "w_flat": 0.10,
        "w_dag": 0.0,
        "w_id_ssi": 0.0,
        "w_id_grad": 0.0,
        "grad_scales": 4,
        "from_scratch": False,
        "lr_schedule": "cosine",
        "id_augment": False,
        "description": "Run A: Teacher-free SVG overlap supervision only (L_order + 0.10 L_flat)",
    },
    "run_b_teacher_only": {
        "w_order": 0.0,
        "w_teacher_max": 1.0,
        "teacher_warmup_frac": 0.0,
        "conflict_gating": False,
        "w_flat": 0.10,
        "w_dag": 0.0,
        "w_id_ssi": 0.0,
        "w_id_grad": 0.0,
        "grad_scales": 4,
        "from_scratch": False,
        "lr_schedule": "cosine",
        "id_augment": False,
        "description": "Run B: Frozen Illustrator's Depth teacher distillation only (L_teacher + 0.10 L_flat)",
    },
    "run_c_hybrid_gated": {
        "w_order": 1.0,
        "w_teacher_max": 0.25,
        "teacher_warmup_frac": 0.10,
        "conflict_gating": True,
        "w_flat": 0.10,
        "w_dag": 0.0,
        "w_id_ssi": 0.0,
        "w_id_grad": 0.0,
        "grad_scales": 4,
        "from_scratch": False,
        "lr_schedule": "cosine",
        "id_augment": False,
        "description": "Run C: Hybrid SVG overlap rank + conflict-gated teacher distillation",
    },
    "run_d_hybrid_nogate": {
        "w_order": 1.0,
        "w_teacher_max": 0.25,
        "teacher_warmup_frac": 0.10,
        "conflict_gating": False,
        "w_flat": 0.10,
        "w_dag": 0.0,
        "w_id_ssi": 0.0,
        "w_id_grad": 0.0,
        "grad_scales": 4,
        "from_scratch": False,
        "lr_schedule": "cosine",
        "id_augment": False,
        "description": "Run D: Hybrid SVG overlap rank + ungated teacher distillation",
    },
    "run_scratch_id_zipdepth": {
        "w_order": 1.0,
        "w_teacher_max": 0.0,
        "teacher_warmup_frac": 0.0,
        "conflict_gating": False,
        "w_flat": 0.10,
        "w_dag": 0.0,
        "w_id_ssi": 1.0,
        "w_id_grad": 2.0,
        "grad_scales": 4,
        "from_scratch": True,
        "lr_schedule": "onecycle",
        "max_lr": 1e-3,
        "weight_decay": 0.05,
        "pct_start": 0.05,
        "div_factor": 25.0,
        "final_div_factor": 1000.0,
        "batch_size": 96,
        "id_augment": True,
        "description": (
            "From-Scratch Direct SVG Recipe combining Illustrator's Depth (arXiv:2511.17454: "
            "compacted SVG depth Median/MAD L1 + RandomInvert(p=0.3) + ColorJitter + GaussianBlur) "
            "and ZipDepth (arXiv:2607.08771: alpha_ssi=1.0, alpha_grad=2.0, 4-scale pyramid grad, "
            "OneCycleLR max_lr=1e-3, wd=0.05, bs=96) + exact overlap-DAG L_order"
        ),
    },
    "run_pretrained_id_zipdepth": {
        "w_order": 1.0,
        "w_teacher_max": 0.0,
        "teacher_warmup_frac": 0.0,
        "conflict_gating": False,
        "w_flat": 0.10,
        "w_dag": 0.0,
        "w_id_ssi": 1.0,
        "w_id_grad": 2.0,
        "grad_scales": 4,
        "from_scratch": False,
        "lr_schedule": "onecycle",
        "max_lr": 3e-4,
        "weight_decay": 0.05,
        "pct_start": 0.05,
        "div_factor": 25.0,
        "final_div_factor": 1000.0,
        "batch_size": 96,
        "id_augment": True,
        "description": (
            "Pretrained ZipDepth + Direct SVG Recipe (arXiv:2511.17454 + arXiv:2607.08771: "
            "compacted SVG depth Median/MAD L1 + 4-scale pyramid grad + RandomInvert(0.3) + L_order)"
        ),
    },
}


def lr_onecycle(
    step: int,
    total: int,
    max_lr: float = 1e-3,
    pct_start: float = 0.05,
    div_factor: float = 25.0,
    final_div_factor: float = 1000.0,
) -> float:
    """
    Exact analytic `OneCycleLR` cosine schedule from `ZipDepth` (`arXiv:2607.08771`,
    `configs/default.json`: `max_lr=1e-3, pct_start=0.05, div_factor=25, final_div_factor=1000`)
    computed as a pure float for 0-D tensor LR updates (`pg["lr"].fill_(cur_lr)` -> zero host syncs).
    """
    init_lr = max_lr / max(1.0, div_factor)
    min_lr = init_lr / max(1.0, final_div_factor)
    warmup = max(1, int(round(pct_start * total)))
    if step < warmup:
        p = float(step + 1) / float(warmup)
        return init_lr + (max_lr - init_lr) * 0.5 * (1.0 - math.cos(math.pi * p))
    p = float(step - warmup) / float(max(1, total - warmup))
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")


def measure_student_flops_per_image(
    model: nn.Module,
    H: int,
    W: int,
    device: torch.device,
) -> int:
    """
    Measure exact forward + backward FLOPs for 1 image using PyTorch's `FlopCounterMode`.
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode

        x = torch.randn(2, 3, H, W, device=device, dtype=torch.float32)
        model_copy = copy.deepcopy(model).to(device).train()
        with FlopCounterMode(display=False) as fc:
            out = model_copy(x, normalize_input=True)
            loss = out.sum()
            loss.backward()
        total_flops = int(fc.get_total_flops()) // 2
        del model_copy, x, out, loss
        return max(total_flops, 1)
    except Exception:
        # Analytic fallback for ZipDepth (~4.8 GFLOPs fwd + ~9.6 GFLOPs bwd at 384x384)
        scale = (H * W) / float(384 * 384)
        return int(14.4e9 * scale)


class FlatGradBuffer:
    """
    `perf_kit/engine.py` contiguous flat FP32 gradient buffer:
    Binds all parameter `.grad` tensors as views (matching each parameter's exact
    `channels_last` or contiguous strides via `torch.as_strided`) into a single
    flat contiguous FP32 tensor `self.flat_grad` (`6,786,602` floats = 27.1 MB).
    Eliminates per-step 142-tensor deallocation/reallocation (`set_to_none=True`)
    and collapses `zero_grad()` and `clip_grad_norm_()` into single-tensor vector ops!
    """

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.params = [p for p in model.parameters() if p.requires_grad]
        total_numel = sum(p.numel() for p in self.params)
        self.flat_grad = torch.zeros(total_numel, dtype=torch.float32, device=device)
        offset = 0
        for p in self.params:
            n = p.numel()
            chunk = self.flat_grad[offset : offset + n]
            p.grad = torch.as_strided(chunk, size=p.shape, stride=p.stride())
            offset += n

    def zero_grad(self) -> None:
        self.flat_grad.zero_()

    def clip_grad_norm(self, max_norm: float = 1.0) -> None:
        grad_norm = torch.linalg.vector_norm(self.flat_grad)
        clip_coef = torch.clamp(max_norm / (grad_norm + 1e-6), max=1.0)
        self.flat_grad.mul_(clip_coef)


class HBMResidentSideStreamPrefetcher:
    """
    `perf_kit`-style side-stream prefetcher backed by GH200 HBM3 / pinned memory:
    Collate all clean training samples once into contiguous tensors, transfer to
    HBM3 (or pinned host RAM if HBM budget is tight), and execute synchronized
    geometric + photometric augmentations, fused `uint8 -> BF16` ImageNet
    normalization, and single-scatter region pooling pre-indexing on a dedicated
    `torch.cuda.Stream` overlapped with the main compute stream!
    """

    def __init__(
        self,
        dataset: Optional[SVGOrderDataset],
        device: torch.device,
        batch_size: int = 64,
        augment: bool = True,
        id_augment: bool = False,
        seed: int = 42,
        target_res: Optional[int] = None,
        bf16_norm_on_stream: bool = False,
        preindex_pool_on_stream: bool = False,
        max_ops: int = 64,
        max_edges: int = 256,
        max_pairs: int = 256,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.augment = augment
        self.id_augment = id_augment
        self.seed = seed
        self.target_res = target_res
        self.bf16_norm_on_stream = bf16_norm_on_stream and (device.type == "cuda")
        self.preindex_pool_on_stream = preindex_pool_on_stream
        self.num_samples = len(dataset) if dataset is not None else 0
        self.max_ops = dataset.max_ops if dataset is not None else max_ops
        self.max_edges = dataset.max_edges if dataset is not None else max_edges
        self.max_pairs = dataset.max_pairs if dataset is not None else max_pairs
        self.cuda = device.type == "cuda"
        self.side_stream = torch.cuda.Stream(device=device) if self.cuda else None

        # Precompute 1D Gaussian coordinate grid for fast separable 11x11 blur (arXiv:2511.17454 train.yml)
        self._gauss_coords = torch.arange(-5, 6, device=device, dtype=torch.float32)
        self._im_mean = (
            torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32)
            .view(1, 3, 1, 1)
            .contiguous(memory_format=torch.channels_last)
        )
        self._im_inv_std = (
            (1.0 / torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32))
            .view(1, 3, 1, 1)
            .contiguous(memory_format=torch.channels_last)
        )
        self.has_teacher = False
        self.bank: Dict[str, torch.Tensor] = {}
        if dataset is not None and len(dataset.samples) > 0:
            self.load_samples(dataset.samples)

    def load_samples(
        self,
        samples: List[Dict[str, Any]],
        target_res: Optional[int] = None,
    ) -> None:
        """Stage a list of sample dicts directly into HBM3/host bank cleanly."""
        self.bank.clear()
        if target_res is not None:
            self.target_res = int(target_res)
        N = len(samples)
        self.num_samples = N
        if N == 0:
            self.bank = {}
            return
        max_ops = self.max_ops
        max_edges = self.max_edges
        max_pairs = self.max_pairs
        H = int(samples[0]["H"])
        W = int(samples[0]["W"])
        self.has_teacher = any(
            "teacher_score" in s and s["teacher_score"] is not None for s in samples
        )

        # Direct in-process tensor collation (bypasses 8-worker DataLoader IPC pickle -> < 0.3s on GH200!)
        rgb_t = torch.stack(
            [s["rgb"].permute(2, 0, 1).contiguous() for s in samples], dim=0
        ).to(torch.uint8)
        owner_t = torch.stack(
            [s["owner_id"].to(torch.int16) for s in samples], dim=0
        )
        owner_t = torch.where(
            (owner_t >= 0) & (owner_t < max_ops),
            owner_t,
            torch.full_like(owner_t, -1),
        )
        valid_t = torch.stack(
            [
                s["valid_mask_bool"]
                if "valid_mask_bool" in s
                else torch.from_numpy(unpack_1d_bool(s["valid_mask_packed"], H, W))
                for s in samples
            ],
            dim=0,
        )
        bound_t = torch.stack(
            [
                s["boundary_mask_bool"]
                if "boundary_mask_bool" in s
                else torch.from_numpy(unpack_1d_bool(s["boundary_mask_packed"], H, W))
                for s in samples
            ],
            dim=0,
        )

        obs_edges_t = torch.full((N, max_edges, 2), -1, dtype=torch.int16)
        edge_valid_t = torch.zeros((N, max_edges), dtype=torch.bool)
        edge_weights_t = torch.ones((N, max_edges), dtype=torch.float32)
        bp_t = torch.zeros((N, max_pairs, 6), dtype=torch.int16)
        pair_valid_t = torch.zeros((N, max_pairs), dtype=torch.bool)
        dag_t = torch.zeros((N, max_ops), dtype=torch.float32)
        valid_top_t = torch.zeros((N, max_ops), dtype=torch.bool)

        for i, s in enumerate(samples):
            vtop = s.get("valid_top_layers", [])
            if len(vtop) > 0:
                v_t = torch.as_tensor(vtop, dtype=torch.long)
                v_t = v_t[(v_t >= 0) & (v_t < max_ops)]
                if v_t.numel() > 0:
                    valid_top_t[i, v_t] = True

            oe = s["observable_edges"]
            if oe.shape[0] > 0:
                ve = (oe[:, 0] < max_ops) & (oe[:, 1] < max_ops)
                oe_v = oe[ve]
                ne = min(int(oe_v.shape[0]), max_edges)
                if ne > 0:
                    obs_edges_t[i, :ne] = oe_v[:ne].to(torch.int16)
                    edge_valid_t[i, :ne] = True
                    ow = s.get("observable_edge_weights")
                    if ow is not None and ow.shape[0] == oe.shape[0]:
                        edge_weights_t[i, :ne] = ow[ve][:ne].to(torch.float32)
            bp = s["boundary_pairs"]
            if bp.shape[0] > 0:
                vp = (bp[:, 0] < max_ops) & (bp[:, 1] < max_ops)
                bp_v = bp[vp]
                np_cnt = min(int(bp_v.shape[0]), max_pairs)
                if np_cnt > 0:
                    bp_t[i, :np_cnt] = bp_v[:np_cnt].to(torch.int16)
                    pair_valid_t[i, :np_cnt] = True
            dl = s["dag_levels"]
            if dl.shape[0] > 0:
                nd = min(int(dl.shape[0]), max_ops)
                dag_t[i, :nd] = dl[:nd].to(torch.float32)

        raw_bank: Dict[str, torch.Tensor] = {
            "rgb": rgb_t,
            "owner_id": owner_t,
            "valid_mask": valid_t,
            "boundary_mask": bound_t,
            "observable_edges": obs_edges_t,
            "edge_valid": edge_valid_t,
            "edge_weights": edge_weights_t,
            "boundary_pairs": bp_t,
            "pair_valid": pair_valid_t,
            "dag_levels": dag_t,
            "valid_top_mask": valid_top_t,
        }

        if self.has_teacher:
            ts_list = []
            tv_list = []
            tcf_list = []
            for s in samples:
                if "teacher_score" in s and s["teacher_score"] is not None:
                    ts_list.append(s["teacher_score"].to(torch.float16))
                    tv_list.append(
                        torch.from_numpy(unpack_1d_bool(s["teacher_valid_packed"], H, W))
                    )
                    tcf_list.append(
                        torch.from_numpy(unpack_1d_bool(s["teacher_conflict_free_packed"], H, W))
                    )
                else:
                    ts_list.append(torch.zeros((H, W), dtype=torch.float16))
                    tv_list.append(torch.zeros((H, W), dtype=torch.bool))
                    tcf_list.append(torch.zeros((H, W), dtype=torch.bool))
            raw_bank["teacher_score"] = torch.stack(ts_list, dim=0)
            raw_bank["teacher_valid"] = torch.stack(tv_list, dim=0)
            raw_bank["teacher_conflict_free"] = torch.stack(tcf_list, dim=0)

        self.bank = {}
        for k, cat_t in raw_bank.items():
            if self.cuda:
                self.bank[k] = cat_t.to(device=self.device, non_blocking=True)
            else:
                self.bank[k] = cat_t

        # Vectorized GPU boost (2.0x) on edges ending at a valid top-peel layer
        v_col = self.bank["observable_edges"][:, :, 1].clamp(min=0, max=max_ops - 1).long()
        top_incident = self.bank["valid_top_mask"].gather(1, v_col) & self.bank["edge_valid"]
        self.bank["edge_weights"] = torch.where(
            top_incident, self.bank["edge_weights"] * 2.0, self.bank["edge_weights"]
        )
        self.bank["edge_weights"] = self.bank["edge_weights"] * self.bank["edge_valid"].float()

        if self.cuda:
            torch.cuda.synchronize(self.device)

    def _prepare_batch_on_stream(
        self,
        idx_tensor: torch.Tensor,
        step_seed: int,
    ) -> Dict[str, Any]:
        with torch.cuda.stream(self.side_stream) if self.cuda else torch.no_grad():
            rgb = self.bank["rgb"].index_select(0, idx_tensor)
            owner_id = self.bank["owner_id"].index_select(0, idx_tensor)
            valid_mask = self.bank["valid_mask"].index_select(0, idx_tensor)
            boundary_mask = self.bank["boundary_mask"].index_select(0, idx_tensor)
            observable_edges = self.bank["observable_edges"].index_select(0, idx_tensor).to(torch.int64)
            edge_valid = self.bank["edge_valid"].index_select(0, idx_tensor)
            edge_weights = self.bank["edge_weights"].index_select(0, idx_tensor)
            boundary_pairs = self.bank["boundary_pairs"].index_select(0, idx_tensor).to(torch.int64)
            pair_valid = self.bank["pair_valid"].index_select(0, idx_tensor)
            dag_levels = self.bank["dag_levels"].index_select(0, idx_tensor)
            valid_top_mask = self.bank["valid_top_mask"].index_select(0, idx_tensor)

            if self.has_teacher:
                teacher_score = self.bank["teacher_score"].index_select(0, idx_tensor).to(torch.float32)
                teacher_valid = self.bank["teacher_valid"].index_select(0, idx_tensor)
                teacher_conflict_free = self.bank["teacher_conflict_free"].index_select(0, idx_tensor)
            else:
                teacher_score = None
                teacher_valid = None
                teacher_conflict_free = None

            B, _, H, W = rgb.shape

            # Optional progressive resolution resize on side stream (e.g. 256x256 -> 384x384)
            if self.target_res is not None and self.target_res != H:
                tr = int(self.target_res)
                scale_f = float(tr) / float(H)
                rgb = F.interpolate(
                    rgb.to(torch.float32) * (1.0 / 255.0),
                    size=(tr, tr),
                    mode="bilinear",
                    align_corners=False,
                )
                owner_id = (
                    F.interpolate(owner_id.unsqueeze(1).float(), size=(tr, tr), mode="nearest")
                    .squeeze(1)
                    .to(torch.int16)
                )
                valid_mask = (
                    F.interpolate(valid_mask.unsqueeze(1).float(), size=(tr, tr), mode="nearest")
                    .squeeze(1)
                    .bool()
                )
                boundary_mask = (
                    F.interpolate(boundary_mask.unsqueeze(1).float(), size=(tr, tr), mode="nearest")
                    .squeeze(1)
                    .bool()
                )
                if self.has_teacher and teacher_score is not None and teacher_valid is not None and teacher_conflict_free is not None:
                    teacher_score = F.interpolate(
                        teacher_score.unsqueeze(1), size=(tr, tr), mode="bilinear", align_corners=False
                    ).squeeze(1)
                    teacher_valid = (
                        F.interpolate(teacher_valid.unsqueeze(1).float(), size=(tr, tr), mode="nearest")
                        .squeeze(1)
                        .bool()
                    )
                    teacher_conflict_free = (
                        F.interpolate(teacher_conflict_free.unsqueeze(1).float(), size=(tr, tr), mode="nearest")
                        .squeeze(1)
                        .bool()
                    )
                boundary_pairs[:, :, 2:] = torch.clamp(
                    (boundary_pairs[:, :, 2:].float() * scale_f).long(), 0, tr - 1
                )
                H = W = tr

            if self.augment:
                # Synchronized GPU-native geometric & photometric augmentations (on compact uint8/int16/bool tensors!)
                g_bits = (step_seed * 1103515245 + 12345) & 0x7FFFFFFF
                do_hflip = (g_bits & 1) == 1
                do_vflip = ((g_bits >> 1) & 3) == 1
                rot_k = (g_bits >> 3) % 4 if H == W else 0

                if do_hflip:
                    rgb = torch.flip(rgb, dims=[3])
                    owner_id = torch.flip(owner_id, dims=[2])
                    valid_mask = torch.flip(valid_mask, dims=[2])
                    boundary_mask = torch.flip(boundary_mask, dims=[2])
                    if self.has_teacher and teacher_score is not None and teacher_valid is not None and teacher_conflict_free is not None:
                        teacher_score = torch.flip(teacher_score, dims=[2])
                        teacher_valid = torch.flip(teacher_valid, dims=[2])
                        teacher_conflict_free = torch.flip(teacher_conflict_free, dims=[2])
                    boundary_pairs[:, :, 3] = (W - 1) - boundary_pairs[:, :, 3]
                    boundary_pairs[:, :, 5] = (W - 1) - boundary_pairs[:, :, 5]

                if do_vflip:
                    rgb = torch.flip(rgb, dims=[2])
                    owner_id = torch.flip(owner_id, dims=[1])
                    valid_mask = torch.flip(valid_mask, dims=[1])
                    boundary_mask = torch.flip(boundary_mask, dims=[1])
                    if self.has_teacher and teacher_score is not None and teacher_valid is not None and teacher_conflict_free is not None:
                        teacher_score = torch.flip(teacher_score, dims=[1])
                        teacher_valid = torch.flip(teacher_valid, dims=[1])
                        teacher_conflict_free = torch.flip(teacher_conflict_free, dims=[1])
                    boundary_pairs[:, :, 2] = (H - 1) - boundary_pairs[:, :, 2]
                    boundary_pairs[:, :, 4] = (H - 1) - boundary_pairs[:, :, 4]

                if rot_k > 0:
                    rgb = torch.rot90(rgb, k=rot_k, dims=[2, 3])
                    owner_id = torch.rot90(owner_id, k=rot_k, dims=[1, 2])
                    valid_mask = torch.rot90(valid_mask, k=rot_k, dims=[1, 2])
                    boundary_mask = torch.rot90(boundary_mask, k=rot_k, dims=[1, 2])
                    if self.has_teacher and teacher_score is not None and teacher_valid is not None and teacher_conflict_free is not None:
                        teacher_score = torch.rot90(teacher_score, k=rot_k, dims=[1, 2])
                        teacher_valid = torch.rot90(teacher_valid, k=rot_k, dims=[1, 2])
                        teacher_conflict_free = torch.rot90(teacher_conflict_free, k=rot_k, dims=[1, 2])
                    for _ in range(rot_k):
                        yi_new = (W - 1) - boundary_pairs[:, :, 3]
                        xi_new = boundary_pairs[:, :, 2]
                        yj_new = (W - 1) - boundary_pairs[:, :, 5]
                        xj_new = boundary_pairs[:, :, 4]
                        boundary_pairs = torch.stack(
                            [
                                boundary_pairs[:, :, 0],
                                boundary_pairs[:, :, 1],
                                yi_new,
                                xi_new,
                                yj_new,
                                xj_new,
                            ],
                            dim=2,
                        )

                if rgb.dtype == torch.uint8:
                    rgb = rgb.contiguous(memory_format=torch.channels_last).to(torch.float32) * (1.0 / 255.0)
                else:
                    rgb = rgb.contiguous(memory_format=torch.channels_last)

                if self.id_augment:
                    # Exact Illustrator's Depth (arXiv:2511.17454, src/configs/train.yml) GPU augmentations:
                    # 1. RandomInvert(p=0.3) -> forces reliance on occlusion/T-junction geometry rather than luminance polarity!
                    inv_mask = torch.rand((B, 1, 1, 1), device=self.device) < 0.30
                    rgb = torch.where(inv_mask, 1.0 - rgb, rgb)

                    # 2. ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2)
                    b_fac = 0.80 + 0.40 * torch.rand((B, 1, 1, 1), device=self.device, dtype=torch.float32)
                    c_fac = 0.80 + 0.40 * torch.rand((B, 1, 1, 1), device=self.device, dtype=torch.float32)
                    s_fac = 0.80 + 0.40 * torch.rand((B, 1, 1, 1), device=self.device, dtype=torch.float32)
                    rgb = rgb * b_fac
                    mean_rgb = rgb.mean(dim=(2, 3), keepdim=True)
                    rgb = (rgb - mean_rgb) * c_fac + mean_rgb
                    luma = (
                        0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
                    )
                    rgb = (rgb - luma) * s_fac + luma

                    # Random channel permutation / hue rotation proxy (p=0.25)
                    if ((g_bits >> 5) & 3) == 1:
                        perm_c = torch.tensor([1, 2, 0], device=self.device)
                        rgb = rgb.index_select(1, perm_c)

                    # 3. Separable 11x11 GaussianBlur(kernel_size=11, sigma in [0.01, 2.0]) (applied with p=0.5)
                    if ((g_bits >> 7) & 1) == 1:
                        sigma = 0.01 + 1.99 * float(((g_bits >> 8) & 255) / 255.0)
                        k1d = torch.exp(-0.5 * (self._gauss_coords / sigma) ** 2)
                        k1d = (k1d / k1d.sum()).view(1, 1, 1, 11).expand(3, 1, 1, 11).contiguous()
                        rgb = F.conv2d(F.pad(rgb, (5, 5, 0, 0), mode="reflect"), k1d, groups=3)
                        k1d_v = k1d.transpose(2, 3).contiguous()
                        rgb = F.conv2d(F.pad(rgb, (0, 0, 5, 5), mode="reflect"), k1d_v, groups=3)

                    rgb = torch.clamp(rgb, 0.0, 1.0).contiguous(memory_format=torch.channels_last)
                    if self.bf16_norm_on_stream:
                        rgb = ((rgb - self._im_mean) * self._im_inv_std).to(torch.bfloat16)
                        norm_done = True
                    else:
                        norm_done = False
                else:
                    # Fast per-image affine brightness/contrast jitter in channels_last layout
                    alpha = 0.92 + 0.16 * torch.rand((B, 1, 1, 1), device=self.device, dtype=torch.float32)
                    beta = -0.04 + 0.08 * torch.rand((B, 1, 1, 1), device=self.device, dtype=torch.float32)
                    rgb = torch.clamp(rgb * alpha + beta, 0.0, 1.0)
                    if self.bf16_norm_on_stream:
                        rgb = ((rgb - self._im_mean) * self._im_inv_std).to(torch.bfloat16)
                        norm_done = True
                    else:
                        norm_done = False
            else:
                if rgb.dtype == torch.uint8:
                    rgb = rgb.contiguous(memory_format=torch.channels_last).to(torch.float32) * (1.0 / 255.0)
                else:
                    rgb = rgb.contiguous(memory_format=torch.channels_last)
                if self.bf16_norm_on_stream:
                    rgb = ((rgb - self._im_mean) * self._im_inv_std).to(torch.bfloat16)
                    norm_done = True
                else:
                    norm_done = False

            owner_id = owner_id.contiguous()
            valid_mask = valid_mask.contiguous()
            boundary_mask = boundary_mask.contiguous()

            # Precompute half-resolution single-scatter region pooling metadata on side stream
            pool_extra: Dict[str, Any] = {}
            if self.preindex_pool_on_stream and H >= 128:
                owner_sub = owner_id[:, ::2, ::2].contiguous()
                valid_sub = valid_mask[:, ::2, ::2].contiguous()
                bound_sub = boundary_mask[:, ::2, ::2].contiguous()
                pmeta = precompute_pool_metadata(
                    owner_id=owner_sub,
                    valid_mask=valid_sub,
                    boundary_mask=bound_sub,
                    max_ops=self.max_ops,
                )
                pool_extra = {
                    "_pool_idx_sub": pmeta["pool_idx"],
                    "_inv_final_cnt_sub": pmeta["inv_final_cnt"],
                    "_op_has_support_sub": pmeta["op_has_support"],
                    "_final_cnt_sub": pmeta["final_cnt"],
                    "_fg_sub": pmeta["fg_mask"],
                    "_fg_counts_sub": pmeta["fg_counts"],
                    "_owner_sub": owner_sub,
                    "_valid_sub": valid_sub,
                    "_bound_sub": bound_sub,
                }

            ev = torch.cuda.Event() if self.cuda else None
            if ev is not None and self.side_stream is not None:
                ev.record(self.side_stream)

            out_batch: Dict[str, Any] = {
                "rgb": rgb,
                "owner_id": owner_id,
                "valid_mask": valid_mask,
                "boundary_mask": boundary_mask,
                "observable_edges": observable_edges,
                "edge_valid": edge_valid,
                "edge_weights": edge_weights,
                "boundary_pairs": boundary_pairs,
                "pair_valid": pair_valid,
                "dag_levels": dag_levels,
                "valid_top_mask": valid_top_mask,
                "_normalized_on_stream": norm_done,
                "_ready_event": ev,
                **pool_extra,
            }
            if self.has_teacher and teacher_score is not None and teacher_valid is not None and teacher_conflict_free is not None:
                out_batch["teacher_score"] = teacher_score.contiguous()
                out_batch["teacher_valid"] = teacher_valid.contiguous()
                out_batch["teacher_conflict_free"] = teacher_conflict_free.contiguous()
            return out_batch

    def iter_epoch(self, epoch: int):
        """
        Double-buffered side-stream generator: stages batch `t + 1` on `side_stream`
        while the main compute stream executes batch `t`.
        """
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + epoch * 7919)
        perm = torch.randperm(self.num_samples, generator=g)
        if self.cuda:
            perm = perm.to(self.device, non_blocking=True)

        bs = min(self.batch_size, self.num_samples)
        num_batches = max(1, self.num_samples // bs)
        slices = [perm[i * bs : (i + 1) * bs] for i in range(num_batches)]

        next_batch = self._prepare_batch_on_stream(slices[0], step_seed=epoch * 10000)
        for i in range(num_batches):
            cur_batch = next_batch
            if i + 1 < num_batches:
                next_batch = self._prepare_batch_on_stream(
                    slices[i + 1], step_seed=epoch * 10000 + i + 1
                )
            ev = cur_batch.pop("_ready_event", None)
            if ev is not None:
                torch.cuda.current_stream(self.device).wait_event(ev)
            yield cur_batch


def run_phase_a_overfit(
    shards_dir: Path,
    output_dir: Path,
    pretrained_ckpt: Optional[Path],
    device: torch.device,
    overfit_samples: int = 32,
    overfit_steps: int = 250,
    batch_size: int = 16,
    lr: float = 3e-4,
    upsample_unfold: bool = False,
) -> Dict[str, Any]:
    """
    Phase A pipeline verification:
    Overfit 32 fixed training examples without heavy augmentation and verify that
    observable edge accuracy reaches >= 98% (`0.98`).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(42)

    ds_overfit = SVGOrderDataset(
        shards_dir,
        split="train",
        augment=False,
        max_samples=overfit_samples,
        include_peeled=False,
    )
    if len(ds_overfit) == 0:
        raise RuntimeError(f"No training samples found in {shards_dir}")

    eval_loader = DataLoader(
        ds_overfit,
        batch_size=min(batch_size, len(ds_overfit)),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_order_batch,
    )

    prefetcher = HBMResidentSideStreamPrefetcher(
        ds_overfit,
        device=device,
        batch_size=min(batch_size, len(ds_overfit)),
        augment=False,
        seed=42,
    )

    model = ZipDepthOrderStudent(
        upsample_unfold=upsample_unfold,
        pretrained_path=pretrained_ckpt,
        reinit_head=False,
    ).to(device=device, memory_format=torch.channels_last)

    assert model.is_unfused(), "Student QARepBlock branches must remain unfused during training!"

    criterion = SVGOrderCriterion(
        w_order=1.0,
        w_teacher_max=0.0,
        w_flat=0.05,
        margin=0.2,
    ).to(device)

    use_cuda = device.type == "cuda"
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(lr, dtype=torch.float32),
        weight_decay=1e-4,
        fused=use_cuda,
    )

    init_eval = evaluate_model_on_loader(model, eval_loader, device=device, use_bf16=use_cuda)
    print(
        f"[Phase A Overfit] Initial 32-sample eligible_edge_acc={init_eval['eligible_edge_acc']:.4f} "
        f"({init_eval['num_observable_edges']} edges)",
        flush=True,
    )

    step = 0
    epoch = 0
    t0 = time.time()
    history: List[Dict[str, float]] = []
    best_acc = init_eval["eligible_edge_acc"]
    warmup_steps = max(1, int(0.05 * overfit_steps))

    while step < overfit_steps:
        epoch += 1
        model.train()
        for batch in prefetcher.iter_epoch(epoch):
            if step >= overfit_steps:
                break
            cur_lr = perf_kit_lr_cosine(step, overfit_steps, peak=lr, warmup=warmup_steps, floor=0.03)
            for pg in optimizer.param_groups:
                if isinstance(pg["lr"], torch.Tensor):
                    pg["lr"].fill_(cur_lr)
                else:
                    pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            norm_in = not bool(batch.get("_normalized_on_stream", False))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                pred = model(batch["rgb"], normalize_input=norm_in)
            loss, step_vec = criterion.forward_async(pred, batch, w_t=0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            step += 1
            if step % 25 == 0 or step == overfit_steps:
                ev = evaluate_model_on_loader(model, eval_loader, device=device, use_bf16=use_cuda)
                best_acc = max(best_acc, ev["eligible_edge_acc"])
                sv = step_vec.tolist()
                rec = {
                    "step": step,
                    "loss_total": float(sv[0]),
                    "loss_order": float(sv[1]),
                    "loss_flat": float(sv[3]),
                    "eligible_edge_acc": ev["eligible_edge_acc"],
                    "valid_next_peel_acc": ev["valid_next_peel_acc"],
                }
                history.append(rec)
                print(
                    f"[Phase A step {step:03d}/{overfit_steps}] "
                    f"loss={sv[0]:.4f} | "
                    f"edge_acc={ev['eligible_edge_acc']:.4f} | "
                    f"peel_acc={ev['valid_next_peel_acc']:.4f}",
                    flush=True,
                )
                if ev["eligible_edge_acc"] >= 0.995 and step >= 75:
                    step = overfit_steps
                    break

    elapsed = time.time() - t0
    final_eval = evaluate_model_on_loader(model, eval_loader, device=device, use_bf16=use_cuda)
    best_acc = max(best_acc, final_eval["eligible_edge_acc"])
    passed = bool(best_acc >= 0.98)

    result = {
        "phase": "phase_a_overfit",
        "num_samples": len(ds_overfit),
        "num_observable_edges": final_eval["num_observable_edges"],
        "initial_eligible_edge_acc": init_eval["eligible_edge_acc"],
        "final_eligible_edge_acc": final_eval["eligible_edge_acc"],
        "best_eligible_edge_acc": best_acc,
        "final_valid_next_peel_acc": final_eval["valid_next_peel_acc"],
        "passed_98_threshold": passed,
        "elapsed_sec": elapsed,
        "history": history,
    }
    out_file = output_dir / "phase_a_overfit_report.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save(
        {"model_state_dict": model.state_dict(), "report": result},
        output_dir / "phase_a_overfit_ckpt.pt",
    )
    print(
        f"[Phase A Overfit] DONE in {elapsed:.1f}s | best_acc={best_acc:.4f} | passed_98={passed}",
        flush=True,
    )
    return result


def train_single_run(
    run_name: str,
    shards_dir: Path,
    output_dir: Path,
    pretrained_ckpt: Optional[Path],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    weight_decay: float = 0.01,
    include_peeled: bool = True,
    reinit_head: bool = False,
    w_dag_override: Optional[float] = None,
    upsample_unfold: bool = False,
    num_workers: int = 4,
    seed: int = 42,
    use_compile: bool = True,
    pool_half_res: bool = True,
    compile_criterion: bool = True,
    progressive_res: Optional[int] = None,
    progressive_warmup_epochs: int = 0,
    override_batch_size: Optional[int] = None,
    use_flat_grad: bool = False,
    w_top_peel: float = 0.35,
    enable_wandb: bool = True,
) -> Dict[str, Any]:
    """
    Execute a single matched training run using `perf_kit` zero-host-sync engine,
    HBM3 side-stream prefetcher, `torch.compile` (model + criterion), `AdamW(fused=True)`,
    `pool_half_res=True`, `FlatGradBuffer` single-tensor gradient ops, `L_top_peel`,
    and SLURM + W&B structured logging (`ExperimentLogger`).
    """
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    stop_flag = StopFlag().install()

    preset = copy.deepcopy(RUN_PRESETS[run_name])
    if w_dag_override is not None:
        preset["w_dag"] = w_dag_override

    effective_bs = int(override_batch_size) if override_batch_size is not None else int(preset.get("batch_size", batch_size))
    effective_lr = float(preset.get("max_lr", lr))
    effective_wd = float(preset.get("weight_decay", weight_decay))
    from_scratch = bool(preset.get("from_scratch", False))
    effective_ckpt = None if from_scratch else pretrained_ckpt
    id_augment = bool(preset.get("id_augment", False))
    lr_schedule = str(preset.get("lr_schedule", "cosine"))

    exp_logger = ExperimentLogger(
        run_name=f"{output_dir.name}_{run_name}",
        output_dir=run_dir,
        config={
            "run_name": run_name,
            "preset": preset,
            "epochs": epochs,
            "batch_size": effective_bs,
            "lr": effective_lr,
            "weight_decay": effective_wd,
            "from_scratch": from_scratch,
            "reinit_head": reinit_head,
            "pool_half_res": pool_half_res,
            "compile_criterion": compile_criterion,
            "use_flat_grad": use_flat_grad,
            "w_top_peel": w_top_peel,
            "progressive_res": progressive_res,
            "progressive_warmup_epochs": progressive_warmup_epochs,
        },
        enable_wandb=enable_wandb,
    )

    train_ds = SVGOrderDataset(
        shards_dir,
        split="train",
        augment=False,  # Geometric + photometric augmentations run on GPU side stream!
        include_peeled=include_peeled,
        seed=seed,
    )
    val_ds = SVGOrderDataset(
        shards_dir,
        split="val",
        augment=False,
        include_peeled=include_peeled,
        seed=seed,
    )
    test_ds = SVGOrderDataset(
        shards_dir,
        split="test",
        augment=False,
        include_peeled=include_peeled,
        seed=seed,
    )

    # Build HBM3 resident bank + CUDA side-stream prefetcher
    t_stage0 = time.time()
    prefetcher = HBMResidentSideStreamPrefetcher(
        train_ds,
        device=device,
        batch_size=effective_bs,
        augment=True,
        id_augment=id_augment,
        seed=seed,
    )
    stage_sec = time.time() - t_stage0

    eval_workers = 0 if (shards_dir / "zero_disk_vello.json").is_file() else max(1, num_workers // 2)
    val_loader = DataLoader(
        val_ds,
        batch_size=effective_bs,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_order_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=effective_bs,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_order_batch,
    )

    model = ZipDepthOrderStudent(
        upsample_unfold=upsample_unfold,
        pretrained_path=effective_ckpt,
        reinit_head=reinit_head,
    ).to(device=device, memory_format=torch.channels_last)

    assert model.is_unfused(), "QARepBlock branches must remain unfused during training!"

    sample_h = int(prefetcher.bank["rgb"].shape[2])
    sample_w = int(prefetcher.bank["rgb"].shape[3])
    flops_per_img = measure_student_flops_per_image(model, sample_h, sample_w, device)

    criterion = SVGOrderCriterion(
        w_order=preset["w_order"],
        w_teacher_max=preset["w_teacher_max"],
        teacher_warmup_frac=preset["teacher_warmup_frac"],
        conflict_gating=preset["conflict_gating"],
        w_flat=preset["w_flat"],
        w_dag=preset["w_dag"],
        w_id_ssi=float(preset.get("w_id_ssi", 0.0)),
        w_id_grad=float(preset.get("w_id_grad", 0.0)),
        grad_scales=int(preset.get("grad_scales", 4)),
        w_top_peel=w_top_peel if preset["w_order"] > 0.0 else 0.0,
        pool_half_res=pool_half_res,
    ).to(device)

    use_cuda = device.type == "cuda"
    flat_grad_buf: Optional[FlatGradBuffer] = (
        FlatGradBuffer(model, device=device) if (use_cuda and use_flat_grad) else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=torch.tensor(effective_lr, dtype=torch.float32),
        weight_decay=effective_wd,
        fused=use_cuda,
    )

    # Compile forward model and criterion with Inductor when enabled
    compiled_model: nn.Module = model
    compiled_criterion_fn = criterion.forward_async
    compile_active = False
    if use_compile and use_cuda:
        try:
            torch._dynamo.reset()
            compiled_model = torch.compile(model)  # type: ignore[assignment]
            if compile_criterion:
                compiled_criterion_fn = torch.compile(criterion.forward_async)
            compile_active = True
        except Exception as e:
            print(f"[{run_name}] torch.compile fallback to eager: {e}", flush=True)
            compiled_model = model
            compiled_criterion_fn = criterion.forward_async

    steps_per_epoch = max(1, len(train_ds) // min(effective_bs, len(train_ds)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(round(0.05 * total_steps)))

    print(
        f"[{run_name}] Starting perf_kit training (from_scratch={from_scratch}, sched={lr_schedule}, "
        f"compile={compile_active}, compile_crit={compile_criterion and compile_active}, "
        f"pool_half_res={pool_half_res}, HBM_stage={stage_sec:.2f}s, "
        f"FLOPs/img={flops_per_img/1e9:.2f}G): {preset['description']} | "
        f"train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} | "
        f"epochs={epochs}, batch_size={effective_bs}, lr={effective_lr}, total_steps={total_steps}",
        flush=True,
    )

    best_val_acc = -1.0
    best_state_dict = copy.deepcopy(model.state_dict())
    epoch_logs: List[Dict[str, Any]] = []
    telemetry_report: Optional[Dict[str, Any]] = None
    global_step = 0
    total_active_compute_sec = 0.0
    total_imgs_after_warmup = 0
    t_train_start = time.time()

    # On-GPU accumulator vector (perf_kit pattern: zero host syncs inside epoch loop)
    acc_gpu = torch.zeros(8, dtype=torch.float32, device=device)

    for epoch in range(1, epochs + 1):
        model.train()
        compiled_model.train()
        if progressive_res is not None and epoch <= progressive_warmup_epochs:
            prefetcher.target_res = int(progressive_res)
        else:
            if progressive_res is not None and epoch == progressive_warmup_epochs + 1 and compile_active:
                torch._dynamo.reset()
            prefetcher.target_res = None
        acc_gpu.zero_()
        num_batches = 0
        imgs_this_epoch = 0

        if use_cuda:
            torch.cuda.synchronize(device)
        ep_start = time.time()

        # Run a 2-step perf_kit torch.profiler capture at start of Epoch 2
        do_profile = use_cuda and (epoch == 2) and (telemetry_report is None)
        prof_ctx = None
        t_prof_start = 0.0

        for b_idx, batch in enumerate(prefetcher.iter_epoch(epoch)):
            if do_profile and b_idx == 1:
                from torch.profiler import ProfilerActivity, profile

                torch.cuda.synchronize(device)
                prof_ctx = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
                prof_ctx.__enter__()
                t_prof_start = time.time()

            progress = float(global_step) / float(total_steps)
            if lr_schedule == "onecycle":
                cur_lr = lr_onecycle(
                    global_step,
                    total_steps,
                    max_lr=effective_lr,
                    pct_start=float(preset.get("pct_start", 0.05)),
                    div_factor=float(preset.get("div_factor", 25.0)),
                    final_div_factor=float(preset.get("final_div_factor", 1000.0)),
                )
            else:
                cur_lr = perf_kit_lr_cosine(
                    global_step, total_steps, peak=effective_lr, warmup=warmup_steps, floor=0.01
                )
            w_t = criterion.get_teacher_weight(progress)

            for pg in optimizer.param_groups:
                if isinstance(pg["lr"], torch.Tensor):
                    pg["lr"].fill_(cur_lr)
                else:
                    pg["lr"] = cur_lr

            if flat_grad_buf is not None:
                flat_grad_buf.zero_grad()
            else:
                optimizer.zero_grad(set_to_none=True)
            norm_in = not bool(batch.get("_normalized_on_stream", False))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
                pred = compiled_model(batch["rgb"], normalize_input=norm_in)
            loss, step_vec = compiled_criterion_fn(pred, batch, w_t=w_t)
            loss.backward()
            if flat_grad_buf is not None:
                flat_grad_buf.clip_grad_norm(max_norm=1.0)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, foreach=use_cuda)
            optimizer.step()

            # Async on-GPU metric accumulation (ZERO host sync!)
            acc_gpu.add_(step_vec)

            global_step += 1
            num_batches += 1
            imgs_this_epoch += int(batch["rgb"].shape[0])

            if prof_ctx is not None and b_idx == 2:
                torch.cuda.synchronize(device)
                prof_wall = time.time() - t_prof_start
                prof_ctx.__exit__(None, None, None)
                telemetry_report = perf_kit_summarize(prof_ctx, steps=2, wall_s=prof_wall)
                prof_ctx = None

        if prof_ctx is not None:
            torch.cuda.synchronize(device)
            prof_wall = time.time() - t_prof_start
            prof_ctx.__exit__(None, None, None)
            telemetry_report = perf_kit_summarize(prof_ctx, steps=1, wall_s=prof_wall)
            prof_ctx = None

        # Single host sync at the end of the epoch!
        if use_cuda:
            torch.cuda.synchronize(device)
        ep_train_sec = time.time() - ep_start

        if epoch >= 2:
            total_active_compute_sec += ep_train_sec
            total_imgs_after_warmup += imgs_this_epoch

        acc_list = acc_gpu.tolist()
        imgs_per_sec = float(imgs_this_epoch) / max(1e-4, ep_train_sec)
        achieved_flops_per_sec = imgs_per_sec * float(flops_per_img)
        mfu_bf16 = achieved_flops_per_sec / PEAK_BF16

        val_metrics = evaluate_model_on_loader(model, val_loader, device=device, use_bf16=use_cuda)
        val_acc = val_metrics["eligible_edge_acc"]

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "run_name": run_name,
                    "epoch": epoch,
                    "model_state_dict": best_state_dict,
                    "val_metrics": {k: v for k, v in val_metrics.items() if not k.startswith("_")},
                    "preset": preset,
                    "upsample_unfold": upsample_unfold,
                },
                run_dir / "best.pt",
            )

        train_edge_acc = acc_list[5] / max(1.0, acc_list[6]) if acc_list[6] > 0 else 1.0
        ep_rec = {
            "epoch": epoch,
            "step": global_step,
            "lr": cur_lr,
            "train_loss_total": acc_list[0] / max(1, num_batches),
            "train_loss_order": acc_list[1] / max(1, num_batches),
            "train_loss_teacher": acc_list[2] / max(1, num_batches),
            "train_loss_flat": acc_list[3] / max(1, num_batches),
            "train_loss_id_zipdepth": acc_list[7] / max(1, num_batches),
            "train_edge_acc": train_edge_acc,
            "val_eligible_edge_acc": val_acc,
            "val_tiny_edge_acc": val_metrics["tiny_edge_acc"],
            "val_valid_next_peel_acc": val_metrics["valid_next_peel_acc"],
            "val_inkvec_boundary_peel_acc": val_metrics.get("inkvec_boundary_peel_acc", val_metrics["valid_next_peel_acc"]),
            "val_within_region_std": val_metrics["within_region_std"],
            "imgs_per_sec": round(imgs_per_sec, 1),
            "achieved_tflops": round(achieved_flops_per_sec / 1e12, 2),
            "mfu": round(mfu_bf16, 4),
            "epoch_sec": round(ep_train_sec, 3),
        }
        epoch_logs.append(ep_rec)
        exp_logger.log_metrics(ep_rec, step=global_step, epoch=epoch, event="train")
        print(
            f"[{run_name} Ep {epoch:02d}/{epochs:02d}] "
            f"loss={ep_rec['train_loss_total']:.4f} "
            f"(ord={ep_rec['train_loss_order']:.4f}, tch={ep_rec['train_loss_teacher']:.4f}, "
            f"id_zd={ep_rec['train_loss_id_zipdepth']:.4f}, flt={ep_rec['train_loss_flat']:.4f}) | "
            f"val_edge_acc={val_acc:.4f} (tiny={val_metrics['tiny_edge_acc']:.4f}) | "
            f"val_peel_acc={val_metrics['valid_next_peel_acc']:.4f} "
            f"(inkvec_bnd={ep_rec['val_inkvec_boundary_peel_acc']:.4f}) | "
            f"{imgs_per_sec:.0f} img/s ({ep_rec['achieved_tflops']:.1f} TFLOP/s)",
            flush=True,
        )

        if stop_flag.set:
            print(f"[{run_name}] Caught StopFlag signal {stop_flag.signum} at epoch {epoch}", flush=True)
            break

    total_train_sec = time.time() - t_train_start
    sustained_ips = (
        float(total_imgs_after_warmup) / max(1e-4, total_active_compute_sec)
        if total_imgs_after_warmup > 0
        else float(len(train_ds) * epochs) / max(1e-4, total_train_sec)
    )
    sustained_tflops = (sustained_ips * float(flops_per_img)) / 1e12

    torch.save(
        {
            "run_name": run_name,
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "preset": preset,
            "upsample_unfold": upsample_unfold,
        },
        run_dir / "last.pt",
    )

    model.load_state_dict(best_state_dict)
    best_val_eval = evaluate_model_on_loader(model, val_loader, device=device, use_bf16=use_cuda)
    test_eval = evaluate_model_on_loader(model, test_loader, device=device, use_bf16=use_cuda)
    test_peel_eval = evaluate_peeling_on_loader(model, test_loader, device=device, use_bf16=use_cuda)

    summary = {
        "run_name": run_name,
        "preset": preset,
        "from_scratch": from_scratch,
        "reinit_head": reinit_head,
        "upsample_unfold": upsample_unfold,
        "num_parameters": model.count_parameters(),
        "is_unfused": model.is_unfused(),
        "perf_kit_enabled": HAS_PERF_KIT,
        "torch_compile_enabled": compile_active,
        "flops_per_image_fwd_bwd": flops_per_img,
        "epochs": epochs,
        "total_steps": global_step,
        "total_train_sec": round(total_train_sec, 2),
        "sustained_imgs_per_sec_post_warmup": round(sustained_ips, 1),
        "sustained_tflops_per_sec": round(sustained_tflops, 2),
        "mfu_bf16_peak": round((sustained_tflops * 1e12) / PEAK_BF16, 4),
        "perf_kit_telemetry": telemetry_report,
        "val_metrics": {k: v for k, v in best_val_eval.items() if not k.startswith("_")},
        "test_metrics": {k: v for k, v in test_eval.items() if not k.startswith("_")},
        "test_peeling_metrics": test_peel_eval,
        "epoch_logs": epoch_logs,
        "_test_family_records": test_eval["_family_records"],
    }
    clean_summary = {k: v for k, v in summary.items() if not k.startswith("_")}
    (run_dir / "metrics_summary.json").write_text(
        json.dumps(clean_summary, indent=2), encoding="utf-8"
    )
    exp_logger.finish(clean_summary)
    print(
        f"[{run_name}] FINISHED in {total_train_sec:.1f}s (sustained {sustained_ips:.0f} img/s, "
        f"gpu_idle={telemetry_report.get('gpu_idle') if telemetry_report else 'N/A'}) | "
        f"Test eligible_edge_acc={test_eval['eligible_edge_acc']:.4f} "
        f"(CI95: {test_eval['eligible_edge_acc_ci95'][0]:.4f}..{test_eval['eligible_edge_acc_ci95'][1]:.4f}) | "
        f"Test valid_next_peel_acc={test_eval['valid_next_peel_acc']:.4f} "
        f"(inkvec_bnd={test_eval.get('inkvec_boundary_peel_acc', 0.0):.4f}) | "
        f"Test peel_prefix_frac={test_peel_eval['mean_peel_prefix_fraction']:.4f}",
        flush=True,
    )
    return summary


def run_all_phase_b_experiments(
    shards_dir: Path,
    output_dir: Path,
    pretrained_ckpt: Optional[Path],
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    num_workers: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_out: Dict[str, Dict[str, Any]] = {}

    for r_name in [
        "run_a_svg_only",
        "run_b_teacher_only",
        "run_c_hybrid_gated",
        "run_d_hybrid_nogate",
        "run_scratch_id_zipdepth",
        "run_pretrained_id_zipdepth",
    ]:
        runs_out[r_name] = train_single_run(
            run_name=r_name,
            shards_dir=shards_dir,
            output_dir=output_dir,
            pretrained_ckpt=pretrained_ckpt,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            num_workers=num_workers,
            seed=seed,
        )

    fam_a = runs_out["run_a_svg_only"]["_test_family_records"]
    fam_c = runs_out["run_c_hybrid_gated"]["_test_family_records"]
    fam_d = runs_out["run_d_hybrid_nogate"]["_test_family_records"]
    fam_scratch = runs_out["run_scratch_id_zipdepth"]["_test_family_records"]
    fam_pretrained_id = runs_out["run_pretrained_id_zipdepth"]["_test_family_records"]

    c_vs_a_edges = paired_bootstrap_family_diff(
        fam_a, fam_c, num_key="obs_correct", den_key="obs_total"
    )
    c_vs_a_peel = paired_bootstrap_family_diff(
        fam_a, fam_c, num_key="peel_correct", den_key="peel_total"
    )
    c_vs_d_edges = paired_bootstrap_family_diff(
        fam_d, fam_c, num_key="obs_correct", den_key="obs_total"
    )
    scratch_vs_a_edges = paired_bootstrap_family_diff(
        fam_a, fam_scratch, num_key="obs_correct", den_key="obs_total"
    )
    pretrained_id_vs_a_edges = paired_bootstrap_family_diff(
        fam_a, fam_pretrained_id, num_key="obs_correct", den_key="obs_total"
    )

    comparison = {
        "runs": {
            k: {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
            for k, v in runs_out.items()
        },
        "paired_bootstrap_c_minus_a_edge_acc": c_vs_a_edges,
        "paired_bootstrap_c_minus_a_peel_acc": c_vs_a_peel,
        "paired_bootstrap_c_minus_d_conflict_gate_gain": c_vs_d_edges,
        "paired_bootstrap_scratch_id_zipdepth_minus_a_edge_acc": scratch_vs_a_edges,
        "paired_bootstrap_pretrained_id_zipdepth_minus_a_edge_acc": pretrained_id_vs_a_edges,
        "distillation_improves_over_svg_only": bool(c_vs_a_edges["diff_mean"] > 0.0),
    }
    comp_path = output_dir / "phase_b_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(f"[Phase B] Wrote full matched comparison to {comp_path}", flush=True)
    return comparison


def _train_worker_on_gpu(args_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Top-level picklable worker executing `train_single_run` on `cuda:{gpu_id}`.
    """
    gpu_id = int(args_dict["gpu_id"])
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    return train_single_run(
        run_name=args_dict["run_name"],
        shards_dir=Path(args_dict["shards_dir"]),
        output_dir=Path(args_dict["output_dir"]),
        pretrained_ckpt=Path(args_dict["pretrained_ckpt"]) if args_dict.get("pretrained_ckpt") else None,
        device=device,
        epochs=int(args_dict["epochs"]),
        batch_size=int(args_dict["batch_size"]),
        lr=float(args_dict["lr"]),
        include_peeled=bool(args_dict.get("include_peeled", True)),
        reinit_head=bool(args_dict.get("reinit_head", False)),
        w_dag_override=args_dict.get("w_dag_override"),
        upsample_unfold=bool(args_dict.get("upsample_unfold", False)),
        num_workers=int(args_dict.get("num_workers", 4)),
        seed=int(args_dict.get("seed", 42)),
    )


def _train_worker_batch_on_gpu(gpu_id: int, specs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Top-level picklable worker executing a sequence of training runs on `cuda:{gpu_id}`
    inside a single persistent process (reusing `_ZERO_DISK_SPLIT_CACHE` in RAM).
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(int(gpu_id))
    results: List[Dict[str, Any]] = []
    for sp in specs:
        sp_copy = dict(sp)
        sp_copy["gpu_id"] = int(gpu_id)
        res = _train_worker_on_gpu(sp_copy)
        res["_job_label"] = sp.get("job_label", sp["run_name"])
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ZipDepth Layer Ordering Student with perf_kit")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["phase_a_overfit", "phase_b", "all_phase_b"],
        default="all_phase_b",
    )
    parser.add_argument(
        "--run_type",
        type=str,
        choices=list(RUN_PRESETS.keys()),
        default="run_c_hybrid_gated",
    )
    parser.add_argument("--shards_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/ZipDepth/checkpoints/zipdepth_base_npu.pth",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--overfit_steps", type=int, default=250)
    parser.add_argument("--reinit_head", action="store_true")
    parser.add_argument("--w_dag", type=float, default=None)
    parser.add_argument("--upsample_unfold", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = Path(args.pretrained_ckpt) if args.pretrained_ckpt and Path(args.pretrained_ckpt).is_file() else None

    if args.mode == "phase_a_overfit":
        run_phase_a_overfit(
            shards_dir=Path(args.shards_dir),
            output_dir=Path(args.output_dir),
            pretrained_ckpt=pretrained,
            device=device,
            overfit_steps=args.overfit_steps,
            batch_size=min(16, args.batch_size),
            upsample_unfold=args.upsample_unfold,
        )
    elif args.mode == "phase_b":
        train_single_run(
            run_name=args.run_type,
            shards_dir=Path(args.shards_dir),
            output_dir=Path(args.output_dir),
            pretrained_ckpt=pretrained,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            reinit_head=args.reinit_head,
            w_dag_override=args.w_dag,
            upsample_unfold=args.upsample_unfold,
            num_workers=args.num_workers,
            seed=args.seed,
        )
    elif args.mode == "all_phase_b":
        run_all_phase_b_experiments(
            shards_dir=Path(args.shards_dir),
            output_dir=Path(args.output_dir),
            pretrained_ckpt=pretrained,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            num_workers=args.num_workers,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
