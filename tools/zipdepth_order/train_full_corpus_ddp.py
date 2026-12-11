#!/usr/bin/env python3
"""
Full-Corpus Multi-GPU Progressive DDP Trainer (`train_full_corpus_ddp.py`)
==========================================================================
Streams the full multi-million-row kept SVG corpus (`svg-stack.kept.parquet`,
`svg-icons.kept.parquet`, `svg-emoji.kept.parquet`, optional `svg-diagrams.kept.parquet`,
plus `data_manifest.jsonl` train split) with zero leakage against the held-out `val` and
`test` splits.

Architecture on half a GH200 node (`2x GH200`, 144 CPUs, ~240 GB LPDDR5X):
  - Epoch 1 (@256x256): Rank-sharded streaming chunks (`chunk_size` SVGs -> Vello-CUDA DLPack
    at `384x384`) compress labels with parallel `zlib(level=1)` into Grace LPDDR5X RAM
    (`~52 KB/sample`, `~28 GB/rank` for 550k SVGs) while immediately training on each chunk.
    `VelloCudaRenderer` is reset every 16k SVGs so scene buffers stay `< 0.5 GB`.
  - Epochs 2..6 (@256x256, ~4,873 img/s) & Epochs 7..10 (@384x384, ~2,080 img/s):
    Multi-threaded Grace-RAM decompression feeds `16,384`-sample HBM3 banks over NVLink-C2C
    with zero XML/Vello overhead, compiled end-to-end (`Opt 4c/5a`, `DDP(gradient_as_bucket_view=True)`).
  - Rank 0 evaluates the exact held-out `val` split (269 SVGs) every epoch, logs live metrics to
    W&B + JSONL, checkpoints `best.pt` / `last.pt`, and exports fused FP32/FP16 artifacts.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from functools import partial

from evaluate_order import evaluate_model_on_loader
from evaluate_peeling import evaluate_peeling_on_loader
from export_order import export_and_verify_student
from order_losses import (
    SVGOrderCriterion, compute_flat_loss, compute_order_loss_branchless, pool_region_scores,
    valid_foreground_norm,
)
from pixel_grouping_score import grouping_by_value
from prepare_svgs import compute_family_id
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from train_order import (
    HBMResidentSideStreamPrefetcher,
    PEAK_BF16,
    StopFlag,
    measure_student_flops_per_image,
    perf_kit_lr_cosine,
    seed_everything,
)
from vello_zerodisk import (
    build_zero_disk_samples_from_records,
    reset_vello_cuda_renderer,
)
from wandb_logger import ExperimentLogger
from zipdepth_order import ZipDepthOrderStudent


_UNSUPPORTED_SUBSTRS = ("<filter", "<foreignObject", "<image", "mix-blend-mode")


def peel_epoch_lr(chunk_index, batch_index, num_chunks, num_batches, peak_lr):
    """Decay across the corpus pass, regardless of how many states each SVG yields."""
    progress = (chunk_index + batch_index / num_batches) / num_chunks
    warmup = 0.03
    if progress < warmup:
        first_step = 1 / (num_chunks * num_batches)
        return peak_lr * min(1.0, max(progress, first_step) / warmup)
    phase = (progress - warmup) / (1 - warmup)
    return peak_lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * phase)))


class DepthAnythingPeel(torch.nn.Module):
    """Use the pretrained DINOv2 and DPT weights for SVG peel scoring."""

    def __init__(self, checkpoint):
        super().__init__()
        from transformers import DepthAnythingForDepthEstimation

        self.network = DepthAnythingForDepthEstimation.from_pretrained(
            checkpoint, local_files_only=True
        )
        self.network.head.activation2 = torch.nn.Identity()
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)

    def forward(self, rgb, normalize_input=True):
        if normalize_input:
            rgb = (rgb - self.mean) / self.std
        h, w = rgb.shape[-2:]
        patch = self.network.config.patch_size
        size = (math.ceil(h / patch) * patch, math.ceil(w / patch) * patch)
        if size != (h, w):
            rgb = torch.nn.functional.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
        scores = self.network(pixel_values=rgb).predicted_depth[:, None]
        if size != (h, w):
            scores = torch.nn.functional.interpolate(scores, size=(h, w), mode="bilinear", align_corners=False)
        return scores


def next_peel_objective(pred, batch, rank_overlaps=False):
    """Maximize the total probability assigned to any currently removable region."""
    scores, support, _ = pool_region_scores(
        pred[:, 0].float(), batch["owner_id"], batch["valid_mask"], batch["boundary_mask"],
        max_ops=batch["valid_top_mask"].shape[1],
    )
    top = support & batch["valid_top_mask"]
    active = top.any(dim=1)
    all_scores = scores.masked_fill(~support, -1e4)
    top_scores = scores.masked_fill(~top, -1e4)
    loss = (all_scores.logsumexp(1) - top_scores.logsumexp(1)).masked_fill(~active, 0)
    loss = loss.sum() / active.sum().clamp_min(1)
    picked = top.gather(1, all_scores.argmax(1, keepdim=True)).sum().float()
    ordering = loss.detach() * 0
    if rank_overlaps:
        ordering, _, _, _, _ = compute_order_loss_branchless(
            pred[:, 0].float(), scores, support, batch["observable_edges"],
            batch["edge_valid"], batch["edge_weights"],
        )
        loss = loss + ordering
    zero = loss.detach() * 0
    return loss, torch.stack((loss.detach(), ordering.detach(), zero, zero, zero, picked, active.sum().float()))


def pairwise_objective(pred, batch, rank_overlaps=True, w_flat=0.5):
    """Order where it is visible, and one value per shape; no top-layer term.

    The ordering term is the trainer's own smooth pairwise ranking on shape means
    (`compute_order_loss_branchless`: a logistic loss on the difference of the two means,
    weighted per pair). The second term pulls every visible pixel of a shape to that shape's
    mean. A shape cut in two by another keeps one id, so its separate pieces are pulled to
    one value: that is what lets "same value" stand for "same shape" when grouping.

    Scores are first brought to zero mean and unit spread over each picture's foreground, as
    `SVGOrderCriterion` does and as the validation scores are computed. Both terms are then
    free of the output scale, so two networks with different raw ranges get the same loss.
    """
    max_ops = batch["valid_top_mask"].shape[1]
    foreground = batch["valid_mask"].bool() & (batch["owner_id"] >= 0) & (batch["owner_id"] < max_ops)
    norm, _ = valid_foreground_norm(pred[:, 0].float(), foreground)
    scores, support, _ = pool_region_scores(
        norm, batch["owner_id"], batch["valid_mask"], batch["boundary_mask"], max_ops=max_ops,
    )
    ordering, _, _, correct, active = compute_order_loss_branchless(
        norm, scores, support, batch["observable_edges"], batch["edge_valid"], batch["edge_weights"],
    )
    flat = compute_flat_loss(
        norm, scores, support, batch["owner_id"], batch["valid_mask"], batch["boundary_mask"],
        max_ops=max_ops,
    )
    loss = ordering + w_flat * flat
    zero = loss.detach() * 0
    return loss, torch.stack((loss.detach(), ordering.detach(), flat.detach(), zero, zero, correct, active))


def freeze_parameters_without_gradient(model, device, size=224):
    """Switch off gradients for weights the score does not depend on, and return their names.

    Pretrained networks carry weights for paths this task never runs (a mask token, a sky
    head). DDP otherwise has to search the graph for them at every step
    (`find_unused_parameters`); frozen, they need no search.
    """
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        probe = torch.zeros(1, 3, size, size, device=device)
        model(probe, normalize_input=False).float().sum().backward()
    unused = [name for name, parameter in model.named_parameters()
              if parameter.requires_grad and parameter.grad is None]
    names = set(unused)
    for name, parameter in model.named_parameters():
        if name in names:
            parameter.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return unused


@torch.inference_mode()
def save_validation_preview(model, samples, device, path: Path) -> None:
    """Render fixed validation examples with bright pixels nearer the front."""
    rgb = torch.stack([sample["rgb"] for sample in samples])
    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        scores = model(rgb.to(device), normalize_input=True)
    scores = scores.reshape(len(samples), *rgb.shape[-2:]).float().cpu().numpy()
    tile = 192
    sheet = Image.new("RGB", (3 * tile, 22 + len(samples) * (tile + 19)), "#18212b")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(("Input SVG", "True layer order", "Predicted order")):
        draw.text((col * tile + 5, 4), label, fill="white")
    for row, (sample, prediction) in enumerate(zip(samples, scores)):
        y = 22 + row * (tile + 19)
        draw.text((5, y), f"Validation {row + 1} / {sample['domain']}", fill="white")
        valid = sample["valid_mask"].numpy()
        owner = sample["owner_id"].numpy()
        panels = [Image.fromarray((rgb[row].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))]
        for order in (owner, prediction):
            heat = np.full(valid.shape, 20, dtype=np.uint8)
            finite = valid & np.isfinite(order)
            if finite.any():
                low, high = np.percentile(order[finite], (0, 100) if order is owner else (2, 98))
                heat[finite] = (
                    55 + 200 * np.clip((order[finite] - low) / max(high - low, 1e-6), 0, 1)
                ).astype(np.uint8)
            panels.append(Image.fromarray(heat).convert("RGB"))
        for col, panel in enumerate(panels):
            sheet.paste(panel.resize((tile, tile)), (col * tile, y + 19))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def _fast_svg_ok(svg_str: Optional[str]) -> bool:
    if not svg_str or "<svg" not in svg_str:
        return False
    return not any(tok in svg_str for tok in _UNSUPPORTED_SUBSTRS)


def compress_sample_for_ram(s: Dict[str, Any]) -> Dict[str, Any]:
    """Compress heavy image/mask tensors into compact zlib bytes (~52 KB/sample)."""
    owner_i8 = s["owner_id"].numpy().astype(np.int8, copy=False)
    return {
        "H": int(s["H"]),
        "W": int(s["W"]),
        "num_ops": int(s["num_ops"]),
        "rgb_z": zlib.compress(s["rgb"].numpy().tobytes(), level=1),
        "owner_z": zlib.compress(owner_i8.tobytes(), level=1),
        "valid_z": zlib.compress(s["valid_mask_packed"].numpy().tobytes(), level=1),
        "bound_z": zlib.compress(s["boundary_mask_packed"].numpy().tobytes(), level=1),
        "observable_edges": s["observable_edges"].numpy().astype(np.int16, copy=True),
        "observable_edge_weights": s["observable_edge_weights"].numpy().astype(np.float32, copy=True),
        "boundary_pairs": s["boundary_pairs"].numpy().astype(np.int16, copy=True),
        "dag_levels": s["dag_levels"].numpy().astype(np.float16, copy=True),
        "valid_top_layers": s["valid_top_layers"].numpy().astype(np.int16, copy=True),
    }


def decompress_sample_from_ram(c: Dict[str, Any]) -> Dict[str, Any]:
    """Restore a compressed sample dict cleanly for `HBMResidentSideStreamPrefetcher.load_samples`."""
    H = int(c["H"])
    W = int(c["W"])
    rgb_np = np.frombuffer(zlib.decompress(c["rgb_z"]), dtype=np.uint8).reshape(H, W, 3).copy()
    owner_np = np.frombuffer(zlib.decompress(c["owner_z"]), dtype=np.int8).reshape(H, W).astype(np.int16)
    valid_p = np.frombuffer(zlib.decompress(c["valid_z"]), dtype=np.uint8).copy()
    bound_p = np.frombuffer(zlib.decompress(c["bound_z"]), dtype=np.uint8).copy()
    return {
        "H": H,
        "W": W,
        "num_ops": int(c["num_ops"]),
        "rgb": torch.from_numpy(rgb_np),
        "owner_id": torch.from_numpy(owner_np),
        "valid_mask_packed": torch.from_numpy(valid_p),
        "boundary_mask_packed": torch.from_numpy(bound_p),
        "observable_edges": torch.from_numpy(c["observable_edges"]),
        "observable_edge_weights": torch.from_numpy(c["observable_edge_weights"]),
        "boundary_pairs": torch.from_numpy(c["boundary_pairs"]),
        "dag_levels": torch.from_numpy(c["dag_levels"].astype(np.float32)),
        "valid_top_layers": torch.from_numpy(c["valid_top_layers"]),
    }


def load_leakage_guards(manifest_path: Path) -> Tuple[Set[str], Set[str], List[Dict[str, Any]]]:
    """
    Collect blocked `source_hash` values from held-out `val` and `test` records plus
    all clean `train` records from `data_manifest.jsonl`.
    """
    blocked_hashes: Set[str] = set()
    blocked_families: Set[str] = set()
    train_manifest_recs: List[Dict[str, Any]] = []

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Held-out manifest is required: {manifest_path}")
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                sp = rec.get("split", "train")
                if sp in ("val", "test"):
                    if rec.get("source_hash"):
                        blocked_hashes.add(str(rec["source_hash"]))
                    if rec.get("family_id"):
                        blocked_families.add(str(rec["family_id"]))
                elif sp == "train":
                    train_manifest_recs.append(rec)

    return blocked_hashes, blocked_families, train_manifest_recs


def gather_rank_svg_records(
    rank: int,
    world_size: int,
    filtered_dir: Path,
    manifest_path: Path,
    max_ops: int = 64,
    include_diagrams: bool = True,
    max_records_per_source: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Reads the kept parquet tables cleanly via Arrow and returns this rank's sharded
    list of SVG record dicts with zero leakage against held-out `val`/`test` splits.
    """
    import pyarrow.parquet as pq

    blocked_hashes, blocked_families, train_manifest_recs = load_leakage_guards(manifest_path)
    seen_hashes: Set[str] = set()

    def held_out(source_hash: str, family_id: str) -> bool:
        return (source_hash in blocked_hashes or source_hash[:16] in blocked_hashes
                or family_id in blocked_families)

    local_recs: List[Dict[str, Any]] = []
    global_idx = 0

    for rec in train_manifest_recs:
        source_hash = str(rec.get("source_hash", ""))
        if held_out(source_hash, str(rec.get("family_id", ""))):
            continue
        if source_hash:
            seen_hashes.add(source_hash)
        if (global_idx % world_size) == rank:
            local_recs.append(rec)
        global_idx += 1

    parquet_sources = [
        ("svg-stack", "svg-stack.kept.parquet"),
        ("svg-icons", "svg-icons.kept.parquet"),
        ("svg-emoji", "svg-emoji.kept.parquet"),
    ]
    if include_diagrams:
        parquet_sources.append(("svg-diagrams", "svg-diagrams.kept.parquet"))

    for src_name, pq_name in parquet_sources:
        pq_path = filtered_dir / pq_name
        if not pq_path.is_file():
            continue
        parquet = pq.ParquetFile(pq_path)
        taken_src = 0
        row_cursor = 0
        for batch in parquet.iter_batches(batch_size=1024, columns=["Filename", "Svg", "n_elements"]):
            rows = zip(batch.column("Filename").to_pylist(),
                       batch.column("Svg").to_pylist(),
                       batch.column("n_elements").to_pylist())
            for offset, (filename, svg_str, nel) in enumerate(rows):
                if max_records_per_source is not None and taken_src >= max_records_per_source:
                    break
                r_idx = row_cursor + offset
                if nel is not None and (nel < 2 or nel > max_ops):
                    continue
                if not _fast_svg_ok(svg_str):
                    continue
                h_full = hashlib.sha256(svg_str.encode("utf-8")).hexdigest()
                if h_full in seen_hashes or h_full[:16] in seen_hashes:
                    continue
                fn = str(filename or f"{r_idx}.svg")
                try:
                    family_id = compute_family_id(svg_str, source_name=src_name, filename=fn)
                except (ValueError, TypeError, AttributeError, etree.XMLSyntaxError):
                    continue
                if held_out(h_full, family_id):
                    continue
                seen_hashes.add(h_full)
                taken_src += 1
                if (global_idx % world_size) == rank:
                    local_recs.append(
                        {
                            "source_id": f"{src_name}_r{r_idx}",
                            "family_id": family_id,
                            "split": "train",
                            "domain": src_name,
                            "source_hash": h_full,
                            "is_peeled": False,
                            "peel_depth": 0,
                            "svg_text": svg_str,
                            "_fn": fn,
                        }
                    )
                global_idx += 1
            row_cursor += batch.num_rows
            if max_records_per_source is not None and taken_src >= max_records_per_source:
                break
        del parquet
        gc.collect()

    return local_recs, global_idx


def _ram_bytes_used(store: List[Dict[str, Any]]) -> int:
    tot = 0
    for c in store:
        tot += (
            len(c["rgb_z"])
            + len(c["owner_z"])
            + len(c["valid_z"])
            + len(c["bound_z"])
            + c["observable_edges"].nbytes
            + c["observable_edge_weights"].nbytes
            + c["boundary_pairs"].nbytes
            + c["dag_levels"].nbytes
            + c["valid_top_layers"].nbytes
        )
    return tot


def _sync_min_int(val: int, device: torch.device) -> int:
    t = torch.tensor([int(val)], dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def _train_worker(
    rank: int,
    world_size: int,
    args_dict: Dict[str, Any],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args_dict["master_port"])
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    device = torch.device("cuda", rank)
    seed_everything(int(args_dict["seed"]) + rank)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    stop_flag = StopFlag().install()

    out_dir = Path(args_dict["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = Path(args_dict["shards_dir"])
    filtered_dir = Path(args_dict["filtered_dir"])
    manifest_path = Path(args_dict["manifest_path"])
    pretrained_ckpt = Path(args_dict["pretrained_ckpt"]) if args_dict["pretrained_ckpt"] else None
    all_peels = bool(args_dict["all_peel_states"])
    depth_anything = args_dict["depth_anything"]

    epochs = int(args_dict["epochs"])
    lowres_epochs = int(args_dict["lowres_epochs"])
    lowres_size = int(args_dict["lowres_size"])
    highres_size = int(args_dict["highres_size"])
    bs_lowres = int(args_dict["batch_size_lowres"])
    bs_highres = int(args_dict["batch_size_highres"])
    chunk_svgs = int(args_dict["chunk_svgs"])
    chunk_stage_size = int(args_dict["chunk_stage_size"])
    max_ops = int(args_dict["max_ops"])
    peak_lr = float(args_dict["lr"])
    w_top_peel = float(args_dict["w_top_peel"])
    max_ram_bytes = int(float(args_dict["max_ram_gb_per_rank"]) * (1024**3))

    if rank == 0:
        print(
            f"[FullCorpus DDP] World={world_size}x GH200 | epochs={epochs} "
            f"(ep 1..{lowres_epochs} @{lowres_size}px B={bs_lowres}/GPU, "
            f"ep {lowres_epochs+1}..{epochs} @{highres_size}px B={bs_highres}/GPU) | lr={peak_lr}",
            flush=True,
        )

    # 1. Gather rank-sharded SVG records from full corpus (zero leakage with val/test)
    t_gather0 = time.perf_counter()
    local_recs, total_global_recs = gather_rank_svg_records(
        rank=rank,
        world_size=world_size,
        filtered_dir=filtered_dir,
        manifest_path=manifest_path,
        max_ops=max_ops,
        include_diagrams=bool(args_dict["include_diagrams"]),
        max_records_per_source=args_dict["max_records_per_source"],
    )
    rng_shuf = np.random.default_rng(int(args_dict["seed"]) + rank * 131)
    shuf_order = rng_shuf.permutation(len(local_recs))
    local_recs = [local_recs[int(i)] for i in shuf_order]

    # Rank 0 loads the exact held-out val and test datasets (same 269/300 SVGs!)
    val_loader = None
    test_loader = None
    preview_samples = []
    if rank == 0:
        val_ds = SVGOrderDataset(shards_dir, split="val", augment=False)
        test_ds = SVGOrderDataset(shards_dir, split="test", augment=False)
        val_loader = DataLoader(
            val_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_order_batch
        )
        test_loader = DataLoader(
            test_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_order_batch
        )
        if not len(val_ds) or not len(test_ds):
            raise RuntimeError("The run requires nonempty held-out validation and test splits")
        preview_samples = [val_ds[int(i)] for i in np.linspace(
            0, len(val_ds) - 1, num=min(4, len(val_ds)), dtype=int
        )]
        print(
            f"[Data] Global candidate SVGs={total_global_recs:,} (local rank0={len(local_recs):,}, "
            f"gather={time.perf_counter() - t_gather0:.1f}s) | val={len(val_ds)}, test={len(test_ds)}",
            flush=True,
        )

    # 2. Initialize Model, DDP, Criterion, Optimizer, Logger
    da3_source = args_dict.get("da3_source")
    objective = args_dict.get("objective", "peel")
    architecture = "zipdepth"
    if da3_source:
        from layer_da3 import DepthAnything3Order

        base_model = DepthAnything3Order(
            da3_source, args_dict["da3_weights"], negate=bool(args_dict.get("da3_negate", True)),
        ).to(device)
        architecture = "depth_anything_3_mono_large"
        if rank == 0:
            print(f"[DA3] released weights: {base_model.load_report}", flush=True)
    elif depth_anything:
        base_model = DepthAnythingPeel(pretrained_ckpt).to(device)
        architecture = "depth_anything_v2_small"
    else:
        base_model = ZipDepthOrderStudent(
            upsample_unfold=False,
            pretrained_path=None if all_peels else pretrained_ckpt,
            reinit_head=not all_peels,
        ).to(device=device, memory_format=torch.channels_last)
    if all_peels and architecture == "zipdepth":
        checkpoint = torch.load(pretrained_ckpt, map_location="cpu", weights_only=True)
        if checkpoint.get("upsample_unfold", False):
            raise ValueError("Expected a checkpoint with the non-unfolding upsampler")
        base_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        del checkpoint

    if args_dict.get("init_checkpoint"):
        # Continue from a fine-tuned checkpoint of the same architecture (weights only).
        start = torch.load(args_dict["init_checkpoint"], map_location="cpu", weights_only=False)
        base_model.load_state_dict(start["model_state_dict"], strict=True)
        base_model.float()
        if rank == 0:
            print(f"[Init] weights from {args_dict['init_checkpoint']} "
                  f"(stored scores {start.get('val_metrics') and {k: start['val_metrics'].get(k) for k in ('eligible_edge_acc', 'valid_next_peel_acc')}})",
                  flush=True)
        del start

    flops_low = measure_student_flops_per_image(base_model, lowres_size, lowres_size, device)
    flops_high = measure_student_flops_per_image(base_model, highres_size, highres_size, device)

    pretrained_encoder = bool(da3_source) or depth_anything
    frozen_names: List[str] = []
    if pretrained_encoder:
        # The pretrained networks carry weights for paths this forward never runs (masked-image
        # pretraining, a sky head). Frozen once here, DDP needs no per-step search for them.
        frozen_names = freeze_parameters_without_gradient(base_model, device)
        if rank == 0:
            print(f"[Model] {architecture}: {sum(p.numel() for p in base_model.parameters()) / 1e6:.1f}M "
                  f"parameters, {len(frozen_names)} unused tensors frozen "
                  f"({frozen_names[:3]})", flush=True)
    if rank == 0:
        # 14.4 GFLOPs at 384 px is the fallback `measure_student_flops_per_image` returns when
        # its counter fails: every MFU figure of a run that prints it here is wrong.
        fallback = int(14.4e9 * (highres_size * highres_size) / float(384 * 384))
        print(f"[Model] forward+backward arithmetic per image at {highres_size} px: "
              f"{flops_high / 1e9:.1f} GFLOPs"
              f"{' (COUNTER FAILED: this is the ZipDepth fallback figure)' if flops_high == fallback and architecture != 'zipdepth' else ''}",
              flush=True)

    # perf_kit.pixel switches (speed only, except --bf16_trunk which changes rounding).
    pk_note = {}
    if args_dict.get("bf16_trunk") or args_dict.get("channels_last") or args_dict.get("flat_grad"):
        from perf_kit import pixel as pk_pixel
    if args_dict.get("bf16_trunk"):
        pk_note["bf16_trunk"] = pk_pixel.bf16_trunk(base_model)
    use_channels_last = bool(args_dict.get("channels_last"))
    if use_channels_last:
        pk_pixel.channels_last(base_model)
        pk_note["channels_last"] = True
    flat_grad = None
    if args_dict.get("flat_grad"):
        # All gradients in one fp32 buffer: one zero, one all-reduce and one clip per step. The
        # ranks start from the same weights and apply the same averaged gradient, which is what
        # DistributedDataParallel does, without its per-bucket hooks.
        flat_grad = pk_pixel.FlatGrad(base_model.parameters(), device)
        pk_note["flat_grad_values"] = int(flat_grad.flat.numel())
        ddp_model = base_model
    else:
        ddp_model = DDP(
            base_model,
            device_ids=[rank],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
            find_unused_parameters=False,
        )
    if rank == 0 and pk_note:
        print(f"[perf_kit.pixel] {json.dumps(pk_note)}", flush=True)
    use_compile = bool(args_dict.get("compile", True))
    fwd_model = torch.compile(ddp_model) if use_compile else ddp_model

    criterion = SVGOrderCriterion(
        w_order=1.0,
        w_teacher_max=0.0,
        w_flat=0.10,
        w_dag=0.0,
        w_top_peel=w_top_peel,
        pool_half_res=True,
    ).to(device)
    if all_peels and objective == "pairwise":
        crit_fn = partial(pairwise_objective, w_flat=float(args_dict.get("w_flat_pairwise", 0.5)))
    elif all_peels:
        crit_fn = next_peel_objective
    else:
        crit_fn = criterion.forward_async
    if use_compile:
        crit_fn = torch.compile(crit_fn)

    if pretrained_encoder:
        encoder = base_model.backbone if da3_source else base_model.network.backbone
        backbone = [p for p in encoder.parameters() if p.requires_grad]
        encoder_ids = {id(p) for p in encoder.parameters()}
        decoder = [p for p in base_model.parameters() if id(p) not in encoder_ids and p.requires_grad]
        optimizer = torch.optim.Adam([
            {"params": backbone, "lr": torch.tensor(peak_lr / 10), "lr_scale": 0.1},
            {"params": decoder, "lr": torch.tensor(peak_lr), "lr_scale": 1.0},
        ], fused=True)
    else:
        optimizer = torch.optim.AdamW(
            ddp_model.parameters(), lr=torch.tensor(peak_lr, dtype=torch.float32),
            weight_decay=1e-4, fused=True,
        )

    logger: Optional[ExperimentLogger] = None
    if rank == 0:
        logger = ExperimentLogger(
            run_name=args_dict["run_name"],
            output_dir=out_dir,
            config={
                **args_dict,
                "world_size": world_size,
                "total_candidate_svgs": total_global_recs,
                "local_rank0_candidate_svgs": len(local_recs),
                "flops_per_img_lowres": flops_low,
                "flops_per_img_highres": flops_high,
            },
            tags=["full-corpus", "2x-gh200-ddp", "progressive-256-384", "perf_kit"],
            enable_wandb=not bool(args_dict["no_wandb"]),
        )
        ep0_eval = evaluate_model_on_loader(base_model, val_loader, device=device, use_bf16=True)
        ep0_grp = grouping_by_value(base_model, val_loader, device)
        print(
            f"[Ep 00/Baseline] val_edge_acc={ep0_eval['eligible_edge_acc']:.4f} | "
            f"val_peel_acc={ep0_eval['valid_next_peel_acc']:.4f} | "
            f"inkvec_bnd={ep0_eval['inkvec_boundary_peel_acc']:.4f} | "
            f"group_ap={ep0_grp.get('group_ap')} same_colour={ep0_grp.get('group_ap_same_colour')} "
            f"(colour rule {ep0_grp.get('colour_rule_ap')}, base rate {ep0_grp.get('base_rate')}, "
            f"pairs {ep0_grp.get('pairs')}, split shapes {ep0_grp.get('split_shapes')})",
            flush=True,
        )

    half_checkpoints = bool(args_dict.get("ckpt_half", False))

    def save_checkpoint(name, val_metrics, epoch, must=True):
        """Model weights with the scores they were saved at. Half precision halves the file
        (0.7 GB for a 350M model) and is exact enough for scoring; not meant for resuming.
        Written beside the target and renamed, so a failed write (a full disk) never leaves
        half a file over the last good one. With `must` false a failure is reported and the
        run goes on: its scores are in the log either way."""
        state = base_model.state_dict()
        if half_checkpoints:
            state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
        partial_file = out_dir / (name + ".part")
        try:
            torch.save({
                "epoch": epoch, "global_step": global_step, "resolution": cur_res,
                "upsample_unfold": False, "architecture": architecture, "objective": objective,
                "half_precision": half_checkpoints,
                "model_state_dict": state, "val_metrics": val_metrics,
            }, partial_file)
            os.replace(partial_file, out_dir / name)
            return True
        except OSError as error:
            partial_file.unlink(missing_ok=True)
            if must:
                raise
            print(f"[Checkpoint] {name} NOT saved: {error!r}", flush=True)
            return False

    ram_store: List[Dict[str, Any]] = []
    pool = ThreadPoolExecutor(max_workers=int(args_dict["cpu_workers"]))
    stage_pool = ThreadPoolExecutor(max_workers=1)

    # Initial estimated global step schedule (refined to exact step count after Epoch 1)
    est_valid_per_rank = max(len(local_recs) // 2, int(len(local_recs) * 0.85))
    est_batches_low = max(1, est_valid_per_rank // bs_lowres)
    est_batches_high = max(1, est_valid_per_rank // bs_highres)
    est_total_steps = max(
        10,
        min(epochs, lowres_epochs) * est_batches_low
        + max(0, epochs - lowres_epochs) * est_batches_high,
    )
    warmup_steps = max(10, int(0.03 * est_total_steps))
    total_steps_budget = est_total_steps

    global_step = 0
    best_score = -1.0
    best_val_rec: Optional[Dict[str, Any]] = None
    cur_res: Optional[int] = None
    cur_bs: Optional[int] = None
    prefetcher: Optional[HBMResidentSideStreamPrefetcher] = None
    epoch_history: List[Dict[str, Any]] = []
    t_train_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        if _sync_min_int(int(not stop_flag.set), device) == 0:
            break

        target_res = lowres_size if ep <= lowres_epochs else highres_size
        target_bs = bs_lowres if ep <= lowres_epochs else bs_highres
        flops_img = flops_low if target_res == lowres_size else flops_high

        if cur_res != target_res or cur_bs != target_bs or prefetcher is None:
            if cur_res is not None:
                # Phase transition (e.g. 256 -> 384): reset compiled graph shapes cleanly
                torch._dynamo.reset()
                torch.cuda.empty_cache()
                fwd_model = torch.compile(ddp_model)
                crit_fn = torch.compile(criterion.forward_async)
            cur_res = target_res
            cur_bs = target_bs
            prefetcher = HBMResidentSideStreamPrefetcher(
                dataset=None,
                device=device,
                batch_size=cur_bs,
                augment=True,
                id_augment=False,
                seed=int(args_dict["seed"]) + rank * 37,
                target_res=cur_res,
                bf16_norm_on_stream=True,
                preindex_pool_on_stream=False,
                max_ops=max_ops,
            )

        ddp_model.train()
        t_ep0 = time.perf_counter()
        ep_loss_sum = torch.zeros(1, device=device, dtype=torch.float64)
        ep_ord_sum = torch.zeros(1, device=device, dtype=torch.float64)
        ep_correct_edges = torch.zeros(1, device=device, dtype=torch.float64)
        ep_active_edges = torch.zeros_like(ep_correct_edges)
        ep_batches = 0
        ep_imgs_local = 0
        active_train_sec = 0.0

        if ep == 1:
            # Epoch 1: stream chunks from raw SVG records -> Vello-CUDA -> Grace RAM + train immediately
            n_chunks_local = max(1, (len(local_recs) + chunk_svgs - 1) // chunk_svgs)
            n_chunks_sync = -_sync_min_int(-n_chunks_local, device) if all_peels else _sync_min_int(n_chunks_local, device)
            max_chunks = int(args_dict.get("max_chunks") or 0)
            if max_chunks > 0:
                # A shortened pass: the learning-rate schedule runs over the chunks actually trained.
                n_chunks_sync = min(n_chunks_sync, max_chunks)
            ram_full = all_peels
            padding_sample = None
            real_samples = 0
            eval_every = int(args_dict.get("eval_every_chunks") or 0)
            build_state = {"since_reset": 0, "seconds": 0.0}

            def build_chunk(index):
                """Labels and pictures of one chunk. Runs on the builder thread when building
                ahead, so the renderer and its periodic reset are only ever touched there."""
                torch.cuda.set_device(device)
                t_build = time.perf_counter()
                recs = local_recs[index * chunk_svgs : (index + 1) * chunk_svgs]
                # The builder reads its results back to the host many times per drawing. On the
                # training stream each read would wait behind the queued training kernels; on
                # its own stream it only waits for its own work.
                with torch.cuda.stream(build_stream):
                    built = build_zero_disk_samples_from_records(
                        raw_records=recs,
                        split="train",
                        target_size=highres_size,
                        n_vars=1,
                        max_ops=max_ops,
                        include_peeled=True,
                        device=device,
                        log_stats=False,
                        all_peel_states=all_peels,
                    )
                build_state["since_reset"] += len(recs)
                if build_state["since_reset"] >= (2048 if all_peels else 16384):
                    reset_vello_cuda_renderer()
                    build_state["since_reset"] = 0
                build_state["seconds"] += time.perf_counter() - t_build
                return built

            # Build the next chunk while the GPU trains on the current one: in the serial loop
            # the GPU sat idle for the whole build (61 % of the wall time in the Small run).
            build_ahead = bool(args_dict.get("build_ahead", True))
            build_stream = torch.cuda.Stream(device) if build_ahead else torch.cuda.current_stream(device)
            pending = stage_pool.submit(build_chunk, 0) if build_ahead and n_chunks_sync > 0 else None
            wait_build_sec = 0.0

            for ch_idx in range(n_chunks_sync):
                if _sync_min_int(int(not stop_flag.set), device) == 0:
                    break
                t_c0 = time.perf_counter()
                if build_ahead:
                    samples_c = pending.result()
                    pending = (stage_pool.submit(build_chunk, ch_idx + 1)
                               if ch_idx + 1 < n_chunks_sync else None)
                else:
                    samples_c = build_chunk(ch_idx)
                wait_build_sec += time.perf_counter() - t_c0

                if not ram_full:
                    comp_c = list(pool.map(compress_sample_for_ram, samples_c))
                    ram_store.extend(comp_c)
                    if _ram_bytes_used(ram_store) >= max_ram_bytes:
                        ram_full = True

                if all_peels:
                    real_samples += len(samples_c)
                    min_batches = -_sync_min_int(-math.ceil(len(samples_c) / cur_bs), device)
                    if padding_sample is None:
                        padding_sample = {
                            "H": highres_size, "W": highres_size,
                            "rgb": torch.zeros((highres_size, highres_size, 3), dtype=torch.uint8),
                            "owner_id": torch.full((highres_size, highres_size), -1, dtype=torch.int16),
                            "valid_mask_bool": torch.zeros((highres_size, highres_size), dtype=torch.bool),
                            "boundary_mask_bool": torch.zeros((highres_size, highres_size), dtype=torch.bool),
                            "observable_edges": torch.empty((0, 2), dtype=torch.int16),
                            "observable_edge_weights": torch.empty(0),
                            "boundary_pairs": torch.empty((0, 6), dtype=torch.int16),
                            "dag_levels": torch.empty(0),
                            "valid_top_layers": torch.empty(0, dtype=torch.int16),
                        }
                    samples_c.extend([padding_sample] * (min_batches * cur_bs - len(samples_c)))
                else:
                    min_batches = _sync_min_int(len(samples_c) // cur_bs, device)
                if min_batches > 0:
                    prefetcher.load_samples(samples_c[: min_batches * cur_bs], target_res=cur_res)
                    torch.cuda.synchronize(device)
                    t_step0 = time.perf_counter()
                    for b_i, batch in enumerate(prefetcher.iter_epoch(ep * 1000 + ch_idx)):
                        if b_i >= min_batches:
                            break
                        if all_peels:
                            cur_lr = peel_epoch_lr(ch_idx, b_i, n_chunks_sync, min_batches, peak_lr)
                        else:
                            cur_lr = perf_kit_lr_cosine(
                                global_step, total_steps_budget, peak=peak_lr, warmup=warmup_steps, floor=0.03
                            )
                        for pg in optimizer.param_groups:
                            pg["lr"].fill_(cur_lr * pg.get("lr_scale", 1.0))
                        if flat_grad is not None:
                            flat_grad.zero()
                        else:
                            optimizer.zero_grad(set_to_none=True)
                        norm_in = not bool(batch.get("_normalized_on_stream", False))
                        rgb_in = batch["rgb"]
                        if use_channels_last:
                            rgb_in = rgb_in.contiguous(memory_format=torch.channels_last)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred = fwd_model(rgb_in, normalize_input=norm_in)
                        loss, step_vec = (
                            crit_fn(pred, batch, rank_overlaps=pretrained_encoder)
                            if all_peels else crit_fn(pred, batch, w_t=0.0)
                        )
                        loss.backward()
                        if flat_grad is not None:
                            flat_grad.all_reduce(dist, world_size)
                            flat_grad.clip(1.0)
                        else:
                            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0, foreach=True)
                        optimizer.step()

                        ep_loss_sum.add_(step_vec[0].detach())
                        ep_ord_sum.add_(step_vec[1].detach())
                        ep_correct_edges.add_(step_vec[5].detach())
                        ep_active_edges.add_(step_vec[6].detach())
                        ep_batches += 1
                        ep_imgs_local += cur_bs
                        global_step += 1

                    torch.cuda.synchronize(device)
                    dt_steps = time.perf_counter() - t_step0
                    active_train_sec += dt_steps

                del samples_c
                if rank == 0 and ((ch_idx + 1) % 5 == 0 or (ch_idx + 1) == n_chunks_sync):
                    chunk_wall = time.perf_counter() - t_c0
                    stored_mb = _ram_bytes_used(ram_store) / (1024 * 1024)
                    cur_acc = float(ep_correct_edges.item()) / max(1, ep_active_edges.item())
                    cur_loss = float(ep_loss_sum.item()) / max(1, ep_batches)
                    print(
                        f"[Ep 01 Chunk {ch_idx+1}/{n_chunks_sync}] "
                        f"{'peel_states' if all_peels else 'ram_samples'}="
                        f"{(real_samples if all_peels else len(ram_store)):,} "
                        f"({stored_mb:,.0f} MB/rank) | chunk_wall={chunk_wall:.1f}s | "
                        f"loss={cur_loss:.4f} {'next_peel_acc' if all_peels and objective == 'peel' else 'edge_acc'}={cur_acc:.4f}",
                        flush=True,
                    )
                    if logger is not None:
                        logger.log_metrics(
                            {
                                "loss_total": cur_loss,
                                "train_next_peel_acc" if all_peels and objective == "peel" else "train_edge_acc": cur_acc,
                                "ram_samples_per_rank": len(ram_store),
                                "peel_states_per_rank": real_samples,
                                "lr": optimizer.param_groups[-1]["lr"].item(),
                                **({"encoder_lr": optimizer.param_groups[0]["lr"].item()} if pretrained_encoder else {}),
                            },
                            step=global_step,
                            event="chunk",
                            prefix="stream",
                        )

                # A score and a saved state every few chunks, so a stopped run never leaves
                # nothing. The other ranks wait at their next collective call meanwhile.
                if eval_every and (ch_idx + 1) % eval_every == 0 and (ch_idx + 1) < n_chunks_sync and rank == 0:
                    torch.cuda.synchronize(device)
                    mid_wall = time.perf_counter() - t_ep0
                    mid_ev = evaluate_model_on_loader(base_model, val_loader, device=device, use_bf16=True)
                    mid_grp = grouping_by_value(base_model, val_loader, device)
                    mid_edge = float(mid_ev["eligible_edge_acc"])
                    mid_peel = float(mid_ev["valid_next_peel_acc"])
                    mid_score = mid_edge if objective == "pairwise" else mid_peel
                    mid_metrics = {
                        **{k: v for k, v in mid_ev.items() if not k.startswith("_")},
                        "grouping": mid_grp, "chunk": ch_idx + 1, "chunks": n_chunks_sync,
                    }
                    save_checkpoint("last.pt", mid_metrics, ep, must=False)
                    mid_best = mid_score > best_score
                    if mid_best and save_checkpoint("best.pt", mid_metrics, ep, must=False):
                        best_score, best_val_rec = mid_score, mid_metrics
                    mid_ips = float(ep_imgs_local * world_size) / max(1e-3, active_train_sec)
                    mid_tflops = mid_ips * float(flops_img) / 1e12
                    mid_rec = {
                        "chunk": ch_idx + 1, "val_edge_acc": round(mid_edge, 4),
                        "val_tiny_edge_acc": round(float(mid_ev["tiny_edge_acc"]), 4),
                        "val_peel_acc": round(mid_peel, 4),
                        "val_group_ap": mid_grp.get("group_ap"),
                        "val_group_ap_same_colour": mid_grp.get("group_ap_same_colour"),
                        "wall_sec": round(mid_wall, 1), "active_train_sec": round(active_train_sec, 1),
                        "gpu_busy_share": round(active_train_sec / max(1e-3, mid_wall), 3),
                        "wait_for_labels_sec": round(wait_build_sec, 1),
                        "label_build_sec": round(build_state["seconds"], 1),
                        "cluster_imgs_per_sec": round(mid_ips, 1), "cluster_tflops": round(mid_tflops, 1),
                        "mfu_while_training": round(mid_tflops * 1e12 / (PEAK_BF16 * world_size), 4),
                    }
                    print(f"[Eval chunk {ch_idx+1}/{n_chunks_sync}] {json.dumps(mid_rec)}"
                          f"{' *BEST*' if mid_best else ''}", flush=True)
                    if logger is not None:
                        logger.log_metrics({k: v for k, v in mid_rec.items() if v is not None},
                                           step=global_step, event="mid_eval", prefix="mid")
                    ddp_model.train()

            if pending is not None and not pending.cancel():
                # A build that already started cannot be stopped; wait for it, so the renderer
                # is not reset under it below.
                try:
                    pending.result()
                except Exception as error:  # noqa: BLE001 - the chunk is not used any more
                    print(f"[Build] abandoned chunk failed: {error!r}", flush=True)
            # Free raw SVG strings & Vello after Epoch 1 builds full Grace RAM bank
            local_recs.clear()
            reset_vello_cuda_renderer()
            if build_ahead:
                stage_pool.submit(reset_vello_cuda_renderer).result()   # the builder's own
            gc.collect()

            # Compute EXACT remaining total_steps budget across ranks for smooth cosine schedule
            exact_valid_local = len(ram_store)
            exact_low_batches = _sync_min_int(exact_valid_local // bs_lowres, device)
            exact_high_batches = _sync_min_int(exact_valid_local // bs_highres, device)
            rem_low_eps = max(0, min(epochs, lowres_epochs) - 1)
            rem_high_eps = max(0, epochs - max(1, lowres_epochs))
            total_steps_budget = max(
                global_step + 1,
                global_step + rem_low_eps * exact_low_batches + rem_high_eps * exact_high_batches,
            )
            if rank == 0:
                print(
                    f"[GraceRAM Ready] {len(ram_store):,} samples/rank "
                    f"({_ram_bytes_used(ram_store)/(1024**3):.2f} GB/rank) | "
                    f"Updated exact total_steps={total_steps_budget:,}",
                    flush=True,
                )
        else:
            # Epochs 2..10: stream chunks directly from compressed Grace RAM -> HBM3 -> Opt 4c/5a DDP
            g_ep = np.random.default_rng(int(args_dict["seed"]) + ep * 911 + rank * 73)
            perm = g_ep.permutation(len(ram_store))
            usable_local = (len(perm) // cur_bs) * cur_bs
            perm = perm[:usable_local]
            batches_per_stage = max(1, (chunk_stage_size // cur_bs)) * cur_bs
            n_stages_local = max(1, (len(perm) + batches_per_stage - 1) // batches_per_stage)
            n_stages_sync = _sync_min_int(n_stages_local, device)

            # Pre-decompress first stage
            idx_0 = perm[0:batches_per_stage]
            fut_decomp = stage_pool.submit(
                lambda idxs: list(pool.map(lambda k: decompress_sample_from_ram(ram_store[int(k)]), idxs)),
                idx_0,
            )
            for st_idx in range(n_stages_sync):
                if _sync_min_int(int(not stop_flag.set), device) == 0:
                    break
                cur_samples = fut_decomp.result()
                if st_idx + 1 < n_stages_sync:
                    next_idx = perm[(st_idx + 1) * batches_per_stage : (st_idx + 2) * batches_per_stage]
                    fut_decomp = stage_pool.submit(
                        lambda idxs: list(pool.map(lambda k: decompress_sample_from_ram(ram_store[int(k)]), idxs)),
                        next_idx,
                    )

                min_b = _sync_min_int(len(cur_samples) // cur_bs, device)
                if min_b <= 0:
                    continue
                prefetcher.load_samples(cur_samples[: min_b * cur_bs], target_res=cur_res)
                del cur_samples

                torch.cuda.synchronize(device)
                t_step0 = time.perf_counter()
                for b_i, batch in enumerate(prefetcher.iter_epoch(ep * 1000 + st_idx)):
                    if b_i >= min_b:
                        break
                    cur_lr = perf_kit_lr_cosine(
                        global_step, total_steps_budget, peak=peak_lr, warmup=warmup_steps, floor=0.03
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"].fill_(cur_lr)
                    optimizer.zero_grad(set_to_none=True)
                    norm_in = not bool(batch.get("_normalized_on_stream", False))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = fwd_model(batch["rgb"], normalize_input=norm_in)
                    loss, step_vec = crit_fn(pred, batch, w_t=0.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), max_norm=1.0, foreach=True)
                    optimizer.step()

                    ep_loss_sum.add_(step_vec[0].detach())
                    ep_ord_sum.add_(step_vec[1].detach())
                    ep_correct_edges.add_(step_vec[5].detach())
                    ep_active_edges.add_(step_vec[6].detach())
                    ep_batches += 1
                    ep_imgs_local += cur_bs
                    global_step += 1

                torch.cuda.synchronize(device)
                active_train_sec += time.perf_counter() - t_step0

        dist.barrier()
        ep_wall = time.perf_counter() - t_ep0
        train_loss = float(ep_loss_sum.item()) / max(1, ep_batches)
        train_ord = float(ep_ord_sum.item()) / max(1, ep_batches)
        counts = torch.cat((ep_correct_edges, ep_active_edges))
        dist.all_reduce(counts)
        correct, active = counts.tolist()
        train_acc = correct / max(1, active)
        if all_peels:
            state_count = torch.tensor(real_samples, device=device, dtype=torch.int64)
            dist.all_reduce(state_count)
            total_peel_states = state_count.item()
            if total_peel_states == 0 or global_step == 0:
                raise RuntimeError("No peel states were trained")
        cluster_ips = float(ep_imgs_local * world_size) / max(1e-3, active_train_sec)
        cluster_tflops = (cluster_ips * float(flops_img)) / 1e12

        if rank == 0:
            val_ev = evaluate_model_on_loader(base_model, val_loader, device=device, use_bf16=True)
            val_edge = float(val_ev["eligible_edge_acc"])
            val_peel = float(val_ev["valid_next_peel_acc"])
            val_inkvec = float(val_ev.get("inkvec_boundary_peel_acc", val_peel))
            # Composite model selection: equally weight pairwise DAG & inkvec top-peel accuracy
            if objective == "pairwise":
                sel_score = val_edge
            else:
                sel_score = val_peel if all_peels else 0.5 * val_edge + 0.5 * max(val_peel, val_inkvec)
            val_grp = grouping_by_value(base_model, val_loader, device)

            val_metrics = {**{k: v for k, v in val_ev.items() if not k.startswith("_")},
                           "grouping": val_grp}
            save_checkpoint("last.pt", val_metrics, ep, must=False)
            is_best = sel_score > best_score
            if is_best and save_checkpoint("best.pt", val_metrics, ep, must=False):
                best_score = sel_score
                best_val_rec = val_metrics

            rec_ep = {
                "epoch": ep,
                "resolution": f"{cur_res}x{cur_res}",
                "global_batch": cur_bs * world_size,
                "global_step": global_step,
                "epoch_wall_sec": round(ep_wall, 1),
                "active_train_sec": round(active_train_sec, 1),
                "gpu_busy_share": round(active_train_sec / max(1e-3, ep_wall), 3),
                "mfu_while_training": round(cluster_tflops * 1e12 / (PEAK_BF16 * world_size), 4),
                "val_group_ap": val_grp.get("group_ap"),
                "val_group_ap_same_colour": val_grp.get("group_ap_same_colour"),
                "val_group_colour_rule_ap": val_grp.get("colour_rule_ap"),
                "val_group_base_rate": val_grp.get("base_rate"),
                "cluster_imgs_per_sec": round(cluster_ips, 1),
                "cluster_tflops": round(cluster_tflops, 2),
                "train_loss": round(train_loss, 4),
                "train_loss_order": round(train_ord, 4),
                "train_edge_acc": round(train_acc, 4),
                "val_edge_acc": round(val_edge, 4),
                "val_tiny_edge_acc": round(float(val_ev["tiny_edge_acc"]), 4),
                "val_peel_acc": round(val_peel, 4),
                "val_inkvec_bnd_acc": round(val_inkvec, 4),
                "is_best": is_best,
            }
            epoch_history.append(rec_ep)
            if all_peels:
                if objective == "peel":
                    rec_ep["train_next_peel_acc"] = rec_ep.pop("train_edge_acc")
                rec_ep["train_peel_states"] = total_peel_states
            print(
                f"[Ep {ep:02d}/{epochs:02d} @{cur_res}] wall={ep_wall:.1f}s (active={active_train_sec:.1f}s, "
                f"{cluster_ips:,.0f} img/s, {cluster_tflops:.1f} TF/s) | "
                f"loss={train_loss:.4f} | val_edge={val_edge:.4f} (tiny={val_ev['tiny_edge_acc']:.4f}) | "
                f"val_peel={val_peel:.4f} (inkvec_bnd={val_inkvec:.4f}) | "
                f"group_ap={val_grp.get('group_ap')} same_colour={val_grp.get('group_ap_same_colour')} "
                f"(colour rule {val_grp.get('colour_rule_ap')}) | gpu_busy={rec_ep['gpu_busy_share']} "
                f"mfu_training={rec_ep['mfu_while_training']}{' *BEST*' if is_best else ''}",
                flush=True,
            )
            if logger is not None:
                preview_path = out_dir / "previews" / f"epoch_{ep:02d}.png"
                save_validation_preview(base_model, preview_samples, device, preview_path)
                logger.log_metrics(
                    {k: v for k, v in rec_ep.items() if v is not None},
                    step=global_step, epoch=ep, event="epoch", image_path=preview_path
                )

        dist.barrier()

    stage_pool.shutdown(wait=True)
    pool.shutdown(wait=True)

    # Final held-out test evaluation & fused export on Rank 0
    if rank == 0:
        best_ckpt = out_dir / "best.pt"
        if best_ckpt.is_file():
            sd = torch.load(best_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
            base_model.load_state_dict(sd, strict=True)

        test_ev = evaluate_model_on_loader(base_model, test_loader, device=device, use_bf16=True)
        test_peel = evaluate_peeling_on_loader(base_model, test_loader, device=device, use_bf16=True)
        export_dir = out_dir / "exported_best"
        export_report = None if pretrained_encoder else export_and_verify_student(
            checkpoint_path=best_ckpt,
            output_dir=export_dir,
            shards_dir=shards_dir,
            split="test",
            target_size=highres_size,
            batch_size=32,
            device=device,
        )

        final_report = {
            "total_wall_sec": round(time.perf_counter() - t_train_start, 1),
            "total_steps": global_step,
            "ram_samples_per_rank": len(ram_store),
            "best_val_metrics": best_val_rec,
            "test_metrics": {k: v for k, v in test_ev.items() if not k.startswith("_")},
            "test_peeling_metrics": test_peel,
            "export_parity_report": export_report,
            "epoch_history": epoch_history,
        }
        (out_dir / "full_corpus_training_report.json").write_text(
            json.dumps(final_report, indent=2), encoding="utf-8"
        )
        print(
            "\n" + "=" * 92 + "\n"
            f"[DONE] Full-Corpus DDP Finished in {final_report['total_wall_sec']}s | "
            f"Test eligible_edge_acc={test_ev['eligible_edge_acc']:.4f} "
            f"(CI95: {test_ev['eligible_edge_acc_ci95'][0]:.4f}..{test_ev['eligible_edge_acc_ci95'][1]:.4f}) | "
            f"tiny={test_ev['tiny_edge_acc']:.4f} | "
            f"valid_next_peel={test_ev['valid_next_peel_acc']:.4f} | "
            f"inkvec_bnd={test_ev['inkvec_boundary_peel_acc']:.4f} | "
            f"peel_prefix_frac={test_peel['mean_peel_prefix_fraction']:.4f}\n" + "=" * 92,
            flush=True,
        )
        if logger is not None:
            logger.finish(final_report)

    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Corpus 2x GH200 Progressive DDP Trainer")
    parser.add_argument(
        "--shards_dir",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/run_full/shards_384",
    )
    parser.add_argument(
        "--filtered_dir",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/filtered",
    )
    parser.add_argument(
        "--manifest_path",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/run_full/data_manifest.jsonl",
    )
    parser.add_argument(
        "--pretrained_ckpt",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/ZipDepth/checkpoints/zipdepth_base_npu.pth",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/run_full/overnight_10ep_full_corpus",
    )
    parser.add_argument("--run_name", type=str, default="full_corpus_2xgh200_10ep")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lowres_epochs", type=int, default=6)
    parser.add_argument("--lowres_size", type=int, default=256)
    parser.add_argument("--highres_size", type=int, default=384)
    parser.add_argument("--batch_size_lowres", type=int, default=256)
    parser.add_argument("--batch_size_highres", type=int, default=256)
    parser.add_argument("--chunk_svgs", type=int, default=4096)
    parser.add_argument("--chunk_stage_size", type=int, default=16384)
    parser.add_argument("--max_ops", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--w_top_peel", type=float, default=0.15)
    parser.add_argument("--cpu_workers", type=int, default=16)
    parser.add_argument("--max_ram_gb_per_rank", type=float, default=85.0)
    parser.add_argument("--include_diagrams", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_records_per_source", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Fast 2-epoch 2x GH200 sanity check")
    parser.add_argument("--all-peel-states", action="store_true")
    parser.add_argument("--depth-anything", action="store_true", help="Full Depth Anything V2 peel fine-tune")
    parser.add_argument("--da3_source", type=str, default="",
                        help="Checkout of the Depth-Anything-3 repository: trains DA3 Mono Large")
    parser.add_argument("--da3_weights", type=str, default="",
                        help="Folder holding the released DA3MONO-LARGE model.safetensors")
    parser.add_argument("--da3_negate", action=argparse.BooleanOptionalAction, default=True,
                        help="Score = minus the depth logit (released depth grows with distance)")
    parser.add_argument("--objective", choices=("peel", "pairwise"), default="peel",
                        help="peel: the next-peel objective of the earlier runs; pairwise: pairwise "
                             "ranking of overlapping shapes plus one value per shape, no top-layer term")
    parser.add_argument("--w_flat_pairwise", type=float, default=0.5,
                        help="Weight of the one-value-per-shape term in the pairwise objective")
    parser.add_argument("--init_checkpoint", type=str, default="",
                        help="start from this fine-tuned checkpoint (same architecture, weights only)")
    parser.add_argument("--max_chunks", type=int, default=0,
                        help="Train only the first N chunks of the pass (0: all of it)")
    parser.add_argument("--eval_every_chunks", type=int, default=0,
                        help="Score on the validation set and save a checkpoint every N chunks")
    parser.add_argument("--build_ahead", action=argparse.BooleanOptionalAction, default=True,
                        help="Build the next chunk's labels in the background while training")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16_trunk", action="store_true",
                        help="perf_kit.pixel: keep the transformer's token stream in bf16 (changes rounding)")
    parser.add_argument("--channels_last", action="store_true",
                        help="perf_kit.pixel: NHWC convolution weights and input")
    parser.add_argument("--flat_grad", action="store_true",
                        help="perf_kit.pixel: one flat fp32 gradient buffer and one all-reduce per step "
                             "instead of DistributedDataParallel (all-peel mode only)")
    parser.add_argument("--ckpt_half", action="store_true",
                        help="Save checkpoints in half precision (scoring only, not for resuming)")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1 if args.all_peel_states else 2
        args.lowres_epochs = 1
        args.chunk_svgs = 1024
        args.chunk_stage_size = 2048
        args.max_records_per_source = 2048
        args.run_name = f"{args.run_name}_smoke"
        args.output_dir = str(Path(args.output_dir) / "smoke")

    world_size = torch.cuda.device_count()
    if args.all_peel_states and (args.epochs != 1 or not (args.pretrained_ckpt or args.da3_source)):
        parser.error("All peel states requires one epoch and a pretrained checkpoint")
    if (args.depth_anything or args.da3_source) and not args.all_peel_states:
        parser.error("The pretrained depth models require --all-peel-states")
    if args.da3_source and (args.depth_anything or not args.da3_weights):
        parser.error("--da3_source needs --da3_weights and excludes --depth-anything")
    if args.objective == "pairwise" and not args.all_peel_states:
        parser.error("--objective pairwise is defined for --all-peel-states")
    if args.flat_grad and not args.all_peel_states:
        parser.error("--flat_grad is wired into the all-peel pass only")
    if min(args.max_chunks, args.eval_every_chunks) < 0 or args.w_flat_pairwise < 0:
        parser.error("Chunk counts and loss weights must not be negative")
    if world_size < 1:
        parser.error("This NCCL trainer requires CUDA GPUs")
    if min(args.cpu_workers, args.chunk_svgs, args.chunk_stage_size,
           args.batch_size_lowres, args.batch_size_highres, args.epochs) < 1:
        parser.error("Worker, chunk, batch and epoch counts must be positive")
    args_dict = vars(args).copy()
    args_dict["master_port"] = 29600 + (os.getpid() % 1000)

    mp.spawn(_train_worker, args=(world_size, args_dict), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
