#!/usr/bin/env python3
"""
Apples-to-Apples Benchmark: Adobe Illustrator's Depth (`id_model.ckpt`) vs ZipDepthOrderStudent
=================================================================================================
Evaluates the original Adobe Illustrator's Depth checkpoint (`1536x1536` DepthPro ViT) side-by-side
with our trained `ZipDepthOrderStudent` (`6.14M` params, `384x384`) on the EXACT same zero-disk
test split (`300` multi-layer vector SVGs across `corpus_svg`, `icons`, `emoji`, `diagrams`, `stack`),
measuring BOTH:
  1. Our strict occlusion-DAG & inkvec layer-peeling metrics (`eligible_edge_acc`, `tiny_edge_acc`,
     `valid_next_peel_acc`, `inkvec_boundary_peel_acc`, `per_domain`)
  2. Adobe `arXiv:2511.17454` pixel-pair `Order` metric (`order_metric` formula from `src/eval/metrics.py`)
     both full-image (including background vs foreground, as in Adobe's eval) and foreground-only
  3. Single-image GH200 BF16 inference latency (`ms/img`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cache_teacher import FrozenIllustratorsDepthTeacher, verify_teacher_alignment_and_sign
from evaluate_order import evaluate_model_on_loader
from order_losses import valid_foreground_norm
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from wandb_logger import ExperimentLogger
from zipdepth_order import ZipDepthOrderStudent


class AdobeTeacherEvalWrapper(nn.Module):
    """Wraps `FrozenIllustratorsDepthTeacher` with the `model(rgb, normalize_input=...)` interface."""

    def __init__(self, teacher: FrozenIllustratorsDepthTeacher) -> None:
        super().__init__()
        self.teacher = teacher

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, normalize_input: bool = True) -> torch.Tensor:
        del normalize_input
        _, _, h, w = rgb.shape
        return self.teacher.forward_raw(rgb, target_hw=(h, w)).unsqueeze(1)


def compute_adobe_order_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
    n_points: int = 20000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes Adobe's `order_metric` (`diff_gt * diff_pred >= 0`, plus strict `> 0`) on the exact
    test split, both full-canvas (bg=0 vs fg=owner_id+1, matching Adobe's `evaluate.py`) and
    foreground-only (distinct fg layers only), plus `batch_size=1` inference latency.
    """
    model.eval()
    rng = np.random.default_rng(seed)

    full_ge0: List[float] = []
    full_gt0: List[float] = []
    fg_ge0: List[float] = []
    fg_gt0: List[float] = []
    latencies_ms: List[float] = []

    with torch.no_grad():
        for step_idx, batch in enumerate(loader):
            rgb = batch["rgb"].to(device, non_blocking=True)
            owner_id = batch["owner_id"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)

            if rgb.shape[0] == 1:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    pred = model(rgb, normalize_input=True)
                torch.cuda.synchronize(device)
                if step_idx >= 5:
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(use_bf16 and device.type == "cuda")):
                    pred = model(rgb, normalize_input=True)

            pred_f32 = pred[:, 0].float() if pred.dim() == 4 else pred.float()
            fg_mask = valid_mask.bool() & (owner_id >= 0)
            norm_pred, _ = valid_foreground_norm(pred_f32, fg_mask)

            pred_np = norm_pred.cpu().numpy()
            owner_np = owner_id.cpu().numpy()
            valid_np = valid_mask.cpu().numpy()

            B, H, W = pred_np.shape
            for b in range(B):
                # Paint-order GT map: background = 0, foreground op k = k + 1
                oid = owner_np[b]
                vm = valid_np[b]
                gt_full = np.where(vm & (oid >= 0), oid + 1, 0).astype(np.int32)
                p_b = pred_np[b]

                # 1. Full canvas random point pairs (Adobe style)
                y1 = rng.integers(0, H, size=n_points)
                x1 = rng.integers(0, W, size=n_points)
                y2 = rng.integers(0, H, size=n_points)
                x2 = rng.integers(0, W, size=n_points)
                valid_pair = vm[y1, x1] & vm[y2, x2]
                dg = np.sign(gt_full[y1[valid_pair], x1[valid_pair]] - gt_full[y2[valid_pair], x2[valid_pair]])
                dp = np.sign(p_b[y1[valid_pair], x1[valid_pair]] - p_b[y2[valid_pair], x2[valid_pair]])
                nz = dg != 0
                if nz.any():
                    prod = dg[nz] * dp[nz]
                    full_ge0.append(float(np.mean(prod >= 0)))
                    full_gt0.append(float(np.mean(prod > 0)))

                # 2. Foreground-only random pixel pairs (excluding background vs foreground!)
                ys, xs = np.where(vm & (oid >= 0))
                if ys.size >= 32:
                    i1 = rng.integers(0, ys.size, size=n_points)
                    i2 = rng.integers(0, ys.size, size=n_points)
                    dg_fg = np.sign(oid[ys[i1], xs[i1]] - oid[ys[i2], xs[i2]])
                    dp_fg = np.sign(p_b[ys[i1], xs[i1]] - p_b[ys[i2], xs[i2]])
                    nz_fg = dg_fg != 0
                    if nz_fg.any():
                        prod_fg = dg_fg[nz_fg] * dp_fg[nz_fg]
                        fg_ge0.append(float(np.mean(prod_fg >= 0)))
                        fg_gt0.append(float(np.mean(prod_fg > 0)))

    return {
        "adobe_order_full_canvas_ge0": float(np.mean(full_ge0)) if full_ge0 else None,
        "adobe_order_full_canvas_strict": float(np.mean(full_gt0)) if full_gt0 else None,
        "adobe_order_fg_only_ge0": float(np.mean(fg_ge0)) if fg_ge0 else None,
        "adobe_order_fg_only_strict": float(np.mean(fg_gt0)) if fg_gt0 else None,
        "batch1_latency_ms_mean": float(np.mean(latencies_ms)) if latencies_ms else None,
        "batch1_imgs_per_sec": float(1000.0 / max(1e-3, float(np.mean(latencies_ms)))) if latencies_ms else None,
    }


def _load_student(ckpt_path: Path, device: torch.device, fuse: bool = False) -> ZipDepthOrderStudent:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    is_fused = any("rbr_reparam" in k for k in clean_sd.keys())
    model = ZipDepthOrderStudent(upsample_unfold=False, reinit_head=False).to(device)
    if is_fused:
        model.fuse_for_inference()
    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    if missing:
        print(f"[warn] {ckpt_path.name} missing keys ({len(missing)}): {missing[:5]}", flush=True)
    if unexpected:
        print(f"[warn] {ckpt_path.name} unexpected keys ({len(unexpected)}): {unexpected[:5]}", flush=True)
    if fuse and model.is_unfused():
        model.fuse_for_inference()
    return model.to(device=device, memory_format=torch.channels_last).eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Adobe Illustrator's Depth vs ZipDepthOrderStudent")
    parser.add_argument("--shards_dir", type=str, required=True)
    parser.add_argument("--adobe_root", type=str, required=True)
    parser.add_argument("--adobe_ckpt", type=str, required=True)
    parser.add_argument("--student_ckpts", type=str, nargs="+", required=True, help="name=path entries")
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = SVGOrderDataset(args.shards_dir, split="test", augment=False)
    loader_bs1 = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_order_batch)
    loader_bs32 = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_order_batch)

    logger = ExperimentLogger(
        output_dir=Path(args.output_json).parent,
        run_name="adobe_vs_student_eval",
        config={
            "num_test_samples": len(test_ds),
            "adobe_ckpt": args.adobe_ckpt,
            "student_ckpts": args.student_ckpts,
        },
        enable_wandb=True,
    )

    results: Dict[str, Any] = {"num_test_samples": len(test_ds), "models": {}}

    # 1. Evaluate Adobe Illustrator's Depth
    print("\n" + "=" * 88, flush=True)
    print(f"[1] Evaluating Adobe Illustrator's Depth ({args.adobe_ckpt}) on {len(test_ds)} test SVGs...", flush=True)
    print("=" * 88, flush=True)
    teacher = FrozenIllustratorsDepthTeacher(args.adobe_root, args.adobe_ckpt, device=device, use_bf16=True)
    sign_mult, aligned, margin = verify_teacher_alignment_and_sign(teacher.forward_raw, target_size=384)
    teacher.sign_multiplier = sign_mult
    print(f"[Adobe Calibration] sign_multiplier={sign_mult:+.1f}, aligned={aligned}, mean_margin={margin:.4f}", flush=True)
    adobe_model = AdobeTeacherEvalWrapper(teacher).eval()

    adobe_strict = evaluate_model_on_loader(adobe_model, loader_bs1, device=device, use_bf16=True)
    adobe_strict_clean = {k: v for k, v in adobe_strict.items() if not k.startswith("_")}
    adobe_order = compute_adobe_order_metrics(adobe_model, loader_bs1, device=device, use_bf16=True)
    results["models"]["adobe_illustrators_depth_1536"] = {
        "calibration": {"sign_multiplier": sign_mult, "alignment_passed": aligned, "mean_margin": margin},
        "svg_dag_metrics": adobe_strict_clean,
        "adobe_paper_order_metrics": adobe_order,
    }
    print(
        f"[Adobe Result] eligible_edge_acc={adobe_strict_clean['eligible_edge_acc']:.4f} | "
        f"tiny={adobe_strict_clean['tiny_edge_acc']:.4f} | "
        f"valid_next_peel={adobe_strict_clean['valid_next_peel_acc']:.4f} | "
        f"inkvec_bnd_peel={adobe_strict_clean['inkvec_boundary_peel_acc']:.4f} | "
        f"Order(full)={adobe_order['adobe_order_full_canvas_ge0']:.4f} | "
        f"Order(fg)={adobe_order['adobe_order_fg_only_strict']:.4f} | "
        f"lat={adobe_order['batch1_latency_ms_mean']:.2f}ms",
        flush=True,
    )
    del adobe_model, teacher
    torch.cuda.empty_cache()

    # 2. Evaluate Student Checkpoints
    for entry in args.student_ckpts:
        if "=" in entry:
            name, ckpt_str = entry.split("=", 1)
        else:
            p = Path(entry)
            name, ckpt_str = p.parent.parent.name, entry
        ckpt_path = Path(ckpt_str)
        if not ckpt_path.is_file():
            print(f"[skip] {name}: checkpoint not found at {ckpt_path}", flush=True)
            continue

        print("\n" + "=" * 88, flush=True)
        print(f"[Student] Evaluating {name} ({ckpt_path})...", flush=True)
        print("=" * 88, flush=True)
        student = _load_student(ckpt_path, device=device, fuse=True)
        stu_strict = evaluate_model_on_loader(student, loader_bs32, device=device, use_bf16=True)
        stu_strict_clean = {k: v for k, v in stu_strict.items() if not k.startswith("_")}
        stu_order = compute_adobe_order_metrics(student, loader_bs1, device=device, use_bf16=True)
        results["models"][name] = {
            "checkpoint": str(ckpt_path),
            "svg_dag_metrics": stu_strict_clean,
            "adobe_paper_order_metrics": stu_order,
        }
        print(
            f"[{name}] eligible_edge_acc={stu_strict_clean['eligible_edge_acc']:.4f} | "
            f"tiny={stu_strict_clean['tiny_edge_acc']:.4f} | "
            f"valid_next_peel={stu_strict_clean['valid_next_peel_acc']:.4f} | "
            f"inkvec_bnd_peel={stu_strict_clean['inkvec_boundary_peel_acc']:.4f} | "
            f"Order(full)={stu_order['adobe_order_full_canvas_ge0']:.4f} | "
            f"Order(fg)={stu_order['adobe_order_fg_only_strict']:.4f} | "
            f"lat={stu_order['batch1_latency_ms_mean']:.2f}ms",
            flush=True,
        )
        del student
        torch.cuda.empty_cache()

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.finish({"summary": results})
    print(f"\n[DONE] Wrote Adobe vs Student comparison to {out_path}", flush=True)


if __name__ == "__main__":
    main()
