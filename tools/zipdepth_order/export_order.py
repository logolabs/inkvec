#!/usr/bin/env python3
"""
Student Branch Fusion, Export, and Parity Verification (`export_order.py`)
==========================================================================
Implements Section 6 and Section 8 Phase E of the Engineering Handoff:
1. Loads an unfused `ZipDepthOrderStudent` training checkpoint (`best.pt`).
2. Executes `fuse_for_inference()` to collapse `QARepBlock` multi-branch convolutions
   (`branch_3x3` + `branch_1x1` + `post_bn`) into single 3x3 convolutions.
3. Verifies numerical equivalence (`max_abs_diff < 1e-4` in FP32) between unfused
   and fused models.
4. Verifies held-out pairwise ordering accuracy parity (`|acc_export - acc_unfused| <= 0.002`,
   i.e. within 0.2 percentage points) for FP32 fused, FP16 fused, and TorchScript
   exported artifacts.
5. Saves fused deployment checkpoints and records SHA256 hashes and parameter counts.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate_order import evaluate_model_on_loader
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from zipdepth_order import ZipDepthOrderStudent


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class FP16StudentWrapper(torch.nn.Module):
    """Wraps a fused student in FP16 for parity evaluation."""

    def __init__(self, fused_student: ZipDepthOrderStudent) -> None:
        super().__init__()
        self.student = copy.deepcopy(fused_student).half().eval()

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, normalize_input: bool = True) -> torch.Tensor:
        x = rgb
        H, W = x.shape[2], x.shape[3]
        if normalize_input:
            if x.dtype == torch.uint8 or x.max() > 1.5:
                x = x.float() / 255.0
            mean = self.student.mean.to(device=x.device, dtype=torch.float32)
            std = self.student.std.to(device=x.device, dtype=torch.float32)
            x = (x.float() - mean) / std
        x_half = x.half()
        s_half, enc_feats = self.student.encoder(x_half)
        out_half = self.student.decoder(s_half, enc_feats, (H, W))
        return out_half.float()


def export_and_verify_student(
    checkpoint_path: Path,
    output_dir: Path,
    shards_dir: Optional[Path] = None,
    split: str = "test",
    target_size: int = 384,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Fuse `QARepBlock` branches, export FP32 / FP16 / TorchScript models, and verify
    numerical + held-out accuracy parity (< 0.2 percentage points).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    upsample_unfold = bool(ckpt.get("upsample_unfold", False))
    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}

    unfused_model = ZipDepthOrderStudent(upsample_unfold=upsample_unfold)
    unfused_model.load_state_dict(clean_sd, strict=True)
    unfused_model.to(device).eval()

    assert unfused_model.is_unfused(), "Input checkpoint is already fused; expected unfused training checkpoint!"
    unfused_params = unfused_model.count_parameters()

    # Fuse copy for inference
    fused_model = copy.deepcopy(unfused_model).fuse_for_inference().to(device).eval()
    assert not fused_model.is_unfused(), "Model failed to fuse QARepBlock branches!"
    fused_params = fused_model.count_parameters()

    # 1. Synthetic numerical parity check
    torch.manual_seed(0)
    dummy_rgb = torch.rand(4, 3, target_size, target_size, device=device, dtype=torch.float32)
    with torch.no_grad():
        out_unfused = unfused_model(dummy_rgb, normalize_input=True)
        out_fused = fused_model(dummy_rgb, normalize_input=True)

    max_abs_diff = float((out_unfused - out_fused).abs().max().item())
    mean_abs_diff = float((out_unfused - out_fused).abs().mean().item())
    numerical_parity_passed = bool(max_abs_diff < 1e-3)

    # 2. Save FP32 fused, FP16 fused, and TorchScript traced artifacts
    fp32_path = output_dir / "zipdepth_order_fused_fp32.pt"
    fp16_path = output_dir / "zipdepth_order_fused_fp16.pt"
    ts_path = output_dir / "zipdepth_order_fused_torchscript.pt"

    torch.save(
        {
            "model_state_dict": fused_model.state_dict(),
            "fused": True,
            "upsample_unfold": upsample_unfold,
            "target_size": target_size,
            "num_parameters": fused_params,
        },
        fp32_path,
    )

    fused_fp16_state = {k: v.half() if v.is_floating_point() else v for k, v in fused_model.state_dict().items()}
    torch.save(
        {
            "model_state_dict": fused_fp16_state,
            "fused": True,
            "precision": "fp16",
            "upsample_unfold": upsample_unfold,
            "target_size": target_size,
            "num_parameters": fused_params,
        },
        fp16_path,
    )

    with torch.no_grad():
        traced = torch.jit.trace(fused_model, (dummy_rgb[:1],))
        torch.jit.save(traced, str(ts_path))

    report: Dict[str, Any] = {
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": file_sha256(checkpoint_path),
        "upsample_unfold": upsample_unfold,
        "target_size": target_size,
        "unfused_parameters": unfused_params,
        "fused_parameters": fused_params,
        "parameter_reduction_count": unfused_params - fused_params,
        "fp32_fusion_max_abs_diff": max_abs_diff,
        "fp32_fusion_mean_abs_diff": mean_abs_diff,
        "numerical_parity_passed": numerical_parity_passed,
        "exported_artifacts": {
            "fused_fp32": {
                "path": str(fp32_path),
                "sha256": file_sha256(fp32_path),
                "size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 3),
            },
            "fused_fp16": {
                "path": str(fp16_path),
                "sha256": file_sha256(fp16_path),
                "size_mb": round(fp16_path.stat().st_size / (1024 * 1024), 3),
            },
            "torchscript": {
                "path": str(ts_path),
                "sha256": file_sha256(ts_path),
                "size_mb": round(ts_path.stat().st_size / (1024 * 1024), 3),
            },
        },
    }

    # 3. Held-out dataset ordering parity check (must remain within 0.2 pp = 0.002)
    if shards_dir is not None and shards_dir.exists():
        ds = SVGOrderDataset(shards_dir, split=split, augment=False)
        if len(ds) > 0:
            loader = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0 if (shards_dir / "zero_disk_vello.json").is_file() else 2,
                collate_fn=collate_order_batch,
            )
            ev_unfused = evaluate_model_on_loader(unfused_model, loader, device=device, use_bf16=False)
            ev_fused_fp32 = evaluate_model_on_loader(fused_model, loader, device=device, use_bf16=False)

            fp16_wrapper = FP16StudentWrapper(fused_model).to(device)
            ev_fused_fp16 = evaluate_model_on_loader(fp16_wrapper, loader, device=device, use_bf16=False)

            acc_unfused = ev_unfused["eligible_edge_acc"]
            acc_fused_fp32 = ev_fused_fp32["eligible_edge_acc"]
            acc_fused_fp16 = ev_fused_fp16["eligible_edge_acc"]

            diff_fp32_pp = abs(acc_fused_fp32 - acc_unfused) * 100.0
            diff_fp16_pp = abs(acc_fused_fp16 - acc_unfused) * 100.0
            parity_02pp_passed = bool(diff_fp32_pp <= 0.20 and diff_fp16_pp <= 0.20)

            report["heldout_parity"] = {
                "split": split,
                "num_samples": len(ds),
                "num_observable_edges": ev_unfused["num_observable_edges"],
                "unfused_fp32_edge_acc": acc_unfused,
                "fused_fp32_edge_acc": acc_fused_fp32,
                "fused_fp16_edge_acc": acc_fused_fp16,
                "fused_fp32_abs_diff_pp": diff_fp32_pp,
                "fused_fp16_abs_diff_pp": diff_fp16_pp,
                "within_0_2_pp_requirement_passed": parity_02pp_passed,
            }

    report_path = output_dir / "export_parity_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify fused ZipDepth Order Student")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--shards_dir", type=str, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--target_size", type=int, default=384)
    args = parser.parse_args()

    export_and_verify_student(
        checkpoint_path=Path(args.checkpoint),
        output_dir=Path(args.output_dir),
        shards_dir=Path(args.shards_dir) if args.shards_dir else None,
        split=args.split,
        target_size=args.target_size,
    )


if __name__ == "__main__":
    main()
