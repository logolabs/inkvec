#!/usr/bin/env python3
"""
Student & Teacher Runtime, Memory, and Latency Benchmark (`benchmark_device.py`)
================================================================================
Implements Section 6 and Section 11 Deliverable #10:
Measures parameter counts, single-image latency (mean, p50, p95, p99 ms), batched
throughput (imgs/sec), and peak memory across:
- Mobile/NPU path (`upsample_unfold=False`) vs GPU unfold path (`upsample_unfold=True`)
- Unfused training branches vs fused inference (`fuse_for_inference()`)
- Resolutions (`384x384` and `512x512`) and precisions (`fp32`, `bf16`, `fp16`)
- Optional comparison against the 1536x1536 `Illustrator's Depth` teacher.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from zipdepth_order import ZipDepthOrderStudent


def benchmark_model_variant(
    model: torch.nn.Module,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    precision: str = "fp16",
    warmup_iters: int = 20,
    bench_iters: int = 100,
) -> Dict[str, float]:
    model.eval()
    B, C, H, W = input_shape

    if precision == "fp16" and device.type == "cuda":
        x = torch.randn(B, C, H, W, device=device, dtype=torch.float16)
        model_run = model.half()
    elif precision == "bf16" and device.type == "cuda":
        x = torch.randn(B, C, H, W, device=device, dtype=torch.bfloat16)
        model_run = model.bfloat16()
    else:
        x = torch.randn(B, C, H, W, device=device, dtype=torch.float32)
        model_run = model.float()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model_run(x, normalize_input=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms: List[float] = []
        t_total_start = time.perf_counter()
        for _ in range(bench_iters):
            t0 = time.perf_counter()
            _ = model_run(x, normalize_input=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_sec = time.perf_counter() - t_total_start

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )
    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "batch_size": B,
        "resolution": H,
        "precision": precision,
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50.0)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "throughput_imgs_per_sec": float((B * bench_iters) / max(1e-6, total_sec)),
        "peak_memory_mb": round(peak_mem_mb, 2),
    }


def run_full_benchmark(
    output_json: Optional[Path] = None,
    device_str: Optional[str] = None,
    bench_iters: int = 100,
) -> Dict[str, Any]:
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    results: List[Dict[str, Any]] = []
    precisions = ["fp32", "bf16", "fp16"] if device.type == "cuda" else ["fp32"]

    for upsample_unfold in [False, True]:
        variant_label = "gpu_unfold" if upsample_unfold else "mobile_npu_shift"
        for fused in [False, True]:
            for res in [384, 512]:
                for prec in precisions:
                    # Single-image latency (B=1)
                    student = ZipDepthOrderStudent(upsample_unfold=upsample_unfold).to(device)
                    if fused:
                        student.fuse_for_inference()
                    n_params = student.count_parameters()

                    b1_stats = benchmark_model_variant(
                        student,
                        input_shape=(1, 3, res, res),
                        device=device,
                        precision=prec,
                        warmup_iters=15,
                        bench_iters=bench_iters,
                    )
                    # Batched throughput (B=32) on primary 384 resolution
                    if res == 384 and fused and prec in ("bf16", "fp16"):
                        b32_stats = benchmark_model_variant(
                            student,
                            input_shape=(32, 3, res, res),
                            device=device,
                            precision=prec,
                            warmup_iters=10,
                            bench_iters=max(20, bench_iters // 2),
                        )
                        b1_stats["batch32_throughput_imgs_per_sec"] = b32_stats["throughput_imgs_per_sec"]
                        b1_stats["batch32_peak_memory_mb"] = b32_stats["peak_memory_mb"]

                    b1_stats.update(
                        {
                            "variant": variant_label,
                            "upsample_unfold": upsample_unfold,
                            "fused": fused,
                            "num_parameters": n_params,
                        }
                    )
                    results.append(b1_stats)

    summary = {
        "device_type": device.type,
        "device_name": dev_name,
        "benchmarks": results,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ZipDepth Order Student latency and throughput")
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()

    run_full_benchmark(
        output_json=Path(args.output_json) if args.output_json else None,
        device_str=args.device,
        bench_iters=args.iters,
    )


if __name__ == "__main__":
    main()
