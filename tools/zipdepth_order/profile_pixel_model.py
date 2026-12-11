"""Where does a training step of a pixel model spend the GPU? One GPU, no DDP, synthetic input.

    python profile_pixel_model.py <report.json> [--dav2 DIR | --da3_source DIR --da3_weights DIR]
        [--batch 32 64] [--size 384] [--steps 15] [--variants base cl bf16 cl+bf16 cl+bf16+flat]

Every variant is one set of the `perf_kit.pixel` switches, measured compiled, with gradient clipping
in the step as in training:
    cl    convolution weights and input in NHWC (no layout conversion around cuDNN)
    bf16  the transformer trunk's token stream kept in bf16 (changes rounding: gate on validation)
    flat  all gradients in one fp32 buffer: zero and clip are one kernel each
    eager no torch.compile (for reference)
Reported per variant and batch: images per second, share of the GPU's BF16 peak (MFU), the GPU's
idle share inside the step and its kernel families (perf_kit.telemetry), peak memory, the input
precision the linear / convolution layers receive, and the output's difference from `base` on the
same input (0 for the exact switches).

The loss is the mean of the output: the model's own kernels are what is measured, not the ranking
loss (which is small beside a 25M to 350M network).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from perf_kit import pixel
from perf_kit.telemetry import summarize


def build(args, device):
    if args.da3_source:
        from layer_da3 import DepthAnything3Order

        return DepthAnything3Order(args.da3_source, args.da3_weights).to(device), "depth_anything_3_mono_large"
    if args.dav2:
        from train_full_corpus_ddp import DepthAnythingPeel

        return DepthAnythingPeel(args.dav2).to(device), "depth_anything_v2_small"
    from zipdepth_order import ZipDepthOrderStudent

    return ZipDepthOrderStudent(upsample_unfold=False).to(device), "zipdepth"


def layer_precisions(model, images):
    """Input precision of every linear and convolution layer, and SDPA calls, in one forward."""
    seen, hooks = Counter(), []

    def note(module, inputs):
        seen[f"{type(module).__name__}:{str(inputs[0].dtype).replace('torch.', '')}"] += 1

    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
            hooks.append(module.register_forward_pre_hook(note))
    original, calls = F.scaled_dot_product_attention, Counter()

    def counted(*a, **k):
        calls[str(a[0].dtype).replace("torch.", "")] += 1
        return original(*a, **k)

    F.scaled_dot_product_attention = counted
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(images, normalize_input=False).float()
    finally:
        F.scaled_dot_product_attention = original
        for hook in hooks:
            hook.remove()
    return dict(seen), dict(calls), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--dav2", type=str, default="")
    parser.add_argument("--da3_source", type=str, default="")
    parser.add_argument("--da3_weights", type=str, default="")
    parser.add_argument("--batch", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--variants", nargs="+", default=["base", "cl", "bf16", "cl+bf16", "cl+bf16+flat"])
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    rows, reference, flops = [], {}, None
    probe = torch.Generator(device="cpu").manual_seed(0)
    fixed = torch.rand(4, 3, args.size, args.size, generator=probe).to(device)
    for variant in args.variants:
        switches = set(variant.split("+"))
        model, name = build(args, device)
        changed = {}
        if "bf16" in switches:
            changed = pixel.bf16_trunk(model)
        if "cl" in switches:
            pixel.channels_last(model)
        if flops is None:
            flops = pixel.step_flops(model, fixed[:2], normalize_input=False)
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        flat = pixel.FlatGrad(params) if "flat" in switches else None
        optimizer = torch.optim.Adam(params, lr=1e-7, fused=True)
        model.eval()
        probe_in = fixed.contiguous(memory_format=torch.channels_last) if "cl" in switches else fixed
        precisions, sdpa, out = layer_precisions(model, probe_in)
        model.train()
        reference.setdefault("out", out)
        difference = float((out - reference["out"]).abs().max() / reference["out"].abs().max())
        forward = model if "eager" in switches else torch.compile(model)
        for batch in args.batch:
            images = torch.randn(batch, 3, args.size, args.size, device=device)
            if "cl" in switches:
                images = images.contiguous(memory_format=torch.channels_last)

            def step():
                if flat is not None:
                    flat.zero()
                else:
                    optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = forward(images, normalize_input=False)
                pred.float().mean().backward()
                if flat is not None:
                    flat.clip(1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, foreach=True)
                optimizer.step()

            try:
                for _ in range(6):
                    step()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                for _ in range(args.steps):
                    step()
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                per_s = batch * args.steps / wall
                row = {"model": name, "variant": variant, "batch": batch, "changed": changed,
                       "images_per_second": round(per_s, 1), "step_ms": round(1000 * wall / args.steps, 1),
                       "tflops": round(per_s * flops / 1e12, 1), "mfu": round(per_s * flops / pixel.PEAK_BF16, 4),
                       "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                       "output_difference_from_base": round(difference, 5),
                       "layer_input_precision": precisions, "sdpa_calls_by_precision": sdpa}
                from torch.profiler import ProfilerActivity, profile

                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    start = time.perf_counter()
                    for _ in range(4):
                        step()
                    torch.cuda.synchronize()
                    profiled_wall = time.perf_counter() - start
                summary = summarize(prof, 4, profiled_wall, top=10)
                row.update(gpu_idle_in_step=summary["gpu_idle"], kernels_per_step=summary["kernels_per_step"],
                           families_s_per_step=summary["families_s_per_step"], top_kernels=summary["top"])
            except Exception as error:  # noqa: BLE001 - e.g. the compiler failing, or out of memory
                row = {"model": name, "variant": variant, "batch": batch, "error": repr(error)[:400]}
            rows.append(row)
            print("[PIXEL PERF] " + json.dumps(row), flush=True)
        del model, forward, optimizer, flat, params
        torch._dynamo.reset()
        torch.cuda.empty_cache()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"device": torch.cuda.get_device_name(), "flops_per_image_fwd_bwd": flops,
                                       "rows": rows}, indent=1), encoding="utf-8")
    print("[PIXEL PERF SUMMARY] flops/img %.1f G" % (flops / 1e9))
    for row in rows:
        if "error" in row:
            print(f"  {row['variant']:>16} b{row['batch']:<3} ERROR {row['error'][:120]}")
        else:
            print(f"  {row['variant']:>16} b{row['batch']:<3} {row['images_per_second']:7.1f} img/s  "
                  f"MFU {100 * row['mfu']:5.1f}%  idle {row['gpu_idle_in_step']}  "
                  f"mem {row['peak_memory_gb']} GB  diff {row['output_difference_from_base']}")


if __name__ == "__main__":
    main()
