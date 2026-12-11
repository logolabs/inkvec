"""Measure steady-state, GPU-resident RADIO inference and estimated dense MFU."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from layer_radio import RADIO_PATCH, RadioEncoder


def dense_flops(size, width, blocks, prefix):
    tokens = (size // RADIO_PATCH) ** 2 + prefix
    return blocks * (24 * tokens * width**2 + 4 * tokens**2 * width)


@torch.inference_mode()
def benchmark_variant(encoder, precision, size, batch, repeats, peak):
    images = torch.randint(0, 256, (batch, 3, size, size), dtype=torch.uint8, device="cuda")
    model = encoder.encoder.model
    projection = model.blocks[0].attn.qkv
    parameters = {}

    def record(module, inputs):
        parameters["qkv_input_dtype"] = str(inputs[0].dtype)
        parameters["qkv_weight_dtype"] = str(module.weight.dtype)

    probe = projection.register_forward_pre_hook(record)
    features = encoder(images)
    probe.remove()
    for _ in range(3):
        encoder(images)
    torch.cuda.synchronize()
    flops = dense_flops(size, model.embed_dim, len(model.blocks),
                        model.patch_generator.num_skip)

    def timed(label, forward):
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before.record()
        for _ in range(repeats):
            forward()
        after.record()
        after.synchronize()
        seconds = before.elapsed_time(after) / 1000
        rate = batch * repeats / seconds
        throughput = rate * flops / 1e12
        row = {"precision": precision, "size": size, "batch": batch, "mode": label,
               "images_per_second": rate, "milliseconds_per_batch": 1000 * seconds / repeats,
               "estimated_dense_tflops": throughput, "estimated_mfu": throughput / peak,
               "feature_dtype": str(features.dtype),
               "sdpa_enabled_in_backbone": bool(model.blocks[0].attn.fused_attn), **parameters}
        print(f"[RADIO PERF] {json.dumps(row)}", flush=True)
        return row

    rows = [timed("eager", lambda: encoder(images))]
    if precision == "bf16":
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                captured = encoder(images)
            graph.replay()
            torch.cuda.synchronize()
        except RuntimeError as error:
            print(f"[RADIO PERF] CUDA graph unavailable, batch {batch}: {error}", flush=True)
        else:
            torch.testing.assert_close(captured, features, rtol=0.02, atol=0.02)
            rows.append(timed("cuda_graph", graph.replay))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    parser.add_argument("--baseline-batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--peak-tflops", type=float, default=990)
    args = parser.parse_args()
    if args.size < 256 or args.size % 16 or min(*args.batch_sizes, args.baseline_batch, args.repeats) < 1:
        parser.error("Supply a size divisible by 16 and positive batch sizes and repeats")
    if args.peak_tflops <= 0:
        parser.error("--peak-tflops must be positive")
    torch.manual_seed(2026)
    encoder = RadioEncoder("cuda", local_only=True, force_bf16=False)
    rows = benchmark_variant(encoder, "original_loader", args.size, args.baseline_batch,
                             args.repeats, args.peak_tflops)
    example = torch.randint(0, 256, (1, 3, args.size, args.size), dtype=torch.uint8, device="cuda")
    reference = encoder(example).float()
    encoder.encoder.to(dtype=torch.bfloat16)
    encoder.encoder.input_conditioner.dtype = torch.bfloat16
    tested = encoder(example).float()
    similarity = F.cosine_similarity(reference, tested, dim=-1)
    parity = {"mean_patch_cosine": float(similarity.mean()),
              "minimum_patch_cosine": float(similarity.min())}
    print(f"[RADIO PARITY] {json.dumps(parity)}", flush=True)
    for batch in args.batch_sizes:
        torch.cuda.empty_cache()
        rows.extend(benchmark_variant(encoder, "bf16", args.size, batch, args.repeats, args.peak_tflops))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"device": torch.cuda.get_device_name(),
                                      "peak_tflops": args.peak_tflops, "parity": parity,
                                      "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
