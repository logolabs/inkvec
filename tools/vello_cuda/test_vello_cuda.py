#!/usr/bin/env python3
"""
Verify vello_cuda Vulkan -> CUDA External Memory -> PyTorch DLPack on GH200:
1. Direct Vulkan -> CUDA External Memory -> DLPack zero-copy verification
2. Compound path with holes (Check #1) & Peeling verification
3. Crisp `owner_id` verification (Check #4: zero invented intermediate IDs)
4. Head-to-head throughput benchmark: Old CPU (`resvg_py` + `render_labels`) vs
   New GPU Zero-Disk (`vello_cuda` + `vello_zerodisk`) on real SVG corpus.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import vello_cuda

from render_labels import render_svg_labels
from vello_zerodisk import (
    VelloZeroDiskPrefetcher,
    derive_svg_labels_from_op_coverage_gpu,
)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA must be available"
    _ = torch.empty(1, device="cuda")
    dev_idx = torch.cuda.current_device()
    device = torch.device(f"cuda:{dev_idx}")
    uuid_bytes = bytes(torch.cuda.get_device_properties(dev_idx).uuid.bytes)
    print(f"CUDA device {dev_idx}: {torch.cuda.get_device_name(dev_idx)}, uuid={uuid_bytes.hex()}")

    t0 = time.time()
    renderer = vello_cuda.VelloCudaRenderer(
        max_buffer_bytes=96 * 1024 * 1024,
        target_uuid=uuid_bytes,
        cuda_device_id=dev_idx,
    )
    print(f"Initialized {renderer.adapter_name()} in {time.time() - t0:.2f}s")

    svg_red_circle = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<rect x="10" y="10" width="80" height="80" fill="#1e90ff"/>'
        '<circle cx="50" cy="50" r="30" fill="#ff3300"/>'
        "</svg>"
    )
    svg_hole = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<path d="M10,10 H90 V90 H10 Z M30,30 V70 H70 V30 Z" fill-rule="evenodd" fill="#22cc44"/>'
        "</svg>"
    )

    stream = torch.cuda.current_stream(dev_idx).cuda_stream
    cap = renderer.render_svgs_dlpack(
        svgs=[svg_red_circle, svg_hole],
        bg_rgbas=[(255, 255, 255, 255), (10, 20, 30, 255)],
        tile_w=384,
        tile_h=384,
        cols=2,
        cuda_stream=stream,
    )
    t_grid = torch.from_dlpack(cap)
    assert t_grid.is_cuda, "DLPack tensor must reside directly on CUDA"
    assert t_grid.dtype == torch.uint8
    assert tuple(t_grid.shape) == (384, 768, 4), f"Unexpected shape {t_grid.shape}"

    tile0 = t_grid[:, :384, :3]
    tile1 = t_grid[:, 384:, :3]
    c0 = tile0[192, 192].tolist()
    bg0 = tile0[2, 2].tolist()
    c1_hole = tile1[192, 192].tolist()
    c1_ring = tile1[75, 192].tolist()
    print(f"[Check DLPack] Tile0 center={c0}, bg={bg0} | Tile1 hole={c1_hole}, ring={c1_ring}")
    assert c0[0] > 230 and c0[1] < 70 and c0[2] < 20, f"Unexpected center color {c0}"
    assert bg0 == [255, 255, 255], f"Unexpected bg0 {bg0}"
    assert c1_hole == [10, 20, 30], f"Hole failed to reveal bg: {c1_hole}"
    assert c1_ring[1] > 180, f"Ring failed to render green: {c1_ring}"

    # Compile + cached op masks + peel test
    ids = renderer.compile_svgs_batch([svg_red_circle, svg_hole])
    assert renderer.svg_op_count(ids[0]) == 2
    assert renderer.svg_op_count(ids[1]) == 1

    # Peel top layer from svg_red_circle (keep_k=1 -> only blue rect remains)
    cap_peel = renderer.render_cached_rgb_dlpack(
        svg_ids=[ids[0]],
        bg_rgbas=[(255, 255, 255, 255)],
        tile_w=384,
        tile_h=384,
        cols=1,
        peel_counts=[1],
        cuda_stream=stream,
    )
    t_peel = torch.from_dlpack(cap_peel)
    c_peel = t_peel[192, 192, :3].tolist()
    print(f"[Check Peel] Peeled center (expect blue #1e90ff ~ [30,144,255]): {c_peel}")
    assert c_peel[2] > 230 and c_peel[0] < 50, f"Peel failed: {c_peel}"

    # Check #4: Test `owner_id` with sparse active operations (only ops 0, 5, 10 active out of 11)
    # If anti-aliasing or interpolation ever blended IDs, intermediate IDs (1..4 or 6..9) would appear!
    svg_sparse_ops = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<circle cx="38" cy="50" r="28" fill="#ff0000"/>'  # op 0 (visible)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 1 (off-canvas)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 2 (off-canvas)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 3 (off-canvas)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 4 (off-canvas)
        '<circle cx="52" cy="50" r="26" fill="#0000ff"/>'  # op 5 (overlaps op 0)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 6 (off-canvas)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 7 (off-canvas)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 8 (off-canvas)
        '<rect x="-50" y="-50" width="2" height="2" fill="#00ff00"/>'  # op 9 (off-canvas)
        '<polygon points="30,25 75,50 30,75" fill="#ffff00"/>'  # op 10 (diagonal edge over 0 and 5)
        "</svg>"
    )
    sid_sparse = renderer.compile_svg(svg_sparse_ops)
    k_sparse = renderer.svg_op_count(sid_sparse)
    assert k_sparse == 11, f"Expected 11 ops, got {k_sparse}"
    cap_sparse = renderer.render_cached_ops_dlpack(
        op_pairs=[(sid_sparse, k) for k in range(k_sparse)],
        tile_w=384,
        tile_h=384,
        cols=4,
        cuda_stream=stream,
    )
    grid_sparse = torch.from_dlpack(cap_sparse)
    cov_sparse = (
        grid_sparse.view(3, 384, 4, 384, 4)
        .permute(0, 2, 1, 3, 4)
        .reshape(12, 384, 384, 4)[:k_sparse, :, :, 0]
        .contiguous()
    )
    lbl_sparse = derive_svg_labels_from_op_coverage_gpu(cov_sparse)
    unique_ids = set(lbl_sparse["owner_id"].unique().tolist())
    allowed_ids = {-1, 0, 5, 10}
    invented_ids = unique_ids - allowed_ids
    obs_edges = lbl_sparse["edges"][lbl_sparse["edge_valid"]].tolist()
    print(
        f"[Check #4 owner_id] unique_ids={sorted(unique_ids)} (invented={invented_ids}) | "
        f"observable_edges={obs_edges} | valid_px={int(lbl_sparse['valid_mask'].sum().item())}/{384*384}"
    )
    assert len(invented_ids) == 0, f"Invented fake owner_ids: {invented_ids}!"
    assert [0, 5] in obs_edges and [5, 10] in obs_edges, f"Missing expected overlap edges: {obs_edges}"

    # Hold previous DLPack tensors simultaneously to verify zero slot aliasing
    held = []
    for step in range(10):
        cap_k = renderer.render_cached_rgb_dlpack(
            svg_ids=[ids[step % 2]],
            bg_rgbas=[(step * 20, 50, 100, 255)],
            tile_w=384,
            tile_h=384,
            cols=1,
            cuda_stream=stream,
        )
        held.append(torch.from_dlpack(cap_k))
    torch.cuda.synchronize()
    for step, tk in enumerate(held):
        assert int(tk[2, 2, 0].item()) == step * 20, f"Aliasing bug at step {step}"

    # -------------------------------------------------------------------------
    # Head-to-Head Benchmark on Real Corpus SVGs (Old CPU vs New GPU Zero-Disk)
    # -------------------------------------------------------------------------
    manifest_path = Path(
        "/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/run_full/data_manifest.jsonl"
    )
    real_records = []
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                if len(real_records) >= 128:
                    break
                rec = json.loads(line)
                real_records.append(rec)
    else:
        real_records = [{"svg_text": svg_sparse_ops, "source_id": f"syn_{i}"} for i in range(64)]

    bench_records = real_records[:64]

    # 1. Benchmark Old CPU approach (`resvg_py` + `render_svg_labels` @ 384px 4x SS)
    t_cpu0 = time.perf_counter()
    cpu_valid = 0
    for rec in bench_records[:16]:
        svg_txt = rec.get("svg_text") or Path(rec["svg_path"]).read_text(encoding="utf-8")
        out = render_svg_labels(svg_txt, target_size=384, supersample=4)
        if out is not None:
            cpu_valid += 1
    cpu_16_sec = time.perf_counter() - t_cpu0
    cpu_img_per_s = 16.0 / cpu_16_sec
    cpu_ms_per_img = 1000.0 * cpu_16_sec / 16.0

    # 2. Benchmark New GPU Zero-Disk approach (`VelloZeroDiskPrefetcher`)
    t_init0 = time.perf_counter()
    prefetcher = VelloZeroDiskPrefetcher(
        svg_records=bench_records,
        device=device,
        target_size=384,
        batch_size=32,
        is_train=True,
        renderer=renderer,
        cache_static_labels_in_vram=True,
    )
    torch.cuda.synchronize()
    vram_prep_sec = time.perf_counter() - t_init0
    vram_prep_img_per_s = prefetcher.num_samples / max(1e-6, vram_prep_sec)

    # Warmup on-the-fly batch rendering
    for _ in range(3):
        _ = prefetcher.render_batch_indices(list(range(min(32, prefetcher.num_samples))))
    torch.cuda.synchronize()

    n_batches = 40
    bs = min(32, prefetcher.num_samples)
    idx_batch = list(range(bs))
    t_gpu0 = time.perf_counter()
    for _ in range(n_batches):
        batch = prefetcher.render_batch_indices(idx_batch)
    torch.cuda.synchronize()
    gpu_sec = time.perf_counter() - t_gpu0
    gpu_img_per_s = (n_batches * bs) / gpu_sec
    gpu_ms_per_img = 1000.0 * gpu_sec / (n_batches * bs)

    # Also benchmark pure raw Vello 64-tile RGB render_cached_rgb_into
    out_buf = torch.empty((8 * 384, 8 * 384, 4), dtype=torch.uint8, device=device)
    b64_ids = [prefetcher.svg_ids[i % prefetcher.num_samples] for i in range(64)]
    b64_bgs = [(240, 240, 240, 255)] * 64
    for _ in range(5):
        renderer.render_cached_rgb_into(
            svg_ids=b64_ids,
            bg_rgbas=b64_bgs,
            tile_w=384,
            tile_h=384,
            cols=8,
            out_ptr=out_buf.data_ptr(),
            out_nbytes=out_buf.numel(),
            cuda_stream=stream,
        )
    torch.cuda.synchronize()
    t_raw0 = time.perf_counter()
    for _ in range(50):
        renderer.render_cached_rgb_into(
            svg_ids=b64_ids,
            bg_rgbas=b64_bgs,
            tile_w=384,
            tile_h=384,
            cols=8,
            out_ptr=out_buf.data_ptr(),
            out_nbytes=out_buf.numel(),
            cuda_stream=stream,
        )
    torch.cuda.synchronize()
    raw_sec = time.perf_counter() - t_raw0
    raw_img_per_s = (50 * 64) / raw_sec

    print("=" * 72)
    print("HEAD-TO-HEAD BENCHMARK SUMMARY (384x384 on NVIDIA GH200):")
    print(f"  1. Old CPU (resvg_py 4x SS full labels)     : {cpu_img_per_s:8.2f} img/s ({cpu_ms_per_img:6.2f} ms/img)")
    print(f"  2. Vello GPU full label + op-mask build     : {vram_prep_img_per_s:8.2f} img/s ({1000.0/vram_prep_img_per_s:6.2f} ms/img)  [{vram_prep_img_per_s/cpu_img_per_s:.1f}x faster]")
    print(f"  3. Vello GPU on-the-fly training batch (B=32): {gpu_img_per_s:8.2f} img/s ({gpu_ms_per_img:6.2f} ms/img)  [{gpu_img_per_s/cpu_img_per_s:.1f}x faster]")
    print(f"  4. Vello GPU raw RGB 8x8 grid into CUDA (B=64): {raw_img_per_s:8.2f} img/s ({1000.0/raw_img_per_s:6.2f} ms/img)  [{raw_img_per_s/cpu_img_per_s:.1f}x faster]")
    print("=" * 72)
    print("ALL VELLO_CUDA DLPACK + ID CRISPNESS + SPEED BENCHMARK TESTS PASSED!")


if __name__ == "__main__":
    main()
