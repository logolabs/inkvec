"""Compare frozen LayerD and trained peel rankers on shared inkvec candidates."""

import argparse
import json
from pathlib import Path
import time

import inkvec
import numpy as np
from scipy import ndimage
import torch
from torch.nn import functional as F
from transformers import AutoModelForImageSegmentation

from build_order_graph import build_order_graph
from eval_inkvec_candidates import matches_valid_peel, select_candidate
from render_labels import render_svg_labels, set_svg_engine
from train_full_corpus_ddp import DepthAnythingPeel
from zipdepth_order import ZipDepthOrderStudent


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "layerd", "zipdepth", "dav2-base", "dav2", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    device = torch.device("cuda")
    # Leave GPU memory available for the matting model. Candidate generation
    # still uses inkvec; only the benchmark's SVG mask rasterization is on CPU.
    set_svg_engine("legacy", "cpu")

    z = torch.load(args.zipdepth, map_location="cpu", weights_only=True)
    zipdepth = ZipDepthOrderStudent(upsample_unfold=z["upsample_unfold"])
    zipdepth.load_state_dict(z["model_state_dict"])
    zipdepth.eval().fuse_for_inference()
    zipdepth.to(device)
    dav2 = DepthAnythingPeel(args.dav2_base)
    dav2.load_state_dict(torch.load(args.dav2, map_location="cpu", weights_only=True)["model_state_dict"])
    dav2.eval().to(device)
    del z
    layerd = AutoModelForImageSegmentation.from_pretrained(
        args.layerd, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    ).eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]

    def matte(rgb, size):
        rgb = F.interpolate(rgb, size=(size, size), mode="bilinear", align_corners=False)
        logits = layerd((rgb - mean) / std)[-1].float()
        return F.interpolate(logits.sigmoid(), size=(384, 384), mode="bilinear", align_corners=False)

    models = {
        "zipdepth": (zipdepth, torch.bfloat16),
        "dav2": (dav2, torch.bfloat16),
        "layerd_512": (lambda rgb: matte(rgb, 512), torch.float16),
        "layerd_1024": (lambda rgb: matte(rgb, 1024), torch.float16),
    }
    for name, (model, dtype) in models.items():
        with torch.autocast("cuda", dtype=dtype):
            for _ in range(3):
                scores = model(torch.zeros((1, 3, 384, 384), device=device))
        assert scores.shape == (1, 1, 384, 384), (name, scores.shape)
        assert scores.isfinite().all(), name
        print(f"{name} warmed up", flush=True)

    with args.manifest.open(encoding="utf-8") as file:
        records = [rec for rec in map(json.loads, file) if rec["split"] == "test"]
    np.random.default_rng(42).shuffle(records)
    rows, families = [], set()
    for rec in records:
        if rec["family_id"] in families:
            continue
        gt = render_svg_labels(rec["svg_text"], target_size=384, supersample=2)
        if gt is None:
            continue
        graph = build_order_graph(gt.full_masks, gt.visible_masks, gt.owner_id, gt.valid_mask, gt.rgb)
        if not graph.observable_edges.size or not graph.valid_top_layers.size:
            continue
        truth = gt.visible_masks[graph.valid_top_layers] & gt.valid_mask
        start = time.perf_counter()
        traced = inkvec.trace(gt.rgb, mode="fast")
        candidates = render_svg_labels(traced.svg, target_size=384, supersample=1, max_operations=256)
        masks = candidates.visible_masks if candidates is not None else []
        candidate_ms = (time.perf_counter() - start) * 1000
        valid = [mask.sum() >= 4 and matches_valid_peel(mask & gt.valid_mask, truth, .8, .05) for mask in masks]
        row = {
            "source_id": rec["source_id"], "family_id": rec["family_id"], "domain": rec.get("domain"),
            "peel_depth": rec.get("peel_depth", 0), "candidate_coverage": any(valid),
            "candidate_ms": candidate_ms, "models": {},
        }
        for name, (model, dtype) in models.items():
            start = time.perf_counter()
            rgb = torch.from_numpy(gt.rgb.copy()).to(device).permute(2, 0, 1)[None].float() / 255
            with torch.autocast("cuda", dtype=dtype):
                score = model(rgb)[0, 0].float().cpu().numpy()
            if not np.isfinite(score).all():
                raise RuntimeError(f"Nonfinite scores from {name} on {rec['source_id']}")
            score_ms = (time.perf_counter() - start) * 1000
            idx = select_candidate(score, masks)
            total_ms = candidate_ms + (time.perf_counter() - start) * 1000
            added = False
            if name.startswith("layerd") and not any(valid):
                # Diagnostic only: can a raw matte component supply a missing proposal?
                labels, count = ndimage.label(score >= .5)
                added = any(matches_valid_peel((labels == i) & gt.valid_mask, truth, .8, .05)
                            for i in range(1, count + 1))
            row["models"][name] = {
                "correct": idx is not None and bool(valid[idx]), "selected": idx,
                "score_ms": score_ms, "total_ms": total_ms, "matte_recovers_missing": added,
            }
        rows.append(row)
        families.add(rec["family_id"])
        if len(rows) % 10 == 0:
            print(f"Completed {len(rows)}/{args.count}", flush=True)
        if len(rows) == args.count:
            break
    if len(rows) != args.count:
        raise RuntimeError(f"Found only {len(rows)} eligible distinct test families")

    covered = sum(row["candidate_coverage"] for row in rows)
    report = {
        "samples": len(rows), "covered": covered, "gpu": torch.cuda.get_device_name(),
        "candidate_rasterizer": "legacy CPU",
        "zipdepth_checkpoint": str(args.zipdepth), "dav2_checkpoint": str(args.dav2),
        "layerd_snapshot": str(args.layerd), "models": {}, "rows": rows,
    }
    for name in models:
        results = [row["models"][name] for row in rows]
        report["models"][name] = {
            "correct": sum(result["correct"] for result in results),
            "wrong_when_covered": covered - sum(result["correct"] for result in results),
            "matte_recovers_missing": sum(result["matte_recovers_missing"] for result in results),
            "model_p95_ms": float(np.percentile([r["score_ms"] for r in results], 95)),
            "end_to_end_p95_ms": float(np.percentile([r["total_ms"] for r in results], 95)),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
