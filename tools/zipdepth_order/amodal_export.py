"""Pictures, raw model maps and true shapes of a few drawings, for the Inkvec completion trial.

    python amodal_export.py <subset.jsonl> <out.npz> --dav2 DIR --checkpoint FILE [--size 384]

One record per drawing (the full picture, no peel states), rendered the way the training
pictures are (`vello_zerodisk`). Stored per drawing: the picture, the model's raw value per
pixel (float16, before any normalisation, so pooling and thresholds can be redone anywhere),
the true visible owner of every pixel, the valid mask, the packed full silhouettes, the
structural pairs and the valid top layers. The model does not see the regions, so one map
serves both the true regions and whatever regions a tracer finds in the same picture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dav2", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args()
    device = torch.device("cuda")

    import vello_zerodisk
    from train_full_corpus_ddp import DepthAnythingPeel

    records = [json.loads(line) for line in args.subset.read_text(encoding="utf-8").splitlines() if line.strip()]
    for record in records:
        record.setdefault("split", "test")
    calls = []
    original = vello_zerodisk.derive_svg_labels_from_op_coverage_gpu

    def keeping_silhouettes(*a, **k):
        labels = original(*a, **k)
        calls.append((labels["owner_id"].to(torch.int16).cpu(), labels["full_masks"].cpu().numpy()))
        return labels

    vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = keeping_silhouettes
    samples = vello_zerodisk.build_zero_disk_samples_from_records(
        raw_records=records, split="test", target_size=args.size, n_vars=1, max_ops=64,
        include_peeled=True, device=device, log_stats=True, all_peel_states=True)
    vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = original

    model = DepthAnythingPeel(args.dav2)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model = model.float().to(device).eval()

    out, pointer, kept = {}, 0, []
    with torch.inference_mode():
        for sample in samples:
            while not torch.equal(calls[pointer][0], sample["owner_id"]):
                pointer += 1
            full = calls[pointer][1]
            pointer += 1
            if int(sample["peel_depth"]) != 0:
                continue
            rgb = sample["rgb"].to(device).permute(2, 0, 1).float().unsqueeze(0) / 255
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(rgb, normalize_input=True)
            index = len(kept)
            kept.append({"source_id": str(sample["source_id"]), "domain": str(sample["domain"]),
                         "shapes": int(full.shape[0])})
            out[f"rgb_{index}"] = sample["rgb"].numpy().astype(np.uint8)
            out[f"pred_{index}"] = pred[0, 0].float().cpu().numpy().astype(np.float16)
            out[f"owner_{index}"] = sample["owner_id"].numpy().astype(np.int16)
            out[f"valid_{index}"] = np.packbits(sample["valid_mask_bool"].numpy())
            out[f"full_{index}"] = np.packbits(full, axis=None)
            out[f"pairs_{index}"] = sample["structural_edges"].numpy().astype(np.int16)
            out[f"top_{index}"] = sample["valid_top_layers"].numpy().astype(np.int16)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, index=json.dumps(kept), size=args.size, **out)
    print(f"[AMODAL EXPORT] {len(kept)} drawings of {len(records)} records -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
