"""A bank of full silhouettes from training drawings, for completion by lookup. No model.

    python amodal_bank_export.py <manifest.jsonl> <out.npz> [--split train] [--side 128] [--skip svg-stack]
        [--corpus DIR --per_source N]

With --corpus the bank is built from the training corpus the pixel trainer reads (the kept
parquet tables), through the trainer's own leak guard: no drawing of the manifest's validation
or test split, and none of their families, enters the bank.

Every shape of every drawing of the split is rendered alone (the label builder's full masks),
reduced to `side` x `side` in the picture's own frame, and stored packed. Shapes smaller than
64 pixels of the 384 frame and exact repeats are dropped. The bank holds shapes only: no
pictures, no file names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--skip", nargs="*", default=["svg-stack"])
    parser.add_argument("--corpus", default="", help="folder of the kept parquet tables")
    parser.add_argument("--per_source", type=int, default=20000)
    args = parser.parse_args()
    device = torch.device("cuda")

    import vello_zerodisk

    records = []
    if args.corpus:
        from train_full_corpus_ddp import gather_rank_svg_records

        found, _ = gather_rank_svg_records(0, 1, Path(args.corpus), args.manifest, max_ops=64,
                                           include_diagrams=True, max_records_per_source=args.per_source)
        records = [r for r in found if r.get("domain") not in args.skip and not r.get("is_peeled") and r.get("svg_text")]
    else:
        with open(args.manifest, encoding="utf-8") as lines:
            for line in lines:
                if line.strip():
                    record = json.loads(line)
                    if (record.get("split") == args.split and not record.get("is_peeled")
                            and record.get("domain") not in args.skip and record.get("svg_text")):
                        records.append(record)
    print(f"[BANK] {len(records)} drawings to render", flush=True)
    shapes, domains, seen = [], [], set()
    state = {"domain": ""}
    original = vello_zerodisk.derive_svg_labels_from_op_coverage_gpu

    def keeping(*a, **k):
        labels = original(*a, **k)
        full = labels["full_masks"].float()
        big = full.flatten(1).sum(1) >= 64
        if big.any():
            small = F.adaptive_avg_pool2d(full[big].unsqueeze(1), args.side).squeeze(1) >= 0.5
            for mask in small.cpu().numpy():
                packed = np.packbits(mask)
                key = hashlib.md5(packed.tobytes()).digest()
                if key not in seen and mask.any():
                    seen.add(key)
                    shapes.append(packed)
                    domains.append(state["domain"])
        return labels

    vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = keeping
    for start in range(0, len(records), 256):
        chunk = records[start:start + 256]
        by_domain = {}
        for record in chunk:
            by_domain.setdefault(record.get("domain", ""), []).append(record)
        for domain, group in by_domain.items():
            state["domain"] = domain
            vello_zerodisk.build_zero_disk_samples_from_records(
                raw_records=group, split="bank", target_size=384, n_vars=1, max_ops=64,
                include_peeled=False, device=device, log_stats=False, all_peel_states=False)
        vello_zerodisk.reset_vello_cuda_renderer()
    vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = original
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, shapes=np.stack(shapes), domain=np.array(domains), side=args.side)
    print(f"[BANK] {len(shapes)} distinct shapes from {len(records)} drawings of split {args.split}", flush=True)


if __name__ == "__main__":
    main()
