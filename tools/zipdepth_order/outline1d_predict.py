"""Answers of the outline model for real queries, and its look-up in a bank of full outlines.

    python outline1d_predict.py <checkpoint> <queries.npz> <out.npz> --manifest FILE --corpus DIR
        [--per_source 60000] [--top 10]

For every query of `outline1d_queries.py`: the completed outline (the model's hidden points in
place of each occlusion stretch, in the picture's pixels), its fingerprint, and the `top` nearest
full outlines of the bank by fingerprint, with their similarity. The bank is built here from the
training corpus through the leak guard (no validation or test drawing, none of their families)
and fingerprinted with the slow copy of the network, which is the one trained on whole outlines.
Bank outlines are returned as stored: in their own drawing's 384-pixel frame.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import outline1d
import train_outline1d as T


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("queries")
    parser.add_argument("out")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--per_source", type=int, default=60000)
    parser.add_argument("--max_svg_kb", type=int, default=150)
    parser.add_argument("--workers", type=int, default=56)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--keep_points", type=int, default=256, help="points of each returned bank outline")
    args = parser.parse_args()
    device = torch.device("cuda")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    layers = saved["args"].get("layers", 6)
    student, teacher = T.OutlineNetT(layers=layers).to(device), T.OutlineNetT(layers=layers).to(device)
    student.load_state_dict(saved["student"])
    teacher.load_state_dict(saved["teacher"])
    student.eval()
    teacher.eval()

    train, _, sources = T.prepare(args)
    rings = torch.from_numpy(train["rings"]).to(device)
    bank = []
    for start in range(0, len(rings), 8192):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x, _, _ = T.features(rings[start:start + 8192].float() / outline1d.QUANT)
            bank.append(T.fingerprint(teacher(x, infill=False)[0]))
    bank = torch.cat(bank)
    print(f"[BANK] {len(bank)} outlines fingerprinted from {sources}", flush=True)

    queries = np.load(args.queries)
    xy, flag, t, chord = (torch.from_numpy(queries[k]).to(device) for k in ("xy", "flag", "t", "chord"))
    completed, vectors = [], []
    for start in range(0, len(xy), 512):
        part = slice(start, start + 512)
        low, high = xy[part].amin(1, keepdim=True), xy[part].amax(1, keepdim=True)
        centre = (low + high) / 2
        scale = ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x, guess, _ = T.features(xy[part], flag[part], t[part], chord[part])
            vector, offset = student(x)
        answer = (guess + offset.float().transpose(1, 2)) * scale + centre
        completed.append(torch.where(flag[part][..., None] > 0.5, answer, xy[part]))
        vectors.append(T.fingerprint(vector))
    completed, vectors = torch.cat(completed), torch.cat(vectors)
    score, index = (vectors @ bank.t()).topk(args.top, dim=1)
    step = rings.shape[1] // args.keep_points
    found = rings[index][:, :, ::step].cpu().numpy()                      # [Q, top, keep, 2], int16 quantised
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, key=queries["key"], completed=completed.cpu().numpy().astype(np.float32),
                        fingerprint=vectors.cpu().numpy().astype(np.float16), bank_rings=found,
                        bank_score=score.cpu().numpy().astype(np.float32), quant=outline1d.QUANT,
                        step=saved.get("step", -1))
    print(f"[OUTLINE PREDICT] {len(completed)} queries answered with the checkpoint of step {saved.get('step')}; "
          f"nearest bank similarity median {float(score[:, 0].median()):.3f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
