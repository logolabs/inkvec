"""How much do the library candidates know, before any completer reads them?

    python outline_retrieve_check.py <embedder.pt> <data_dir> [--library 500000]

For the held-out outlines' own hidden stretches (none of them is in the library): the ten
candidates are looked up and laid on as in training, and each candidate's proposal for the
hidden stretch is scored on its own against the truth (overlap of the whole loop). Printed: the
straight line, the first candidate, the best of the ten (which a perfect reader could reach by
picking), how the best fit on the visible edge does (a rule a reader could learn), and how
often a near twin of the shape is in the library at all.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

import outline_retrieve as R
import train_outline1d as T


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("embedder")
    parser.add_argument("data_dir")
    parser.add_argument("--library", type=int, default=500000)
    args = parser.parse_args()
    device = torch.device("cuda")
    every = np.load(f"{args.data_dir}/train_rings.npy", mmap_mode="r")
    size = min(args.library, len(every))
    ids = torch.randperm(len(every), generator=torch.Generator().manual_seed(0))[:size].sort().values.numpy()
    rings = torch.from_numpy(np.ascontiguousarray(every[ids])).to(device)
    library = R.Library(rings, args.embedder, device, size=len(rings))
    held = {key: np.load(f"{args.data_dir}/held_{key}.npy") for key in T.KEYS}
    views = T.GpuViews(held, device, real_share=1.0)
    fixed = torch.Generator(device=device).manual_seed(1)
    batch = views.batch(len(views.gapped), fixed, index=views.gapped, coarse=False, widths=(1.0, 1.0), disturb=False)
    rows = {"line": [], "first": [], "best": [], "by_fit": [], "alike": [], "miss": []}
    for at in range(0, len(batch["xy"]), 256):
        part = {k: v[at:at + 256] for k, v in batch.items()}
        _, guess, target = T.features(part["xy"], part["flag"], part["t"], part["chord"], part["truth"])
        on = part["flag"] > 0.5
        cands = library.read(part).reshape(len(guess), R.SHOWN, 4, -1)
        loops = guess[:, None] + cands[:, :, :2].transpose(2, 3) * on[:, None, :, None]       # [B, S, N, 2]
        overlap = torch.stack([T.loop_overlap(loops[:, k], target) for k in range(R.SHOWN)], 1)
        miss = cands[:, :, 3, 0]
        rows["line"].append(T.loop_overlap(guess, target))
        rows["first"].append(overlap[:, 0])
        rows["best"].append(overlap.amax(1))
        rows["by_fit"].append(overlap.gather(1, miss.argmin(1, keepdim=True))[:, 0])
        rows["alike"].append(cands[:, 0, 2, 0])
        rows["miss"].append(miss.amin(1))
    got = {k: torch.cat(v).float() for k, v in rows.items()}
    print(f"[CHECK] {len(got['line'])} held-out outlines with a hidden stretch of their own; library {len(rings)} outlines")
    print(f"[CHECK] straight line {got['line'].mean():.3f} | first candidate {got['first'].mean():.3f} | candidate that fits the visible "
          f"edge best {got['by_fit'].mean():.3f} | best of the ten (perfect picking) {got['best'].mean():.3f}")
    print(f"[CHECK] better of straight line and best candidate, per outline: {torch.maximum(got['line'], got['best']).mean():.3f}")
    for low, high in ((0.0, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        pick = (got["alike"] >= low) & (got["alike"] < high)
        if pick.any():
            print(f"[CHECK]   nearest fingerprint similarity {low:.1f}-{high:.1f}: {int(pick.sum()):4d} outlines ({pick.float().mean():.0%})  "
                  f"line {got['line'][pick].mean():.3f}  first {got['first'][pick].mean():.3f}  best of ten {got['best'][pick].mean():.3f}")
    for low, high in ((0.0, 0.01), (0.01, 0.03), (0.03, 0.06), (0.06, 9.0)):
        pick = (got["miss"] >= low) & (got["miss"] < high)
        if pick.any():
            print(f"[CHECK]   best fit on the visible edge {low:.2f}-{high:.2f} (half-sizes): {int(pick.sum()):4d} outlines ({pick.float().mean():.0%})  "
                  f"line {got['line'][pick].mean():.3f}  by fit {got['by_fit'][pick].mean():.3f}  best of ten {got['best'][pick].mean():.3f}")


if __name__ == "__main__":
    main()
