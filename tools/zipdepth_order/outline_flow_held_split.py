"""Held-out score of the flow-matching outline model, split by the kind of hidden stretch.

    python outline_flow_held_split.py <checkpoint> <data_dir>

The trainer's held-out score mixes the drawing's own hidden stretches (what use will see) with
made-up ones. This prints the same score on: the trainer's mix; the drawing's own stretches
only (every outline that has one); made-up stretches on those same outlines; made-up stretches
on outlines with nothing hidden. The first of the four is the trainer's number.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

import train_outline1d as T
import train_outline_flow as F


def main():
    checkpoint, data_dir = sys.argv[1], sys.argv[2]
    device = torch.device("cuda")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    made = saved["args"]
    model = F.FlowNet(width=made["width"], middle=made["middle"], outer=made["outer"], layers=made["layers"],
                      heads=made["heads"], channels=F.CHANNELS).to(device)
    model.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()})
    held = {key: np.load(f"{data_dir}/held_{key}.npy") for key in T.KEYS}
    gapped = torch.from_numpy(np.flatnonzero(held["gaps"] > 0)).to(device)
    whole = torch.from_numpy(np.flatnonzero(held["gaps"] == 0)).to(device)
    plain = dict(coarse=False, widths=(1.0, 1.0), disturb=False)
    print(f"[SPLIT] {len(held['gaps'])} held-out outlines: {len(gapped)} with a hidden stretch of their own, "
          f"{len(whole)} with none; checkpoint of step {saved.get('step')}", flush=True)

    def run(name, index, real_share):
        views = T.GpuViews(held, device, real_share=real_share)
        fixed = torch.Generator(device=device).manual_seed(1)
        batch = views.batch(len(index), fixed, index=index, **plain)
        scores = F.score(model, batch, made.get("steps", 8), device)
        hidden = float(batch["flag"].mean())
        print(f"[SPLIT] {name:58s} n={len(index):5d} hidden {hidden:.0%}  straight line {scores['overlap_straight_line']:.3f}  "
              f"one step {scores['overlap_one_step']:.3f}  one sample {scores['overlap_many_steps']:.3f}  "
              f"best of 4 {scores['overlap_best_of_4']:.3f}", flush=True)

    everything = torch.arange(len(held["gaps"]), device=device)
    run("the trainer's mix (all outlines)", everything, 0.6)
    run("own hidden stretches only (outlines that have one)", gapped, 1.0)
    run("made-up stretches on those same outlines", gapped, 0.0)
    run("made-up stretches on outlines with nothing hidden", whole, 0.0)
    has_edge = torch.from_numpy(np.flatnonzero((held["gaps"] > 0) & held["has_edge"].any(1))).to(device)
    no_edge = torch.from_numpy(np.flatnonzero((held["gaps"] > 0) & ~held["has_edge"].any(1))).to(device)
    if len(has_edge):
        run("own stretches, a real occlusion edge is known", has_edge, 1.0)
    if len(no_edge):
        run("own stretches, no single occlusion edge", no_edge, 1.0)


if __name__ == "__main__":
    main()
