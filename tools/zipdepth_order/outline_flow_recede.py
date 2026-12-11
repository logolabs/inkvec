"""Does the hidden outline bulge out past the straight line across the gap, or recede inside it?

    python outline_flow_recede.py <checkpoint> <data_dir>

The owner's point: a cover can hide a hollow (a crescent seen as a half disc), so the true
outline lies INSIDE the straight line between the two junctions, and a model that expects
shapes to continue outward gets it wrong. For the held-out outlines' own hidden stretches and
for made-up ones this prints how often the truth recedes, how the model scores in each case,
and how often its answer is on the right side of the line.
"""

from __future__ import annotations

import sys

import numpy as np
import torch

import train_outline1d as T
import train_outline_flow as F


def area(loop):
    """Enclosed area of closed loops [B, N, 2] (unsigned)."""
    x, y = loop[..., 0], loop[..., 1]
    return 0.5 * (x * torch.roll(y, -1, 1) - torch.roll(x, -1, 1) * y).sum(1).abs()


@torch.inference_mode()
def main():
    checkpoint, data_dir = sys.argv[1], sys.argv[2]
    device = torch.device("cuda")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    made = saved["args"]
    model = F.FlowNet(width=made["width"], middle=made["middle"], outer=made["outer"], layers=made["layers"],
                      heads=made["heads"], channels=F.CHANNELS).to(device)
    model.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()})
    model.eval()
    held = {key: np.load(f"{data_dir}/held_{key}.npy") for key in T.KEYS}
    gapped = torch.from_numpy(np.flatnonzero(held["gaps"] > 0)).to(device)
    plain = dict(coarse=False, widths=(1.0, 1.0), disturb=False)

    def run(name, real_share):
        views = T.GpuViews(held, device, real_share=real_share)
        fixed = torch.Generator(device=device).manual_seed(1)
        batch = views.batch(len(gapped), fixed, index=gapped, **plain)
        base, guess, target = T.features(batch["xy"], batch["flag"], batch["t"], batch["chord"], batch["truth"])
        on = (batch["flag"] > 0.5).float()
        generator = torch.Generator(device=device).manual_seed(7)
        _, first = F.sample(model, base, on, 1, generator)
        answer = guess + first
        line, truth, mine = area(guess), area(target), area(answer)
        change = (truth - line) / line.clamp_min(1e-6)                 # > 0: the shape continues past the line
        mine_change = (mine - line) / line.clamp_min(1e-6)
        score, base_score = T.loop_overlap(answer, target), T.loop_overlap(guess, target)
        print(f"[RECEDE] {name}: {len(gapped)} outlines", flush=True)
        for label, pick in (("truth bulges out by over 2 % of the area", change > 0.02),
                            ("truth within 2 % of the straight line", change.abs() <= 0.02),
                            ("truth recedes by over 2 % of the area", change < -0.02)):
            if pick.any():
                right = ((mine_change > 0) == (change > 0))[pick].float().mean()
                print(f"[RECEDE]   {label:42s} share {float(pick.float().mean()):.2f}  straight line "
                      f"{float(base_score[pick].mean()):.3f}  one step {float(score[pick].mean()):.3f}  "
                      f"answer on the right side {float(right):.2f}  true change {float(change[pick].mean()):+.2f}  "
                      f"answer's change {float(mine_change[pick].mean()):+.2f}", flush=True)

    run("the drawing's own hidden stretches", 1.0)
    run("made-up stretches on the same outlines", 0.0)


if __name__ == "__main__":
    main()
