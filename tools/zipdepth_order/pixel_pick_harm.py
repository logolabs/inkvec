"""How much do wrong top and bottom picks cost? Scored against the picture, not the file order.

    python pixel_pick_harm.py <out.npz> --shards_dir DIR [--checkpoint FILE]
        [--dav2 DIR | --da3_source DIR --da3_weights DIR]

The top pick is the visible shape with the highest mean value. Peeling it is harmless when its
whole silhouette is visible; the cost of a wrong pick is the share of its silhouette that other
shapes cover (`top_covered`). The bottom pick is the shape with the lowest mean value; its cost
is the share of its visible pixels that lie inside the silhouette of another visible shape
(`bottom_sits_on`): a true bottom shape lies on nothing. Both costs come from the full
silhouettes the label builder computes, so a pick is judged by what the picture shows and a
tolerance can be set, which the stored right/wrong answer does not allow.

Printed: the share of pictures whose pick costs at most 0, 1, 5, 10 and 25 %, the same for a
shape picked at random, and the share within 5 % when only the pictures with the clearest gap
between the pick and the runner-up are answered.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import torch

from pixel_pair_visibility import calls_of_pictures, unpack_silhouettes, validation_with_silhouettes

MAX_OPS = 64
LEVELS = (0.0, 0.01, 0.05, 0.10, 0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--dav2", default="")
    parser.add_argument("--da3_source", default="")
    parser.add_argument("--da3_weights", default="")
    parser.add_argument("--shards_dir", required=True)
    parser.add_argument("--split", default="val")
    args = parser.parse_args()
    from torch.utils.data import DataLoader

    from order_losses import pool_region_scores, valid_foreground_norm
    from svg_order_dataset import collate_order_batch

    device = torch.device("cuda")
    if args.da3_source:
        from layer_da3 import DepthAnything3Order

        model = DepthAnything3Order(args.da3_source, args.da3_weights)
    else:
        from train_full_corpus_ddp import DepthAnythingPeel

        model = DepthAnythingPeel(args.dav2)
    if args.checkpoint is not None:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"], strict=True)
    model = model.float().to(device).eval()
    data, calls = validation_with_silhouettes(args.shards_dir, args.split)
    call_of = calls_of_pictures(data, calls)
    loader = DataLoader(data, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_order_batch)
    keys = ("picture", "shapes", "top_covered", "top_stored_right", "top_gap", "top_random", "bottom_sits_on",
            "bottom_gap", "bottom_random")
    rows = {key: [] for key in keys}
    picture = 0
    with torch.inference_mode():
        for batch in loader:
            owner = batch["owner_id"].to(device)
            valid = batch["valid_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(batch["rgb"].to(device), normalize_input=True)
            pred = pred[:, 0].float() if pred.dim() == 4 else pred.float()
            norm, _ = valid_foreground_norm(pred, valid.bool() & (owner >= 0) & (owner < MAX_OPS))
            scores, support, _ = pool_region_scores(norm_pred=norm, owner_id=owner, valid_mask=valid,
                                                    boundary_mask=batch["boundary_mask"].to(device),
                                                    max_ops=MAX_OPS)
            scores, support = scores.cpu().numpy(), support.cpu().numpy()
            for row, meta in enumerate(batch["eval_meta"]):
                index = picture
                picture += 1
                visible = [int(op) for op in meta["visible_op_ids"] if int(op) < MAX_OPS and support[row, int(op)]]
                if len(visible) < 2:
                    continue
                full = torch.from_numpy(unpack_silhouettes(calls[call_of[index]])).to(device)
                count = full.shape[0]
                own = owner[row].unsqueeze(0) == torch.arange(count, device=device).view(-1, 1, 1)
                footprint = full.flatten(1).sum(1).float()
                shown = own.flatten(1).sum(1).float()
                covered = (1 - shown / footprint.clamp_min(1)).cpu().numpy()
                ids = torch.as_tensor(visible, device=device)
                others = full[ids].sum(0)                         # how many visible silhouettes cover a pixel
                on_other = ((others.unsqueeze(0) - full[ids].long()) > 0) & own[ids]
                sits_on = (on_other.flatten(1).sum(1).float() / shown[ids].clamp_min(1)).cpu().numpy()
                value = scores[row, visible]
                order = np.argsort(value)
                top, bottom = int(order[-1]), int(order[0])
                rows["picture"].append(index)
                rows["shapes"].append(len(visible))
                rows["top_covered"].append(float(covered[visible[top]]))
                rows["top_stored_right"].append(visible[top] in {int(op) for op in meta["valid_top_layers"]})
                rows["top_gap"].append(float(value[order[-1]] - value[order[-2]]))
                rows["top_random"].append([float((covered[visible] <= level).mean()) for level in LEVELS])
                rows["bottom_sits_on"].append(float(sits_on[bottom]))
                rows["bottom_gap"].append(float(value[order[1]] - value[order[0]]))
                rows["bottom_random"].append([float((sits_on <= level).mean()) for level in LEVELS])
    table = {key: np.asarray(value) for key, value in rows.items()}
    drawing = np.array([re.sub(r"__next_peel\d+$", "", str(data.samples[k]["source_id"])) for k in table["picture"]])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, drawing=drawing, **table)
    print(f"[PICK HARM] {args.out.name}: {len(drawing)} pictures of {len(set(drawing.tolist()))} drawings; "
          f"stored top pick {table['top_stored_right'].mean():.4f}")
    for side, cost, gap, chance in (("top pick, share of its silhouette covered", table["top_covered"],
                                     table["top_gap"], table["top_random"]),
                                    ("bottom pick, share of it lying on another shape", table["bottom_sits_on"],
                                     table["bottom_gap"], table["bottom_random"])):
        print(f"  -- {side}")
        for k, level in enumerate(LEVELS):
            fine = cost <= level
            bad_drawings = len(set(drawing[~fine].tolist()))
            print(f"     at most {level:>4.0%}: {fine.mean():.4f}  (random shape {chance[:, k].mean():.4f}; "
                  f"{int((~fine).sum())} pictures in {bad_drawings} drawings above)")
        sure = np.argsort(-gap)
        print("     within 5 % when only the clearest are answered: " + "  ".join(
            f"{int(share * 100)}%: {(cost[sure[: int(share * len(sure))]] <= 0.05).mean():.4f}"
            for share in (0.5, 0.7, 0.8, 0.9, 1.0)), flush=True)


if __name__ == "__main__":
    main()
