"""Does the model pick a right topmost shape and a right bottommost shape? A held-out score.

Every visible shape gets the mean of the model's value over its visible pixels (the same pooling
as the ordering score). The top pick is the shape with the highest mean; it is right when no
visible shape covers it (`valid_top_layers`, the stored answer). The bottom pick is the shape
with the lowest mean; it is right when it covers no visible shape.

The bottom answer is not stored, so it is rebuilt from the stored pairs: a shape is a valid
bottom when it is the upper shape of no observable pair and of no same-colour ("ambiguous") pair.
A pair whose two visible sides do not touch is in neither list, so a few shapes count as valid
bottoms that are not: the bottom score is slightly lenient. Pictures where every visible shape is
a valid answer are trivial, so each score is also given on the pictures where a wrong pick exists,
beside the score of picking a visible shape at random there.
"""

from __future__ import annotations

import numpy as np
import torch

from order_losses import pool_region_scores, valid_foreground_norm


@torch.inference_mode()
def top_bottom_picks(model, loader, device, max_ops=64, use_bf16=True):
    model.eval()
    tally = {side: {"pictures": 0, "right": 0, "hard": 0, "hard_right": 0, "hard_chance": 0.0}
             for side in ("top", "bottom")}
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        owner = batch["owner_id"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)
        boundary = batch["boundary_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=use_bf16 and device.type == "cuda"):
            pred = model(rgb, normalize_input=True)
        pred = pred[:, 0].float() if pred.dim() == 4 else pred.float()
        norm, _ = valid_foreground_norm(pred, valid.bool() & (owner >= 0) & (owner < max_ops))
        scores, support, _ = pool_region_scores(norm_pred=norm, owner_id=owner, valid_mask=valid,
                                                boundary_mask=boundary, max_ops=max_ops)
        scores, support = scores.cpu().numpy(), support.cpu().numpy()
        for row, meta in enumerate(batch["eval_meta"]):
            visible = [int(op) for op in meta["visible_op_ids"] if int(op) < max_ops and support[row, int(op)]]
            if len(visible) < 2:
                continue
            seen = set(visible)
            covers = set()                       # shapes that visibly lie on another visible shape
            for key in ("observable_edges", "ambiguous_edges"):
                for under, over in np.asarray(meta[key]).reshape(-1, 2):
                    if int(under) in seen and int(over) in seen:
                        covers.add(int(over))
            answers = {"top": {int(op) for op in meta["valid_top_layers"]} & seen,
                       "bottom": seen - covers}
            picks = {"top": max(visible, key=lambda op: float(scores[row, op])),
                     "bottom": min(visible, key=lambda op: float(scores[row, op]))}
            for side in ("top", "bottom"):
                if not answers[side]:
                    continue
                count, right = tally[side], int(picks[side] in answers[side])
                count["pictures"] += 1
                count["right"] += right
                if len(answers[side]) < len(visible):
                    count["hard"] += 1
                    count["hard_right"] += right
                    count["hard_chance"] += len(answers[side]) / len(visible)
    out = {}
    for side, count in tally.items():
        out[f"{side}_pick_acc"] = count["right"] / max(1, count["pictures"])
        out[f"{side}_pick_pictures"] = count["pictures"]
        out[f"{side}_pick_acc_hard"] = count["hard_right"] / max(1, count["hard"])
        out[f"{side}_pick_chance_hard"] = count["hard_chance"] / max(1, count["hard"])
        out[f"{side}_pick_pictures_hard"] = count["hard"]
    return out
