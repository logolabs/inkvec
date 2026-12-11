"""Does a pixel model's score group the visible pieces of one shape? A held-out score.

A shape that is partly covered shows as several separate pieces. A layer-order map serves
grouping when all pieces of one shape get the same value and pieces of different shapes do
not. For every picture the pieces are the connected parts of each shape's visible area, every
pair of pieces is one question ("one shape?"), and the model's answer is how close the two
mean scores are. Reported: average precision over all pairs, and over same-colour pairs only
(the hard ones, where the colour cannot tell them apart), with the same-colour rule beside it.

The ordering score (`eligible_edge_acc`) cannot see this: it only asks which of two
overlapping shapes is on top.

Two shapes that do not overlap may rightly sit at the same depth, and nothing in an ordering
loss pushes them apart, so a low `group_ap` alone does not say the pieces of a shape were not
flattened. Two direct readouts settle that: `group_ap_overlapping` keeps as wrong answers only
pairs of pieces whose two shapes overlap visibly (the pairs training does separate), and the
gap readouts give the value difference between pieces of one shape beside the difference
between overlapping shapes, in the units of the training margin (0.2).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from order_losses import valid_foreground_norm

SAME_COLOUR = 4 / 255     # largest channel difference of two pieces that count as one colour
MARGIN = 0.2              # the ranking loss asks overlapping shapes to differ by this much


def average_precision(score, label):
    """Average precision of `score` for the boolean `label`; None when there is no positive."""
    label = np.asarray(label, dtype=bool)
    positives = int(label.sum())
    if not positives:
        return None
    order = np.argsort(-np.asarray(score, dtype=np.float64), kind="stable")
    hits = label[order]
    found = np.cumsum(hits)
    precision = found / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / positives)


def pieces_of(owner, valid, score, rgb, min_px):
    """(shape id, mean score, mean colour) for every visible connected piece of every shape."""
    # One connected-components pass over the whole picture (4-neighbours with the same owner),
    # not one labelling per shape: about ten times faster on drawings with many shapes.
    height, width = owner.shape
    inside = valid & (owner >= 0)
    if not inside.any():
        return []
    index = np.arange(height * width).reshape(height, width)
    right = inside[:, :-1] & inside[:, 1:] & (owner[:, :-1] == owner[:, 1:])
    down = inside[:-1, :] & inside[1:, :] & (owner[:-1, :] == owner[1:, :])
    rows = np.concatenate([index[:, :-1][right], index[:-1, :][down]])
    cols = np.concatenate([index[:, 1:][right], index[1:, :][down]])
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(index.size, index.size))
    _, component = connected_components(graph, directed=False)
    flat = inside.ravel()
    _, first, piece = np.unique(component[flat], return_index=True, return_inverse=True)
    area = np.bincount(piece)
    mean = np.bincount(piece, weights=score.ravel()[flat]) / area
    colour = np.stack([np.bincount(piece, weights=rgb[channel].ravel()[flat]) / area for channel in range(3)],
                      axis=1)
    shape = owner.ravel()[flat][first]
    return [(int(shape[k]), float(mean[k]), colour[k]) for k in np.argsort(shape, kind="stable")
            if area[k] >= min_px]


@torch.inference_mode()
def grouping_by_value(model, loader, device, max_ops=64, min_px=16, use_bf16=True):
    """Pool the pair questions of every picture in `loader` and score the model on them."""
    model.eval()
    closeness, same_shape, same_colour, overlapping = [], [], [], []
    split_shapes = pictures = 0
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        owner = batch["owner_id"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True).bool()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                enabled=use_bf16 and device.type == "cuda"):
            pred = model(rgb, normalize_input=True)
        pred = pred[:, 0].float() if pred.dim() == 4 else pred.float()
        # One scale per picture, so that closeness means the same in every picture.
        norm, _ = valid_foreground_norm(pred, valid & (owner >= 0) & (owner < max_ops))
        norm, owner, valid = norm.cpu().numpy(), owner.cpu().numpy(), valid.cpu().numpy()
        colours = batch["rgb"].float().numpy()
        if colours.max() > 1.5:
            colours = colours / 255
        edges = batch["observable_edges"].numpy().astype(np.int64)
        edge_valid = batch["edge_valid"].numpy().astype(bool)
        for row in range(len(norm)):
            pieces = pieces_of(owner[row], valid[row], norm[row], colours[row], min_px)
            if len(pieces) < 2:
                continue
            pictures += 1
            shapes = np.array([piece[0] for piece in pieces])
            values = np.array([piece[1] for piece in pieces])
            tint = np.stack([piece[2] for piece in pieces])
            split_shapes += int((np.bincount(shapes) > 1).sum())
            i, j = np.triu_indices(len(pieces), 1)
            closeness.append(-np.abs(values[i] - values[j]))
            same_shape.append(shapes[i] == shapes[j])
            same_colour.append(np.abs(tint[i] - tint[j]).max(axis=1) <= SAME_COLOUR)
            overlap = np.zeros((max_ops, max_ops), dtype=bool)
            pair = edges[row][edge_valid[row]]
            pair = pair[(pair >= 0).all(axis=1) & (pair < max_ops).all(axis=1)]
            overlap[pair[:, 0], pair[:, 1]] = overlap[pair[:, 1], pair[:, 0]] = True
            inside = shapes < max_ops
            overlapping.append(overlap[np.minimum(shapes[i], max_ops - 1), np.minimum(shapes[j], max_ops - 1)]
                               & inside[i] & inside[j])
    if not closeness:
        return {"pairs": 0}
    closeness, same_shape, same_colour, overlapping = map(
        np.concatenate, (closeness, same_shape, same_colour, overlapping))
    trained = same_shape | overlapping            # the questions an ordering loss can answer
    gap_same, gap_overlap = -closeness[same_shape], -closeness[overlapping & ~same_shape]

    def middle(values):
        return float(np.median(values)) if len(values) else None

    def under_margin(values):
        return float((values < MARGIN).mean()) if len(values) else None

    return {
        "group_ap_overlapping": average_precision(closeness[trained], same_shape[trained]),
        "base_rate_overlapping": float(same_shape[trained].mean()) if trained.any() else None,
        "overlapping_pairs": int((overlapping & ~same_shape).sum()),
        "gap_same_shape_median": middle(gap_same),
        "gap_overlapping_shapes_median": middle(gap_overlap),
        "same_shape_within_margin": under_margin(gap_same),
        "overlapping_shapes_within_margin": under_margin(gap_overlap),
        "pictures": pictures, "split_shapes": split_shapes,
        "pairs": int(len(same_shape)), "same_shape_pairs": int(same_shape.sum()),
        "base_rate": float(same_shape.mean()),
        "group_ap": average_precision(closeness, same_shape),
        "colour_rule_ap": average_precision(same_colour.astype(np.float64), same_shape),
        "same_colour_pairs": int(same_colour.sum()),
        "base_rate_same_colour": float(same_shape[same_colour].mean()) if same_colour.any() else None,
        "group_ap_same_colour": average_precision(closeness[same_colour], same_shape[same_colour])
        if same_colour.any() else None,
    }
