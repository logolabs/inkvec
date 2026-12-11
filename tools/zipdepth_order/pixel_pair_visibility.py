"""Is the order of each scored pair visible in the picture? And a blind contact sheet.

    python pixel_pair_visibility.py <out_dir> --shards_dir DIR NAME=pairs.npz [NAME=pairs.npz ...]

The GPU label builder (`vello_zerodisk`) scores and trains every pair of shapes whose full
footprints overlap and that both show at least 8 pixels. The CPU builder (`build_order_graph`)
asked for more before calling a pair observable. This script applies those tests to the
validation pairs, from the full silhouettes the GPU builder computes and then drops:

  hidden       the upper shape owns no pixel inside the lower shape's footprint: the whole
               overlap lies under other shapes, so the picture is the same for either order;
  no contact   the two visible parts do not come within 3 px of each other at the overlap;
  same colour  the colours on the two sides of the contact differ by less than 6 (of 255, L2);
  visible      none of the above.

It prints each model's accuracy per class (the `pairs.npz` files of `pixel_order_errors.py dump`)
and writes `pair_visibility.npz`. The contact sheet shows pairs with the two shapes in colours
assigned at random; `sheet_key.json` says which one is on top, for judging the picture first.
No model is run.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ("visible", "same colour", "no contact", "hidden")
CYAN, MAGENTA = (0, 190, 255), (255, 0, 190)


def grow(mask, radius=3):
    """Every pixel within `radius` (square neighbourhood) of a set pixel; mask is [N, H, W]."""
    return F.max_pool2d(mask.float().unsqueeze(1), 2 * radius + 1, 1, radius).squeeze(1) > 0


def pair_features(full, owner, rgb, edges):
    """Per pair (under, over): footprint overlap px, overlap px the upper shape owns, contact px,
    whether both sides are present at the contact, and the colour difference across it."""
    count = full.shape[0]
    visible = owner.unsqueeze(0) == torch.arange(count, device=owner.device).view(-1, 1, 1)
    full_flat, visible_flat = full.flatten(1).float(), visible.flatten(1).float()
    overlap = full_flat @ full_flat.t()
    cover = full_flat @ visible_flat.t()                      # cover[i, j]: px owned by j inside full i
    near = grow(visible)
    out = {key: [] for key in ("overlap", "cover", "contact", "both_sides", "colour_l2")}
    pixels = rgb.reshape(-1, 3).float()
    for start in range(0, len(edges), 64):
        under = torch.as_tensor(edges[start:start + 64, 0], device=owner.device, dtype=torch.long)
        over = torch.as_tensor(edges[start:start + 64, 1], device=owner.device, dtype=torch.long)
        zone = grow(full[under] & full[over])
        side_under = (visible[under] & near[over] & zone).flatten(1).float()
        side_over = (visible[over] & near[under] & zone).flatten(1).float()
        n_under, n_over = side_under.sum(1), side_over.sum(1)
        both = (n_under > 0) & (n_over > 0)
        mean_under = side_under @ pixels / n_under.clamp_min(1).unsqueeze(1)
        mean_over = side_over @ pixels / n_over.clamp_min(1).unsqueeze(1)
        out["overlap"].append(overlap[under, over])
        out["cover"].append(cover[under, over])
        out["contact"].append(((side_under + side_over) > 0).float().sum(1))
        out["both_sides"].append(both.float())
        out["colour_l2"].append(torch.where(both, (mean_under - mean_over).norm(dim=1),
                                            torch.full_like(n_under, float("nan"))))
    return {key: torch.cat(value).cpu().numpy() for key, value in out.items()}


def classify(t):
    kind = np.zeros(len(t["cover"]), dtype=np.int64)          # visible
    kind[t["colour_l2"] < 6.0] = 1
    kind[t["both_sides"] < 0.5] = 2
    kind[t["cover"] < 1] = 3
    return kind


def validation_with_silhouettes(shards_dir, split="val"):
    """The validation set, plus what the GPU label builder computed and dropped for every call:
    (owner map, packed full silhouettes, their shape). Calls are in picture order with gaps."""
    import vello_zerodisk
    from svg_order_dataset import SVGOrderDataset

    calls = []
    original = vello_zerodisk.derive_svg_labels_from_op_coverage_gpu

    def keeping_silhouettes(*a, **k):
        labels = original(*a, **k)
        calls.append((labels["owner_id"].to(torch.int16).cpu(),
                      np.packbits(labels["full_masks"].cpu().numpy(), axis=None),
                      tuple(labels["full_masks"].shape)))
        return labels

    vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = keeping_silhouettes
    try:
        data = SVGOrderDataset(Path(shards_dir), split=split, augment=False)
    finally:
        vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = original
    return data, calls


def unpack_silhouettes(call):
    return np.unpackbits(call[1])[: int(np.prod(call[2]))].reshape(call[2]).astype(bool)


def calls_of_pictures(data, calls):
    """Index into `calls` for every kept picture (label calls whose picture was dropped are skipped)."""
    out, pointer = [], 0
    for sample in data.samples:
        while not torch.equal(calls[pointer][0], sample["owner_id"]):
            pointer += 1
        out.append(pointer)
        pointer += 1
    return out


def tint(picture, mask, colour, strength=0.75):
    picture[mask] = (1 - strength) * picture[mask] + strength * np.asarray(colour, dtype=np.float32)


def sheet_row(sample, full, first, second):
    """Three tiles: the picture; the visible parts of the two shapes; their full silhouettes.
    `first` is drawn cyan and `second` magenta."""
    rgb = sample["rgb"].numpy().astype(np.float32)
    owner = sample["owner_id"].numpy()
    grey = np.repeat(rgb.mean(axis=2, keepdims=True), 3, axis=2)
    parts = 0.45 * grey + 0.55 * 235
    tint(parts, owner == first, CYAN)
    tint(parts, owner == second, MAGENTA)
    shapes = np.full_like(rgb, 245.0)
    only_first, only_second = full[first] & ~full[second], full[second] & ~full[first]
    tint(shapes, only_first, CYAN, 0.6)
    tint(shapes, only_second, MAGENTA, 0.6)
    tint(shapes, full[first] & full[second], (90, 60, 160), 0.85)
    return np.concatenate([rgb, parts, shapes], axis=1).clip(0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("models", nargs="*", help="NAME=pairs.npz from pixel_order_errors.py dump")
    parser.add_argument("--shards_dir", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--sheet_rows", type=int, nargs=3, default=(24, 12, 12),
                        help="visible pairs every model gets wrong; visible upper-larger pairs every "
                             "model gets right; non-visible pairs every model gets wrong")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    data, calls = validation_with_silhouettes(args.shards_dir, args.split)

    def silhouettes(index):
        return unpack_silhouettes(calls[index])

    rows = {key: [] for key in ("picture", "under", "over", "overlap", "cover", "contact", "both_sides",
                                "colour_l2")}
    call_of_picture, pointer = [], 0
    with torch.inference_mode():
        for picture, sample in enumerate(data.samples):
            while not torch.equal(calls[pointer][0], sample["owner_id"]):
                pointer += 1                                  # label calls whose picture was not kept
            call_of_picture.append(pointer)
            edges = sample["observable_edges"].numpy().astype(np.int64)
            if len(edges):
                features = pair_features(torch.from_numpy(silhouettes(pointer)).to(device),
                                         sample["owner_id"].to(device).long(),
                                         sample["rgb"].to(device), edges)
                rows["picture"].append(np.full(len(edges), picture))
                rows["under"].append(edges[:, 0])
                rows["over"].append(edges[:, 1])
                for key, value in features.items():
                    rows[key].append(value)
            pointer += 1
    table = {key: np.concatenate(value) for key, value in rows.items()}
    kind = classify(table)
    np.savez_compressed(args.out / "pair_visibility.npz", kind=kind, **table)
    print(f"[PAIR VISIBILITY] {len(kind)} labelled pairs in {len(data.samples)} pictures: "
          + ", ".join(f"{name} {float((kind == k).mean()):.3f}" for k, name in enumerate(CLASSES)), flush=True)

    index = {key: row for row, key in enumerate(zip(table["picture"].tolist(), table["under"].tolist(),
                                                    table["over"].tolist()))}
    wrong_all = right_all = None
    scored = None
    summary = {}
    for item in args.models:
        name, path = item.split("=", 1)
        pairs = np.load(path)
        at = np.array([index[key] for key in zip(pairs["picture"].tolist(), pairs["under"].tolist(),
                                                 pairs["over"].tolist())])
        wrong = pairs["diff"] <= 0
        flag = np.zeros(len(kind), dtype=bool)
        flag[at] = wrong
        seen = np.zeros(len(kind), dtype=bool)
        seen[at] = True
        scored = seen if scored is None else scored & seen
        wrong_all = flag if wrong_all is None else wrong_all & flag
        right_all = (seen & ~flag) if right_all is None else right_all & seen & ~flag
        summary[name] = {"all": round(float(1 - wrong.mean()), 4)}
        print(f"=== {name}: {len(wrong)} scored pairs, accuracy {1 - wrong.mean():.4f}")
        for k, label in enumerate(CLASSES):
            mask = kind[at] == k
            summary[name][label] = {"pairs": int(mask.sum()), "accuracy": round(float(1 - wrong[mask].mean()), 4),
                                    "share_of_errors": round(float(wrong[mask].sum() / max(1, wrong.sum())), 4)}
            print(f"   {label:>12}  pairs {int(mask.sum()):>6} ({mask.mean():.3f})  acc {1 - wrong[mask].mean():.4f}  "
                  f"of errors {wrong[mask].sum() / max(1, wrong.sum()):.3f}", flush=True)
    (args.out / "pair_visibility.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    if wrong_all is None:
        return

    from PIL import Image, ImageDraw

    rng = np.random.default_rng(0)
    drawing = np.array([re.sub(r"__next_peel\d+$", "", str(s["source_id"])) for s in data.samples])
    area = [np.bincount(s["owner_id"].numpy().astype(np.int64).ravel() + 1, minlength=66)[1:] for s in data.samples]
    larger = np.array([area[p][o] >= area[p][u] for p, u, o in
                       zip(table["picture"], table["under"], table["over"])])
    groups = [("visible, all wrong", wrong_all & (kind == 0)),
              ("visible, upper larger, all right", right_all & (kind == 0) & larger),
              ("not visible, all wrong", wrong_all & (kind != 0))]
    chosen = []
    for (label, mask), want in zip(groups, args.sheet_rows):
        used = set()
        for row in rng.permutation(np.nonzero(mask)[0]):
            name = drawing[table["picture"][row]]
            if name in used:
                continue
            used.add(name)
            chosen.append((label, int(row)))
            if len(used) >= want:
                break
    order = rng.permutation(len(chosen))
    key, tiles = [], []
    for number, pick in enumerate(order):
        label, row = chosen[pick]
        picture, under, over = (int(table[k][row]) for k in ("picture", "under", "over"))
        cyan_is_over = bool(rng.integers(0, 2))
        first, second = (over, under) if cyan_is_over else (under, over)
        tile = Image.fromarray(sheet_row(data.samples[picture], silhouettes(call_of_picture[picture]), first, second))
        ImageDraw.Draw(tile).text((6, 4), f"#{number}", fill=(255, 0, 0))
        tiles.append(np.asarray(tile))
        key.append({"row": number, "group": label, "on_top": "cyan" if cyan_is_over else "magenta",
                    "class": CLASSES[kind[row]], "source": str(data.samples[picture]["source_id"]),
                    "domain": str(data.samples[picture].get("domain", "")), "under": under, "over": over,
                    "overlap_px": float(table["overlap"][row]), "cover_px": float(table["cover"][row]),
                    "contact_px": float(table["contact"][row]), "colour_l2": float(table["colour_l2"][row])})
    for start in range(0, len(tiles), 6):
        Image.fromarray(np.concatenate(tiles[start:start + 6], axis=0)).save(
            args.out / f"sheet_{start // 6:02d}.png", optimize=True)
    (args.out / "sheet_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"[SHEET] {len(tiles)} rows in {-(-len(tiles) // 6)} sheets", flush=True)


if __name__ == "__main__":
    main()
