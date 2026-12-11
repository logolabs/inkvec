"""Queries for the learned completer, built from Inkvec's regions of an export's pictures.

    python amodal_queries.py <export.npz> <out.npz> --exe inkvec.exe --cache DIR [--gate 0.1]

One query per hidden-shape unit, as the scoring harness and the pipeline form them:
  harness   the Inkvec regions that show one artist shape (grouped with the artist's file);
  pipeline  the groups the join rule forms, and every other region on its own.
Its visible mask is the unit's regions; its cover is every region the order model puts at least
`gate` above all of them. Units with the same regions are one query. The key of a query is
"<drawing>|<region ids>", which is how `amodal_candidates` and `amodal_inkvec` find its answer.
No model runs here: `amodal_completer.py predict` answers the file on the cluster.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import amodal_inkvec as A
from amodal_candidates import traced


def unit_key(index, members):
    return f"{index}|{'.'.join(str(m) for m in sorted(members))}"


def units_of(item, pred, owner, full, gate, order="model"):
    """[(members, over regions)] of one drawing: harness units and pipeline units, merged."""
    polygons, labels, ground = item["polygons"], item["labels"], item["ground"]
    heights, _ = A.heights_of(pred, labels, ground)
    regions = [r for r in range(len(polygons)) if r != ground and np.isfinite(heights[r]) and not polygons[r].is_empty]
    found = {}

    def add(members):
        top = max(heights[r] for r in members)
        over = [b for b in regions if b not in members and heights[b] - top >= gate]
        if over:
            found[tuple(sorted(members))] = over

    shown = np.bincount(owner[owner >= 0], minlength=len(full)).astype(np.float64)
    covered = 1 - shown / np.maximum(full.reshape(len(full), -1).sum(1), 1)
    twin = {}
    for region in regions:
        inside = (labels == region) & (owner >= 0)
        if inside.sum() < 4:
            continue
        counts = np.bincount(owner[inside], minlength=len(full))
        if counts.max() >= 0.5 * (labels == region).sum():
            twin[region] = int(counts.argmax())
    for shape in range(len(full)):
        mine = [r for r in regions if twin.get(r) == shape]
        if mine and covered[shape] >= 0.02 and shown[shape] >= 8:
            if order == "true":
                # What covers the shape according to the artist's file, not the order model.
                over = [b for b in regions if b not in mine and b in twin and twin[b] > shape
                        and (full[shape] & (owner == twin[b])).sum() >= 4]
                if over:
                    found[tuple(sorted(mine))] = over
            else:
                add(mine)
    if order == "true":
        return found
    over_sets = {a: {b for b in regions if b != a and heights[b] - heights[a] >= gate} for a in regions}
    A.complete(polygons, heights, ground, gate, "group", fills=item["fills"], over_sets=over_sets)
    groups = [list(g) for g in A.complete.groups]
    grouped = {a for g in groups for a in g}
    for members in groups + [[a] for a in regions if a not in grouped]:
        add(members)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--gate", type=float, default=0.1)
    parser.add_argument("--order", choices=("model", "true"), default="model",
                        help="true: the cover of each artist shape from the artist's file (a diagnosis)")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    keys, drawing, visible, cover = [], [], [], []
    for index, info in enumerate(infos):
        item = traced(table, index, args.exe, args.cache, size, "t")
        if "failed" in item:
            continue
        pred = table[f"pred_{index}"].astype(np.float32)
        owner = table[f"owner_{index}"].astype(np.int32)
        full = A.unpack(table, "full", index, (info["shapes"], size, size))
        for members, over in units_of(item, pred, owner, full, args.gate, args.order).items():
            keys.append(unit_key(index, members))
            drawing.append(index)
            visible.append(np.packbits(np.isin(item["labels"], members).reshape(-1)))
            cover.append(np.packbits(np.isin(item["labels"], over).reshape(-1)))
    np.savez_compressed(args.out, key=np.array(keys), drawing=np.array(drawing, dtype=np.int32),
                        visible=np.stack(visible), cover=np.stack(cover), gate=args.gate, size=size)
    print(f"[QUERIES] {len(keys)} queries from {len(set(drawing))} drawings -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
