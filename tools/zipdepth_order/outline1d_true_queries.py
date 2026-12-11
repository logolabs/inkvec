"""Diagnostic queries for the outline model: the ARTIST's visible regions with the artist's order.

    python outline1d_true_queries.py build <export.npz> <out.npz>
    python outline1d_true_queries.py score <export.npz> <true_queries.npz> <true_answers_all.npz>
        <traced_queries.npz> <traced_answers_all.npz> --exe inkvec.exe --cache DIR

`build` makes the same kind of query as `outline1d_queries.py`, but from the drawing's true
visible regions (the owner map of the export, pixel outlines simplified by 0.75 px) and with
the true cover (the visible regions of later shapes that lie over this shape). `score` then
compares, on one simple measure (the whole redrawn loop against the artist's full shape), the
answers for those queries with the answers for the queries taken from Inkvec's traced regions.
The difference is what the traced regions, their pairing and the order model cost; what is left
below the training score is what a real picture costs even with ideal regions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

import amodal_inkvec as A
import outline1d_queries as Q


def shapes_of(table, index, info, size):
    owner = table[f"owner_{index}"].astype(np.int32)
    full = A.unpack(table, "full", index, (info["shapes"], size, size))
    shown = np.bincount(owner[owner >= 0], minlength=len(full)).astype(np.float64)
    covered = 1 - shown / np.maximum(full.reshape(len(full), -1).sum(1), 1)
    return owner, full, shown, covered


def build(args):
    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    keys, stores, grids = [], ([], [], [], []), []
    for index, info in enumerate(infos):
        owner, full, shown, covered = shapes_of(table, index, info, size)
        for shape in range(len(full)):
            if covered[shape] < 0.02 or shown[shape] < 8:
                continue
            over = [b for b in range(shape + 1, len(full)) if (full[shape] & (owner == b)).sum() >= 4]
            if not over:
                continue
            visible = A.mask_polygon(owner == shape).simplify(0.75)
            cover = unary_union([A.mask_polygon(owner == b) for b in over])
            parts = [p for p in getattr(visible, "geoms", [visible]) if p.area >= 4]
            if not parts:
                continue
            query = Q.outline_query(parts[0], cover) if len(parts) == 1 else Q.chained_query(parts, cover)
            if query is None:
                continue
            keys.append(f"{index}|s{shape}|{len(parts)}")
            grids.append(Q.O.cover_grid(cover, query[0]))
            for store, value in zip(stores, query):
                store.append(value)
    xy, flag, t, chord = (np.stack(s) for s in stores)
    np.savez_compressed(args.out, key=np.array(keys), xy=xy, flag=flag, t=t, chord=chord, cover=np.stack(grids), size=size)
    print(f"[TRUE QUERIES] {len(keys)} outlines from the artist's visible regions; "
          f"{float(flag.mean()):.0%} of their points lie in a gap -> {args.out}", flush=True)


def overlap(points, truth):
    loop = Polygon(points).buffer(0)
    union = loop.union(truth).area
    return loop.intersection(truth).area / union if union else 0.0


def table_of(rows, title):
    rows = np.array(rows)
    names = ("straight line", "one step", "one sample", "mean of samples", "best of 8 samples")
    print(f"{title}: {len(rows)} shapes")
    for name, column in zip(names, rows.T):
        print(f"  {name:18s} {column.mean():.3f}")
    return rows


def score(args):
    from amodal_candidates import traced

    table = np.load(args.export)
    infos = json.loads(str(table["index"]))
    size = int(table["size"])
    truths = {}

    def truth_of(index, shape):
        if (index, shape) not in truths:
            full = A.unpack(table, "full", index, (infos[index]["shapes"], size, size))
            truth = A.mask_polygon(full[shape])
            if args.outer:                         # the outer outline only: holes filled, largest part
                largest = max(getattr(truth, "geoms", [truth]), key=lambda g: g.area)
                truth = Polygon(largest.exterior).simplify(0.3)
            truths[index, shape] = truth
        return truths[index, shape]

    def row(queries, answers, at, truth):
        flag = queries["flag"][at] > 0.5
        line = np.where(flag[:, None], queries["chord"][at], queries["xy"][at])
        samples = [overlap(s, truth) for s in answers["samples"][at]]
        return [overlap(line, truth), overlap(answers["one"][at], truth), samples[0],
                overlap(answers["samples"][at].mean(0), truth), max(samples)]

    queries, answers = np.load(args.true_queries), np.load(args.true_answers)
    true_rows, seen = {}, set()
    for at, key in enumerate(queries["key"]):
        index, shape, parts = str(key).split("|")
        index, shape = int(index), int(shape[1:])
        true_rows[index, shape] = (row(queries, answers, at, truth_of(index, shape)), int(parts))
    queries, answers = np.load(args.traced_queries), np.load(args.traced_answers)
    traced_rows = {}
    for at, key in enumerate(queries["key"]):
        index, members = str(key).split("|")
        index, members = int(index), [int(m) for m in members.split(".")]
        item = traced(table, index, args.exe, args.cache, size, "t")
        if "failed" in item:
            continue
        owner = table[f"owner_{index}"].astype(np.int32)
        inside = np.isin(item["labels"], members) & (owner >= 0)
        if inside.sum() < 16:
            continue
        counts = np.bincount(owner[inside])
        if counts.max() < 0.5 * inside.sum():
            continue
        shape = int(counts.argmax())
        best = traced_rows.get((index, shape))
        this = row(queries, answers, at, truth_of(index, shape))
        if best is None or this[1] > best[1]:                 # several units can pair with one shape: keep the best
            traced_rows[index, shape] = this
    print("Measure: the whole redrawn loop against the artist's full shape (not the harness measure).")
    table_of([r for r, _ in true_rows.values()], "Artist's visible regions, artist's order, all")
    table_of([r for r, parts in true_rows.values() if parts == 1], "  of which one piece")
    table_of([r for r, parts in true_rows.values() if parts > 1], "  of which several pieces, chained")
    table_of(list(traced_rows.values()), "Inkvec's traced regions, model order, all paired")
    both = sorted(set(true_rows) & set(traced_rows))
    domains = sorted({infos[index]["domain"] for index, _ in both})
    for domain in domains:                          # where the drawings come from
        keys = [k for k in both if infos[k[0]]["domain"] == domain]
        table_of([true_rows[k][0] for k in keys], f"{domain}: SAME SHAPES, artist's regions")
        table_of([traced_rows[k] for k in keys], f"{domain}: SAME SHAPES, Inkvec's regions")
    json.dump({"true": {f"{k[0]}|{k[1]}": [v[0], v[1], infos[k[0]]["domain"]] for k, v in true_rows.items()},
               "traced": {f"{k[0]}|{k[1]}": v for k, v in traced_rows.items()}},
              open(str(args.true_answers) + ".rows.json", "w"))
    table_of([true_rows[k][0] for k in both], "SAME SHAPES, artist's regions")
    table_of([traced_rows[k] for k in both], "SAME SHAPES, Inkvec's regions")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("build")
    one.add_argument("export", type=Path)
    one.add_argument("out", type=Path)
    two = commands.add_parser("score")
    two.add_argument("export", type=Path)
    two.add_argument("true_queries")
    two.add_argument("true_answers")
    two.add_argument("traced_queries")
    two.add_argument("traced_answers")
    two.add_argument("--outer", action="store_true", help="score against the outer outline of the artist's shape")
    two.add_argument("--exe", type=Path, required=True)
    two.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    build(args) if args.command == "build" else score(args)


if __name__ == "__main__":
    main()
