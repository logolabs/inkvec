"""Which overlap pairs does a pixel model order wrongly, and what do they have in common?

    python pixel_order_errors.py dump <pairs.npz> --shards_dir DIR [--checkpoint FILE]
        [--dav2 DIR | --da3_source DIR --da3_weights DIR]
    python pixel_order_errors.py report <report.json> NAME=pairs.npz [NAME=pairs.npz ...]

`dump` writes one row per scored pair (the pairs of `eligible_edge_acc`, same pooling): the
model's answer and what is known about the pair without the model. `report` prints, for each
model, the accuracy and the share of all errors in each bucket of each property, how many wrong
pairs are near-ties, how many are right at the shared edge but wrong on the shape averages, how
concentrated the errors are in few pictures, and which errors two models share. A pair that
every model gets wrong points at the picture or the label; a pair only one model gets wrong
points at that model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MAX_OPS = 64


def contact_tables(owner, valid, value):
    """count[a, b] = pixel neighbours with owner a on one side and b on the other (a before b in
    scan order); lift[a, b] = sum over them of value at b minus value at a."""
    count = np.zeros(MAX_OPS * MAX_OPS)
    lift = np.zeros(MAX_OPS * MAX_OPS)
    inside = valid & (owner >= 0) & (owner < MAX_OPS)
    for first, second in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        keep = inside[first] & inside[second] & (owner[first] != owner[second])
        key = owner[first][keep].astype(np.int64) * MAX_OPS + owner[second][keep]
        count += np.bincount(key, minlength=MAX_OPS * MAX_OPS)
        lift += np.bincount(key, weights=(value[second][keep] - value[first][keep]).astype(np.float64),
                            minlength=MAX_OPS * MAX_OPS)
    return count.reshape(MAX_OPS, MAX_OPS), lift.reshape(MAX_OPS, MAX_OPS)


def dump(args):
    import torch
    from torch.utils.data import DataLoader

    from order_losses import pool_region_scores, valid_foreground_norm
    from svg_order_dataset import SVGOrderDataset, collate_order_batch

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
    data = SVGOrderDataset(Path(args.shards_dir), split=args.split, augment=False)
    loader = DataLoader(data, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_order_batch)
    rows = {key: [] for key in ("picture", "under", "over", "diff", "edge_diff", "contact", "area_under",
                                "area_over", "colour_diff", "visible_shapes", "peel_depth")}
    domains, sources, picture = [], [], 0
    with torch.inference_mode():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            owner = batch["owner_id"].to(device)
            valid = batch["valid_mask"].to(device)
            boundary = batch["boundary_mask"].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(rgb, normalize_input=True)
            pred = pred[:, 0].float() if pred.dim() == 4 else pred.float()
            norm, _ = valid_foreground_norm(pred, valid.bool() & (owner >= 0) & (owner < MAX_OPS))
            scores, support, _ = pool_region_scores(norm_pred=norm, owner_id=owner, valid_mask=valid,
                                                    boundary_mask=boundary, max_ops=MAX_OPS)
            scores, support, norm = scores.cpu().numpy(), support.cpu().numpy(), norm.cpu().numpy()
            owner, valid = owner.cpu().numpy(), valid.cpu().numpy().astype(bool)
            colours = batch["rgb"].float().numpy()
            if colours.max() > 1.5:
                colours = colours / 255
            for row, meta in enumerate(batch["eval_meta"]):
                domains.append(str(meta.get("domain", "unknown")))
                sources.append(str(meta["source_id"]))
                inside = valid[row] & (owner[row] >= 0) & (owner[row] < MAX_OPS)
                ids = owner[row][inside]
                area = np.bincount(ids, minlength=MAX_OPS).astype(np.float64)
                tint = np.stack([np.bincount(ids, weights=colours[row, c][inside], minlength=MAX_OPS)
                                 for c in range(3)], axis=1) / np.maximum(area, 1)[:, None]
                count, lift = contact_tables(owner[row], valid[row], norm[row])
                shapes = sum(1 for op in meta["visible_op_ids"] if int(op) < MAX_OPS and support[row, int(op)])
                for under, over in np.asarray(meta["observable_edges"]).reshape(-1, 2):
                    under, over = int(under), int(over)
                    if not (under < MAX_OPS and over < MAX_OPS and support[row, under] and support[row, over]):
                        continue
                    touching = count[under, over] + count[over, under]
                    rows["picture"].append(picture)
                    rows["under"].append(under)
                    rows["over"].append(over)
                    rows["diff"].append(float(scores[row, over] - scores[row, under]))
                    rows["edge_diff"].append(float((lift[under, over] - lift[over, under]) / touching)
                                             if touching else np.nan)
                    rows["contact"].append(touching)
                    rows["area_under"].append(area[under])
                    rows["area_over"].append(area[over])
                    rows["colour_diff"].append(float(np.abs(tint[under] - tint[over]).max()))
                    rows["visible_shapes"].append(shapes)
                    rows["peel_depth"].append(int(meta.get("peel_depth", 0)))
                picture += 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, domain=np.array(domains), source=np.array(sources),
                        **{key: np.asarray(value) for key, value in rows.items()})
    diff = np.asarray(rows["diff"])
    print(f"[ORDER ERRORS] {args.out.name}: {len(diff)} pairs in {picture} pictures, "
          f"accuracy {float((diff > 0).mean()):.4f}", flush=True)


def buckets(values, edges, labels):
    return np.asarray(labels)[np.searchsorted(np.asarray(edges), values, side="right")]


def split(name, bucket, wrong):
    out = []
    for label in dict.fromkeys(bucket.tolist()):
        mask = bucket == label
        out.append({"property": name, "bucket": str(label), "pairs": int(mask.sum()),
                    "accuracy": round(float(1 - wrong[mask].mean()), 4),
                    "share_of_pairs": round(float(mask.mean()), 4),
                    "share_of_errors": round(float(wrong[mask].sum() / max(1, wrong.sum())), 4)})
    return sorted(out, key=lambda item: -item["share_of_errors"])


def one_model(t):
    wrong = t["diff"] <= 0
    smaller = np.minimum(t["area_under"], t["area_over"])
    tables = [
        split("smaller shape, visible px", buckets(smaller, [64, 256, 1024, 4096],
                                                   ["<64", "64-255", "256-1023", "1024-4095", ">=4096"]), wrong),
        split("colour difference (0-1)", buckets(t["colour_diff"], [0.05, 0.15, 0.4],
                                                 ["<0.05", "0.05-0.15", "0.15-0.4", ">=0.4"]), wrong),
        split("shared edge, pixel pairs", buckets(t["contact"], [1, 9, 33, 129],
                                                  ["0", "1-8", "9-32", "33-128", ">128"]), wrong),
        split("visible shapes in picture", buckets(t["visible_shapes"], [4, 9, 17, 33],
                                                   ["2-3", "4-8", "9-16", "17-32", ">32"]), wrong),
        split("peel depth", buckets(t["peel_depth"], [1, 3, 6], ["0", "1-2", "3-5", ">=6"]), wrong),
        split("upper shape is the", np.where(t["area_over"] < t["area_under"], "smaller", "larger or equal"), wrong),
        split("domain", t["domain"][t["picture"]], wrong),
    ]
    edge_known = ~np.isnan(t["edge_diff"])
    edge_right = t["edge_diff"] > 0
    per_picture = np.bincount(t["picture"], weights=wrong.astype(np.float64), minlength=len(t["domain"]))
    pairs_per_picture = np.bincount(t["picture"], minlength=len(t["domain"]))
    scored = pairs_per_picture > 0
    ranked = np.sort(per_picture[scored])[::-1]
    worst = max(1, int(round(0.05 * scored.sum())))
    order = np.argsort(-per_picture)[:30]
    return {
        "pairs": int(len(wrong)), "errors": int(wrong.sum()), "accuracy": round(float(1 - wrong.mean()), 4),
        "wrong_pairs_near_tie_under_0.05": round(float((np.abs(t["diff"][wrong]) < 0.05).mean()), 4),
        "wrong_pairs_confident_over_0.5": round(float((np.abs(t["diff"][wrong]) > 0.5).mean()), 4),
        "right_pairs_under_margin_0.2": round(float((t["diff"][~wrong] < 0.2).mean()), 4),
        "accuracy_at_shared_edge": round(float(edge_right[edge_known].mean()), 4),
        "wrong_on_average_but_right_at_edge": round(float(edge_right[wrong & edge_known].mean()), 4),
        "right_on_average_but_wrong_at_edge": round(float((~edge_right)[~wrong & edge_known].mean()), 4),
        "pictures_scored": int(scored.sum()),
        "pictures_without_error": round(float((per_picture[scored] == 0).mean()), 4),
        "errors_in_worst_5pct_pictures": round(float(ranked[:worst].sum() / max(1, wrong.sum())), 4),
        "tables": tables,
        "worst_pictures": [{"source": str(t["source"][k]), "domain": str(t["domain"][k]),
                            "errors": int(per_picture[k]), "pairs": int(pairs_per_picture[k])} for k in order],
    }


def report(args):
    tables = {}
    for item in args.models:
        name, path = item.split("=", 1)
        tables[name] = dict(np.load(path))
    out = {"models": {name: one_model(t) for name, t in tables.items()}, "shared_errors": {}}
    names = list(tables)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ta, tb = tables[names[a]], tables[names[b]]
            same = all(np.array_equal(ta[key], tb[key]) for key in ("picture", "under", "over"))
            if not same:
                out["shared_errors"][f"{names[a]} / {names[b]}"] = "pair lists differ"
                continue
            wa, wb = ta["diff"] <= 0, tb["diff"] <= 0
            out["shared_errors"][f"{names[a]} / {names[b]}"] = {
                "both_wrong": int((wa & wb).sum()), f"only_{names[a]}": int((wa & ~wb).sum()),
                f"only_{names[b]}": int((~wa & wb).sum()),
                "expected_both_wrong_if_independent": round(float(wa.mean() * wb.mean() * len(wa)), 1),
                "accuracy_if_either_right": round(float(1 - (wa & wb).mean()), 4),
            }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for name, model in out["models"].items():
        print(f"\n=== {name}: " + json.dumps({k: v for k, v in model.items()
                                               if k not in ("tables", "worst_pictures")}))
        for table in model["tables"]:
            print(f"  -- {table[0]['property']}")
            for line in table:
                print(f"     {line['bucket']:>16}  pairs {line['pairs']:>7}  acc {line['accuracy']:.4f}  "
                      f"of pairs {line['share_of_pairs']:.3f}  of errors {line['share_of_errors']:.3f}")
    print("\n=== shared errors " + json.dumps(out["shared_errors"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("dump")
    d.add_argument("out", type=Path)
    d.add_argument("--checkpoint", type=Path, default=None)
    d.add_argument("--dav2", default="")
    d.add_argument("--da3_source", default="")
    d.add_argument("--da3_weights", default="")
    d.add_argument("--shards_dir", required=True)
    d.add_argument("--split", default="val")
    d.set_defaults(run=dump)
    r = sub.add_parser("report")
    r.add_argument("out", type=Path)
    r.add_argument("models", nargs="+")
    r.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
