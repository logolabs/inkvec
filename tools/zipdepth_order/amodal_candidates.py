"""Which completion fits which shape? Candidate completions per covered shape, and a selector.

    python amodal_candidates.py <export.npz> [<export.npz> ...] --exe inkvec.exe --cache DIR
        [--gate 0.4] [--order model|true] [--out rows.npz]

For every covered artist shape that Inkvec's regions show (see `amodal_inkvec`), the visible
part V is extended under the cover C (the regions that lie over all of V's regions, by the gate
or by the true order) in several ways, each kept inside the cover parts that touch V:

    hull      the convex hull of V
    ellipse   an ellipse through V's own outline, when it is one
    box       V's bounding box
    mirror    V mirrored left to right about its bounding box
    grow r    V grown by r pixels (r = 3, 6, 12, 24)
    all       everything those cover parts hide

Printed: the overlap with the artist's full shape for each candidate alone, for the best
candidate per shape (what a perfect chooser would get), and for a chooser trained on half of
the drawings and tested on the other half (features of V and C only, nothing from the truth).
"""

from __future__ import annotations

import argparse
import json
import pickle
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from shapely.ops import unary_union

import amodal_inkvec as A
from inkvec_graph import graph_from_map, trace_map

GROW = (3, 6, 12, 24)
NAMES = ("visible", "hull", "ellipse", "box", "mirror", *[f"grow {r}" for r in GROW], "all", "bank", "bank vote", "learned", "learned touch",
         "outline", "fp nearest", "fp best fit", "fp lined up")
MATCH = 64                 # side of the frame shapes are compared in


def traced(table, index, exe, cache, size, tag):
    file = cache / f"{tag}{index:03d}.pkl"
    if file.exists():
        return pickle.loads(file.read_bytes())
    rgb = table[f"rgb_{index}"]
    picture = cache / f"{tag}{index:03d}.png"
    Image.fromarray(rgb).save(picture)
    try:
        graph = graph_from_map(trace_map(exe, picture), np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)]), frame=size)
        labels = A.label_raster(graph, size, size)
        item = {"polygons": A.region_polygons(graph), "labels": labels, "ground": A.ground_region(labels),
                "fills": [r["rgba"][:3] for r in graph["regions"]]}
    except Exception as error:
        item = {"failed": repr(error)[:200]}
    picture.unlink(missing_ok=True)
    file.write_bytes(pickle.dumps(item))
    return item


class Learned:
    """Answers of the learned completer (`amodal_completer.py predict`) for a query file of
    `amodal_queries.py`: per query the probability, inside its cover, that the shape is there."""

    def __init__(self, path, threshold=0.5):
        data = np.load(path)
        self.prob = data["prob"]
        self.row = {str(key): row for row, key in enumerate(data["key"])}
        self.level = int(round(threshold * 255))

    def fill(self, key, visible, touching, cands):
        row = self.row.get(key)
        if row is None:
            return
        prob = self.prob[row]
        there = prob >= self.level
        cands["learned"] = visible | there
        cands["learned touch"] = visible | there & touching
        inside = prob[prob > 0]
        cands["_learned_unsure"] = float(((inside > 51) & (inside < 204)).mean()) if len(inside) else 0.0


def fill_loop(points, size):
    """A closed loop of points (picture pixels, corners at integers) as a filled mask."""
    from shapely.geometry import Polygon

    shape = Polygon(points)
    shape = shape if shape.is_valid else shape.buffer(0)
    if shape.is_empty:
        return np.zeros((size, size), dtype=bool)
    return A.paint([A.solid(shape)], [0], size, size) == 0


def line_up(loop, own):
    """`loop` moved and resized (no turning) to lie on the points `own`: each own point is
    paired with its nearest loop point, the best shift and scale are solved, five times over."""
    loop = loop.copy()
    for _ in range(5):
        apart = np.linalg.norm(own[:, None] - loop[None], axis=2)
        near = loop[apart.argmin(1)]
        a, b = near - near.mean(0), own - own.mean(0)
        scale = float((a * b).sum() / max((a * a).sum(), 1e-9))
        scale = min(max(scale, 0.5), 2.0)
        loop = (loop - near.mean(0)) * scale + own.mean(0)
    return loop


class Outline1D:
    """Answers of the outline model for single-region units (`outline1d_predict.py`):

      outline      the model's own completion: its hidden points in place of each occlusion stretch;
      fp nearest   the bank outline with the nearest fingerprint, used where it lies;
      fp best fit  of the ten nearest by fingerprint, the one that best matches the visible part
                   outside the cover (the old look-up's own score), used where it lies;
      fp lined up  the same choice after each of the ten is moved and resized onto the shape's
                   own edge (a fingerprint says nothing of where a shape sits or how large it is).
    """

    def __init__(self, answers, queries):
        data, asked = np.load(answers), np.load(queries)
        self.row = {str(key): row for row, key in enumerate(data["key"])}
        self.completed, self.rings = data["completed"], data["bank_rings"]
        self.score, self.quant = data["bank_score"], float(data["quant"])
        self.own = {str(key): asked["xy"][row][asked["flag"][row] < 0.5] for row, key in enumerate(asked["key"])}

    @staticmethod
    def fit(mask, visible, touching):
        known = ~touching
        return float((mask & visible & known).sum() / max(((mask | visible) & known).sum(), 1))

    def fill(self, key, visible, touching, cands, size):
        row = self.row.get(key)
        if row is None:
            return
        filled = fill_loop(self.completed[row], size)
        number = 1
        while f"{key}#{number}" in self.row:               # further loops of the same shape: counters, other outlines
            filled = filled ^ fill_loop(self.completed[self.row[f"{key}#{number}"]], size)
            number += 1
        cands["outline"] = visible | filled & touching
        loops = [ring.astype(np.float64) / self.quant for ring in self.rings[row]]
        masks = [fill_loop(loop, size) for loop in loops]
        cands["fp nearest"] = visible | masks[0] & touching
        fits = [self.fit(mask, visible, touching) for mask in masks]
        cands["fp best fit"] = visible | masks[int(np.argmax(fits))] & touching
        own = self.own[key][::4]
        moved = [fill_loop(line_up(loop, own), size) for loop in loops]
        fits = [self.fit(mask, visible, touching) for mask in moved]
        cands["fp lined up"] = visible | moved[int(np.argmax(fits))] & touching
        cands["_fp_score"] = float(self.score[row, 0])
        cands["_fp_fit"] = float(max(fits))


class Bank:
    """Full silhouettes of training drawings (`amodal_bank_export.py`), looked up by what shows.

    A bank shape fits a query when, outside the cover (where the query's shape is fully known),
    it equals the visible part: score = overlap of the two there. The best shape's pixels under
    the cover are the completion ("bank"); "bank vote" takes the pixels most of the five best
    agree on. Shapes are compared in the picture's own frame, with no alignment: a lookup of
    drawings built alike, not a shape matcher. The bank stays packed; it is compared in chunks.
    """

    def __init__(self, path, size):
        data = np.load(path)
        self.side = int(data["side"])
        self.packed = data["shapes"]
        self.size = size
        cached = Path(str(path) + f".match{MATCH}.npy")
        if cached.exists():
            self.small = np.load(cached)
        else:                                      # the bank at matching size, packed, made once
            parts = []
            for start in range(0, len(self.packed), 20000):
                block = np.unpackbits(self.packed[start:start + 20000], axis=1)[:, : self.side * self.side]
                parts.append(np.packbits(self.reduce(block.reshape(-1, self.side, self.side)).reshape(len(block), -1), axis=1))
            self.small = np.concatenate(parts)
            np.save(cached, self.small)

    def __len__(self):
        return len(self.packed)

    def full(self, index):
        mask = np.unpackbits(self.packed[index])[: self.side * self.side].reshape(self.side, self.side).astype(bool)
        up = self.size // self.side
        return np.kron(mask, np.ones((up, up), dtype=bool))

    def reduce(self, mask):
        step = mask.shape[-1] // MATCH
        return (mask.reshape(*mask.shape[:-2], MATCH, step, MATCH, step).mean((-3, -1)) >= 0.5)

    def lookup_many(self, visibles, touchings, top=5, chunk=20000):
        """Indices and scores of the `top` best bank shapes for every query."""
        known = np.stack([self.reduce(~t) for t in touchings]).reshape(len(touchings), -1).astype(np.float32)
        seen = np.stack([self.reduce(v) for v in visibles]).reshape(len(visibles), -1).astype(np.float32) * known
        area = seen.sum(1)
        best_score = np.full((len(seen), top), -1.0, dtype=np.float32)
        best_index = np.zeros((len(seen), top), dtype=np.int64)
        for start in range(0, len(self.packed), chunk):
            block = np.unpackbits(self.small[start:start + chunk], axis=1)[:, : MATCH * MATCH].astype(np.float32)
            inter = seen @ block.T                                # [queries, shapes]
            score = inter / np.maximum(area[:, None] + known @ block.T - inter, 1)
            both_score = np.concatenate([best_score, score], axis=1)
            both_index = np.concatenate([best_index, np.broadcast_to(np.arange(start, start + len(block)), score.shape)], axis=1)
            order = np.argsort(-both_score, axis=1)[:, :top]
            best_score = np.take_along_axis(both_score, order, axis=1)
            best_index = np.take_along_axis(both_index, order, axis=1)
        best_score[area < 4] = 0
        return best_index, best_score


def candidates(visible, cover, polygons, cover_polygons, size):
    """Candidate full silhouettes of a shape seen as `visible`, hidden only under `cover`."""
    parts, count = ndimage.label(cover)
    near = ndimage.binary_dilation(visible, iterations=2)
    touching = np.isin(parts, np.unique(parts[near & cover])) & cover
    out = {"visible": visible}
    shape = A.solid(unary_union(polygons))
    out["hull"] = visible | (A.paint([shape.convex_hull], [0], size, size) == 0) & touching
    ellipse = None
    if cover_polygons:
        try:
            ellipse = A.fitted_ellipse(shape, unary_union(cover_polygons))
        except Exception:
            ellipse = None
    out["ellipse"] = visible | (A.paint([ellipse], [0], size, size) == 0) & touching if ellipse is not None else out["hull"]
    ys, xs = np.nonzero(visible)
    boxed = np.zeros_like(visible)
    boxed[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    out["box"] = visible | boxed & touching
    mirrored = np.zeros_like(visible)
    flipped = xs.min() + xs.max() - xs
    mirrored[ys, flipped] = True
    out["mirror"] = visible | (mirrored | out["hull"]) & touching
    for radius in GROW:
        out[f"grow {radius}"] = visible | ndimage.binary_dilation(visible, iterations=radius) & touching
    out["all"] = visible | touching
    out["bank"] = out["bank vote"] = out["hull"]                 # replaced when a bank is given
    out["_bank_fit"] = out["_bank_fit5"] = 0.0
    out["learned"] = out["learned touch"] = out["hull"]         # replaced when answers are given
    out["outline"] = out["fp nearest"] = out["fp best fit"] = out["fp lined up"] = out["hull"]
    out["_fp_score"] = out["_fp_fit"] = 0.0
    out["_learned_unsure"] = 1.0
    return out, touching


AGREEMENT = True      # agreement between candidates as chooser features (a chooser saved without them still loads:
                      # `choose` cuts the row to the saved length)


def features(visible, touching, cands, heights_gap, size):
    area = float(visible.sum())
    cover = float(touching.sum())
    ys, xs = np.nonzero(visible)
    box_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    edge = visible & ~ndimage.binary_erosion(visible)
    hidden_edge = edge & ndimage.binary_dilation(touching, iterations=2)
    row = [np.log1p(area), np.log1p(cover), cover / (area + cover + 1), area / box_area,
           hidden_edge.sum() / max(edge.sum(), 1), heights_gap,
           float(visible[[0, -1], :].any() or visible[:, [0, -1]].any()),
           float(ndimage.label(visible)[1])]
    row += [cands["_bank_fit"], cands["_bank_fit5"], cands["_learned_unsure"], cands["_fp_score"], cands["_fp_fit"]]
    row += [float((cands[name] & ~visible).sum()) / (cover + 1) for name in NAMES[1:]]
    row += [float((cands[name] & ~visible).sum()) / (area + 1) for name in NAMES[1:]]
    if AGREEMENT:
        # How far each candidate agrees with the others on the hidden part: a completion that
        # methods built in different ways all arrive at is more likely the right one.
        added = np.stack([cands[name] & ~visible for name in NAMES[1:]])
        ys, xs = np.nonzero(added.any(0))
        if len(ys):
            flat = added[:, ys.min():ys.max() + 1, xs.min():xs.max() + 1].reshape(len(added), -1).astype(np.float32)
            both = flat @ flat.T
            sizes = flat.sum(1)
            either = sizes[:, None] + sizes[None] - both
            alike = np.where(either > 0, both / np.maximum(either, 1), 1.0)
            np.fill_diagonal(alike, np.nan)
            row += np.nanmean(alike, 1).tolist() + np.nanmedian(alike, 1).tolist()
        else:
            row += [1.0] * (2 * (len(NAMES) - 1))
    return row


def fit_chooser(feats, scores):
    """One ridge regression per candidate: its overlap predicted from the features."""
    mean, spread = feats.mean(0), feats.std(0) + 1e-6
    x = np.c_[(feats - mean) / spread, np.ones(len(feats))]
    weights = np.linalg.solve(x.T @ x + 3.0 * np.eye(x.shape[1]), x.T @ scores)
    return {"names": list(NAMES), "mean": mean.tolist(), "spread": spread.tolist(), "weights": weights.tolist()}


def choose(chooser, row):
    """Name of the candidate the chooser expects to fit best."""
    row = np.asarray(row)[: len(chooser["mean"])]
    x = np.r_[(np.asarray(row) - np.asarray(chooser["mean"])) / np.asarray(chooser["spread"]), 1.0]
    return chooser["names"][int((x @ np.asarray(chooser["weights"])).argmax())]


def bank_candidates(bank, items):
    """Fill the "bank" candidates of `items` = [(visible, touching, cands), ...] in place."""
    if bank is None or not items:
        return
    index, fit = bank.lookup_many([item[0] for item in items], [item[1] for item in items])
    for (visible, touching, cands), found, score in zip(items, index, fit):
        cands["_bank_fit"], cands["_bank_fit5"] = float(score[0]), float(score.mean())
        if score[0] >= 0.5:
            cands["bank"] = visible | bank.full(found[0]) & touching
            trusted = [bank.full(i) for i, s in zip(found, score) if s >= 0.5]
            cands["bank vote"] = visible | (np.mean(trusted, axis=0) >= 0.5) & touching


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exports", type=Path, nargs="+")
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--gate", type=float, default=0.4)
    parser.add_argument("--order", choices=("model", "true"), default="model")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--bank", type=Path, default=None, help="shape bank from amodal_bank_export.py")
    parser.add_argument("--learned", type=Path, default=None,
                        help="answers of the learned completer for this export's query file")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--outline", type=Path, nargs=2, default=None, metavar=("ANSWERS", "QUERIES"),
                        help="answers of the outline model and the query file they answer")
    parser.add_argument("--dump", default="", help="save per-shape scores here (.npz)")
    parser.add_argument("--only_single", action="store_true",
                        help="score only the one-piece shapes that the outline model answered")
    parser.add_argument("--only_pieces", action="store_true",
                        help="score only the shapes seen as several pieces that the outline model answered")
    parser.add_argument("--only_outline", action="store_true",
                        help="score only the shapes the outline model answered (single-region units)")
    parser.add_argument("--save_chooser", type=Path, default=None,
                        help="fit the chooser on every shape of these exports and save it")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    scores, feats, drawing, domain, pending, keys = [], [], [], [], [], []
    learned = Learned(args.learned, args.threshold) if args.learned else None
    outline = Outline1D(*args.outline) if args.outline else None
    bank = size = None
    for which, export in enumerate(args.exports):
        table = np.load(export)
        infos = json.loads(str(table["index"]))
        size = int(table["size"])
        tag = "t" if which == 0 else f"u{which}"
        bank = Bank(args.bank, size) if args.bank and bank is None else bank
        for index, info in enumerate(infos):
            item = traced(table, index, args.exe, args.cache, size, tag)
            if "failed" in item:
                continue
            polygons, labels, ground = item["polygons"], item["labels"], item["ground"]
            pred = table[f"pred_{index}"].astype(np.float32)
            owner = table[f"owner_{index}"].astype(np.int32)
            full = A.unpack(table, "full", index, (info["shapes"], size, size))
            heights, _ = A.heights_of(pred, labels, ground)
            shown = np.bincount(owner[owner >= 0], minlength=len(full)).astype(np.float64)
            covered = 1 - shown / np.maximum(full.reshape(len(full), -1).sum(1), 1)
            regions = [r for r in range(len(polygons)) if r != ground and np.isfinite(heights[r]) and not polygons[r].is_empty]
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
                if covered[shape] < 0.02 or shown[shape] < 8 or not mine:
                    continue
                if args.order == "model":
                    top = max(heights[r] for r in mine)
                    over = [b for b in regions if b not in mine and heights[b] - top >= args.gate]
                    gap = float(np.mean([heights[b] for b in over]) - top) if over else 0.0
                else:
                    over = [b for b in regions if b not in mine and b in twin and twin[b] > shape
                            and (full[shape] & (owner == twin[b])).sum() >= 4]
                    gap = 1.0
                visible = np.isin(labels, mine)
                cover = np.isin(labels, over)
                cands, touching = candidates(visible, cover, [polygons[r] for r in mine], [polygons[b] for b in over], size)
                pending.append((visible, touching, cands, gap, full[shape].copy()))
                keys.append(f"{index}|{'.'.join(str(m) for m in sorted(mine))}")
                drawing.append(f"{tag}{index}")
                domain.append(info["domain"])
    bank_candidates(bank, [item[:3] for item in pending])
    if learned is not None:
        for key, (visible, touching, cands, _, _) in zip(keys, pending):
            learned.fill(key, visible, touching, cands)
        print(f"learned: answers for {sum(key in learned.row for key in keys)} of {len(keys)} shapes")
    if outline is not None:
        for key, (visible, touching, cands, _, _) in zip(keys, pending):
            outline.fill(key, visible, touching, cands, size)
        answered = [key in outline.row for key in keys]
        print(f"outline model: answers for {sum(answered)} of {len(keys)} shapes")
        if args.only_pieces:                                    # shapes seen as several pieces
            answered = [yes and "." in key.split("|")[1] for key, yes in zip(keys, answered)]
        if args.only_single:                                    # shapes seen as one piece
            answered = [yes and "." not in key.split("|")[1] for key, yes in zip(keys, answered)]
        if args.only_outline or args.only_pieces or args.only_single:
            pending = [item for item, yes in zip(pending, answered) if yes]
            drawing = [d for d, yes in zip(drawing, answered) if yes]
            domain = [d for d, yes in zip(domain, answered) if yes]
            keys = [k for k, yes in zip(keys, answered) if yes]
    if bank is not None:
        print(f"bank: {len(bank)} shapes")
    for visible, touching, cands, gap, truth in pending:
        scores.append([A.iou(cands[name], truth) for name in NAMES])
        feats.append(features(visible, touching, cands, gap, size))
    scores, feats, drawing = np.array(scores), np.array(feats), np.array(drawing)
    print(f"{len(scores)} covered shapes in {len(set(drawing.tolist()))} drawings, order: {args.order}, gate {args.gate}")
    for k, name in enumerate(NAMES):
        print(f"  {name:10s} {scores[:, k].mean():.3f}   best for {np.mean(scores.argmax(1) == k):.2f} of shapes")
    print(f"  best candidate per shape (perfect chooser): {scores.max(1).mean():.3f}")
    # By how much of the artist's shape is hidden: the more is hidden, the less the picture says.
    hidden = np.array([1 - (visible & truth).sum() / max(truth.sum(), 1) for visible, _, _, _, truth in pending])
    if args.dump:                                  # per-shape scores, and what is known at use about each shape
        cover_share = np.array([touching.sum() / max(visible.sum(), 1) for visible, touching, _, _, _ in pending])
        grown = np.array([(cands["outline"] & ~visible).sum() / max(visible.sum(), 1) if "outline" in cands else 0.0
                          for visible, _, cands, _, _ in pending])
        np.savez(args.dump, key=np.array(keys), names=np.array(NAMES), scores=scores, hidden=hidden,
                 drawing=drawing, cover_share=cover_share, grown=grown)
    shown = [n for n in ("visible", "hull", "bank", "learned", "outline") if n in NAMES]
    for low, high in ((0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        pick = (hidden >= low) & (hidden < high)
        if pick.any():
            print(f"  hidden {low:.2f}-{high:.2f}: {pick.sum():4d} shapes ({pick.mean():.0%})  "
                  + "  ".join(f"{n} {scores[pick, NAMES.index(n)].mean():.3f}" for n in shown)
                  + f"  perfect chooser {scores[pick].max(1).mean():.3f}")

    # A chooser: one ridge regression per candidate predicts its overlap from the features; the
    # candidate with the highest prediction is taken. Fitted on half of the drawings.
    fold = np.array([zlib.crc32(name.encode()) % 2 for name in drawing])
    chosen = np.zeros(len(scores))
    picks = np.zeros(len(scores), dtype=int)
    for test in (0, 1):
        fit, held = fold != test, fold == test
        mean, spread = feats[fit].mean(0), feats[fit].std(0) + 1e-6
        x_fit = np.c_[(feats[fit] - mean) / spread, np.ones(fit.sum())]
        x_held = np.c_[(feats[held] - mean) / spread, np.ones(held.sum())]
        weights = np.linalg.solve(x_fit.T @ x_fit + 3.0 * np.eye(x_fit.shape[1]), x_fit.T @ scores[fit])
        picks[held] = (x_held @ weights).argmax(1)
        chosen[held] = scores[held][np.arange(held.sum()), picks[held]]
    rng = np.random.default_rng(0)
    ids = np.unique(drawing)
    index_of = {d: np.flatnonzero(drawing == d) for d in ids}

    def spread_of(values):
        boots = [values[np.concatenate([index_of[d] for d in rng.choice(ids, len(ids))])].mean() for _ in range(1000)]
        return np.percentile(boots, [2.5, 97.5])

    hull = scores[:, NAMES.index("hull")]
    low, high = spread_of(chosen - hull)
    print(f"  chooser, tested on drawings it was not fitted on: {chosen.mean():.3f}  "
          f"(hull {hull.mean():.3f}; gain over hull {np.mean(chosen - hull):+.3f} [{low:+.3f},{high:+.3f}]; "
          f"better {int((chosen > hull + 0.01).sum())}, worse {int((chosen < hull - 0.01).sum())})")
    print("  chooser picks: " + ", ".join(f"{name} {np.mean(picks == k):.2f}" for k, name in enumerate(NAMES)))
    if args.save_chooser:
        chooser = fit_chooser(feats, scores)
        chooser.update(gate=args.gate, order=args.order, shapes=int(len(scores)), bank=str(args.bank) if args.bank else None)
        args.save_chooser.write_text(json.dumps(chooser), encoding="utf-8")
        print(f"  chooser fitted on all {len(scores)} shapes -> {args.save_chooser}")
    if args.out:
        np.savez_compressed(args.out, scores=scores, feats=feats, drawing=drawing, domain=np.array(domain), picks=picks)


if __name__ == "__main__":
    main()
