"""Score a trained layer graph model on real Inkvec graphs.

For each drawing the model is run twice: on the graph built from the SVG (what it trained on)
and on the graph Inkvec gives for a render of the same drawing (what it will be given). The
labels come from the SVG. Each Inkvec region takes them from its twin, the SVG region it
overlaps, and each Inkvec span from the SVG span between the same two regions, so both runs
are scored on the same questions. The gap between the two scores is what the difference
between training graphs and real graphs costs.

    python eval_layer_graph_native.py <model.pt> <inkvec.exe> <svg dir> <report.json>
        [--val-percent 10 | --all] [--trace-size 512] [--ground #ffffff] [--jpeg 85] [--cache DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from lxml import etree
from PIL import Image

from eval_inkvec_equivalence import FRAME, match_regions
from inkvec_graph import graph_from_map, trace_map
from layer_decode import (
    OBJECT_COUNTS, SPAN_COUNTS, decode, group_regions, score_objects, score_spans, truth_objects,
)
from layer_flat_model import build_model
from layer_graph_model import SPAN_POINTS, junction_rule
from prepare_layer_graphs import (
    MAX_REGIONS, MAX_RINGS, MAX_SPANS, graph_inputs, graph_labels, on_opaque_page,
)
from render_labels import _render_svg_bytes_rgba, compute_letterbox_transform
from svg_vector_graph import vector_graph_from_svg
from train_layer_graph import grouping_average_precision


def as_batch(values, device):
    return {key: torch.from_numpy(np.ascontiguousarray(value))[None].to(device)
            for key, value in values.items()}


def twin_spans(va, vb, a, b, rows_a, rows_b, to_b):
    """(row in the SVG graph, row in the Inkvec graph, walked the other way?) for every span
    that lies between the same two regions in both, where both have equally many."""
    def grouped(values, graph, rows, rename):
        out = defaultdict(list)
        for row, (left, right) in enumerate(zip(values["span_left"], values["span_right"])):
            left, right = int(left), int(right)
            if left in rename and right in rename:
                out[tuple(sorted((rename[left], rename[right])))].append(
                    (row, rename[left], graph["spans"][rows[row]]))
        return out

    ga = grouped(va, a, rows_a, to_b)
    gb = grouped(vb, b, rows_b, {j: j for j in to_b.values()})
    twins = []
    for pair in set(ga) & set(gb):
        if len(ga[pair]) != len(gb[pair]):
            continue
        free = list(gb[pair])
        for row_a, left_a, span_a in ga[pair]:
            middle = np.mean(np.asarray(span_a["points"]), axis=0)
            nearest = min(range(len(free)), key=lambda k: np.linalg.norm(
                np.mean(np.asarray(free[k][2]["points"]), axis=0) - middle))
            row_b, left_b, _ = free.pop(nearest)
            twins.append((row_a, row_b, left_a != left_b))
    return twins


TARGETS = (0.95, 0.98, 0.99)


def when_sure(score, right, wanted, tune):
    """What the model handles when it only acts above a confidence that makes it right
    `target` of the time.

    `score` is its confidence in each possible action, `right` whether acting would be
    correct, `wanted` whether the action should happen at all. The confidence bar is chosen
    on the drawings in `tune` and everything is reported on the other drawings, so the bar is
    not flattered by the data it is judged on. Coverage is the share of wanted actions it
    takes, correctly.
    """
    out = {}
    order = score[tune].argsort(descending=True)
    hits = right[tune][order].float().cumsum(0)
    taken = torch.arange(1, len(order) + 1)
    for target in TARGETS:
        fine = ((hits / taken) >= target) & (taken >= 20)
        if not fine.any():
            out[f"{target:.2f}"] = None
            continue
        bar = float(score[tune][order][int(fine.nonzero().max())])
        act = (score >= bar) & ~tune
        out[f"{target:.2f}"] = {
            "confidence bar": round(bar, 4), "acts on": int(act.sum()),
            "right when it acts": round(float(right[act].float().mean()), 4) if act.any() else None,
            "coverage": round(float((right & act).sum() / max(1, int((wanted & ~tune).sum()))), 4),
        }
    return out


BARS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)    # log-odds a pair must exceed to join


def one_hot(answers):
    return np.eye(3)[np.asarray(answers)]


def decoded_scores(cases):
    """Objects and order after decoding, for the model, the rules and two reference points.

    The bar for joining regions is chosen on the even drawings and everything is reported on
    the odd ones.
    """
    def run(case, logit, chance, bar=0.0, objects=None):
        out = decode(logit, chance, case["usable"], case["left"], case["right"], case["length"],
                     bar, objects)
        truth = truth_objects(case["same"])
        return {**score_objects(out["object"], truth), **score_spans(out["span"], case["truth"])}

    def pooled(rows):
        total = defaultdict(int)
        for row in rows:
            for key, value in row.items():
                total[key] += int(value)
            total["drawings fully right"] += int(
                row["drawings with all objects right"] and row["drawings with all spans right"])
        return total

    def shares(total):
        def ratio(a, b):
            return round(total[a] / total[b], 4) if total[b] else None
        return {
            "objects right": ratio("objects right", "objects"),
            "split objects right": ratio("split objects right", "split objects"),
            "objects wrongly joined": ratio("objects wrongly joined", "objects"),
            "drawings with all objects right": ratio("drawings with all objects right", "drawings"),
            "split-object drawings all right": ratio("split-object drawings all right",
                                                     "drawings with a split object"),
            "occlusions right": ratio("occlusions right", "occlusions"),
            "occlusions not cut": ratio("occlusions not cut", "occlusions"),
            "touching cut": ratio("touching cut", "touching"),
            "drawings with all spans right": ratio("drawings with all spans right", "drawings with spans"),
            "drawings fully right": ratio("drawings fully right", "drawings"),
            "counts": {key: total[key] for key in ("drawings", "objects", "split objects",
                                                   "drawings with a split object", "occlusions",
                                                   "touching")},
        }

    tune, test = cases[0::2], cases[1::2]
    if not tune or not test:
        return None
    best_bar, best = BARS[0], -1.0
    for bar in BARS:
        total = pooled(run(case, case["logit"], case["chance"], bar) for case in tune)
        score = total["objects right"] / max(1, total["objects"])
        if score > best:
            best_bar, best = bar, score
    alone = [np.arange(len(case["usable"])) for case in test]
    fill = [np.where(case["equal"], 10.0, -10.0) for case in test]
    return {
        "joining bar (log-odds), chosen on the other half": best_bar,
        "model": shares(pooled(run(case, case["logit"], case["chance"], best_bar) for case in test)),
        "model spans, true objects": shares(pooled(
            run(case, None, case["chance"], objects=np.where(t >= 0, t, t.max() + 1 + np.arange(len(t))))
            for case in test for t in [truth_objects(case["same"])])),
        "model spans, every region its own object": shares(pooled(
            run(case, None, case["chance"], objects=own) for case, own in zip(test, alone))),
        "rules (same fill, junction)": shares(pooled(
            run(case, table, one_hot(case["rule"])) for case, table in zip(test, fill))),
        "junction rule, every region its own object": shares(pooled(
            run(case, None, one_hot(case["rule"]), objects=own) for case, own in zip(test, alone))),
    }


class Tally:
    """Scores of one kind of graph, pooled over the drawings."""

    def __init__(self):
        self.logits, self.rule, self.labels = [], [], []
        self.counts = defaultdict(int)
        self.drawings = 0
        self.pair_drawing, self.cut = [], []
        self.cases, self.touch = [], []

    def add(self, group, relation, values, same, span_class):
        same = torch.as_tensor(same)
        keep = same >= 0
        self.logits.append(group[0].float().cpu()[keep])
        self.labels.append(same[keep])
        rgba = torch.as_tensor(values["region"][:, :4])
        equal = ((rgba[:, None] - rgba[None]).abs().amax(dim=-1) <= 2.5 / 255) & (rgba[:, 3] > 0)[:, None]
        self.rule.append(equal.float()[keep])
        predicted = relation[0].argmax(dim=-1).cpu()
        truth = torch.as_tensor(span_class)
        occluded = (truth == 0) | (truth == 1)
        self.counts["occlusions"] += int(occluded.sum())
        self.counts["direction right"] += int((occluded & (predicted == truth)).sum())
        self.counts["occlusion called touching"] += int((occluded & (predicted == 2)).sum())
        self.counts["touching"] += int((truth == 2).sum())
        self.counts["touching cut"] += int(((truth == 2) & (predicted != 2)).sum())
        # For acting only when sure: how confident it is in each merge and in each cut.
        self.pair_drawing.append(torch.full((int(keep.sum()),), self.drawings))
        chance = relation[0].float().softmax(dim=-1).cpu()
        side = chance[:, :2].argmax(dim=-1)
        known = truth >= 0
        self.cut.append(torch.stack((
            chance[:, :2].amax(dim=-1)[known], (side == truth)[known].float(),
            occluded[known].float(), torch.full((int(known.sum()),), float(self.drawings)),
        ), dim=1))
        self.drawings += 1
        rule = junction_rule(torch.as_tensor(values["span"]))
        self.counts["rule right"] += int((occluded & (rule == truth)).sum())
        self.counts["rule decided"] += int((occluded & (rule != 2)).sum())
        self.counts["rule touching cut"] += int(((truth == 2) & (rule != 2)).sum())
        # Scores that do not hang on where "touching" wins the vote: the side alone, and how
        # well the touching chance ranks the spans.
        self.counts["side right"] += int((occluded & (side == truth)).sum())
        self.touch.append(torch.stack((chance[:, 2][known], (truth == 2)[known].float(),
                                       (rule == 2)[known].float()), dim=1))
        regions = len(values["region"])
        self.cases.append({
            "logit": group[0].float().cpu().numpy()[:regions, :regions], "chance": chance.numpy(),
            "usable": np.asarray(values["region"][:, 3] > 0), "equal": equal.numpy(),
            "left": np.asarray(values["span_left"]), "right": np.asarray(values["span_right"]),
            "length": np.asarray(values["span"][:, 2 * SPAN_POINTS]),
            "same": same.numpy(), "truth": truth.numpy(), "rule": rule.numpy()})
        return predicted

    def summary(self):
        labels = torch.cat(self.labels) if self.labels else torch.zeros(0)
        counts = self.counts

        def ratio(a, b):
            return round(a / b, 4) if b else None

        sure = {}
        if len(labels):
            where = torch.cat(self.pair_drawing)
            chance = torch.cat(self.logits).sigmoid()
            sure["merging two regions"] = when_sure(chance, labels == 1, labels == 1, where % 2 == 0)
            cut = torch.cat(self.cut)
            sure["cutting a boundary"] = when_sure(cut[:, 0], cut[:, 1] > 0, cut[:, 2] > 0,
                                                   cut[:, 3].long() % 2 == 0)
            decided = counts["rule decided"] + counts["rule touching cut"]
            sure["junction rule as a cutter"] = {
                "right when it acts": ratio(counts["rule right"], decided),
                "coverage": ratio(counts["rule right"], counts["occlusions"])}
        touch = torch.cat(self.touch) if self.touch else torch.zeros(0, 3)
        return {
            "acting only when sure": sure,
            "objects and order after decoding": decoded_scores(self.cases),
            "side in front, touching option ignored": ratio(counts["side right"], counts["occlusions"]),
            "touching average precision": grouping_average_precision(touch[:, 0], touch[:, 1].long())
            if len(touch) else None,
            "junction rule: touching average precision":
                grouping_average_precision(touch[:, 2], touch[:, 1].long()) if len(touch) else None,
            "share of labelled spans that are touching": ratio(counts["touching"],
                                                               counts["touching"] + counts["occlusions"]),
            "pairs": int(len(labels)), "same-object pairs": int(labels.sum()),
            "grouping average precision": grouping_average_precision(torch.cat(self.logits), labels)
            if len(labels) else None,
            "same-fill rule average precision": grouping_average_precision(torch.cat(self.rule), labels)
            if len(labels) else None,
            "occlusion spans": counts["occlusions"],
            "occlusion direction accuracy": ratio(counts["direction right"], counts["occlusions"]),
            "occlusions called touching": ratio(counts["occlusion called touching"], counts["occlusions"]),
            "touching spans": counts["touching"],
            "touching spans the model would cut": ratio(counts["touching cut"], counts["touching"]),
            "junction rule: occlusion direction accuracy": ratio(counts["rule right"], counts["occlusions"]),
            "junction rule: share of occlusions it decides": ratio(counts["rule decided"], counts["occlusions"]),
            "junction rule: accuracy when it decides": ratio(counts["rule right"], counts["rule decided"]),
            "junction rule: touching spans it would cut": ratio(counts["rule touching cut"], counts["touching"]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("exe", type=Path)
    parser.add_argument("svgs", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--val-percent", type=int, default=10,
                        help="Use the drawings the cache builder held out at this setting")
    parser.add_argument("--all", action="store_true", help="Use every drawing")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--trace-size", type=int, default=512)
    parser.add_argument("--ground")
    parser.add_argument("--jpeg", type=int, default=0)
    parser.add_argument("--mode", default="quality")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--radio-size", type=int, help="Override the checkpoint's RADIO resolution")
    parser.add_argument("--radio-local-only", action="store_true")
    parser.add_argument("--blank-radio", action="store_true",
                        help="Zero the visual features to check decoder dependence on the raster")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    saved = torch.load(args.model, map_location="cpu", weights_only=False)
    model = build_model(saved["config"]).to(args.device).eval()
    samples = saved["config"].get("samples", 64)    # the flat model reads no fixed-count outline
    model.load_state_dict(saved["model"])
    radio = None
    if saved["config"].get("arch") in ("radio", "radio-transformer"):
        from layer_radio import RADIO_SIZE, RadioEncoder, attach_radio
        from prepare_layer_graphs import radio_image

        args.radio_size = args.radio_size if args.radio_size is not None else saved.get("radio_size", RADIO_SIZE)
        if args.radio_size < 256 or args.radio_size % 16:
            parser.error("--radio-size must be at least 256 and divisible by 16")
        radio = RadioEncoder(args.device, local_only=args.radio_local_only)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    svg, native = Tally(), Tally()
    agree = defaultdict(int)
    drawings = skipped = 0
    with tempfile.TemporaryDirectory() as tmp:
        for file in sorted(args.svgs.rglob("*.svg")):
            if args.limit and drawings >= args.limit:
                break
            raw = file.read_bytes()
            digest = hashlib.sha256(raw).digest()
            if not args.all and int.from_bytes(digest[:4], "big") % 100 >= args.val_percent:
                continue
            try:
                page = on_opaque_page(raw, args.ground, FRAME) if args.ground else raw
                a = vector_graph_from_svg(page, FRAME, trace_size=args.trace_size)
                if not 2 <= len(a["regions"]) <= MAX_REGIONS or len(a["spans"]) > MAX_SPANS:
                    raise ValueError("size")
                stem = (f"{file.parent.name}__{file.stem}.{args.mode}.{args.trace_size}"
                        f".{(args.ground or 'clear').lstrip('#')}.{args.jpeg}")
                kept = args.cache / f"{stem}.npz" if args.cache else None
                if kept is not None and kept.exists():
                    stored = np.load(kept)
                    rgba, data = stored["rgba"], stored["map"].tobytes()
                else:
                    root = etree.fromstring(page)
                    t = compute_letterbox_transform(root, target_size=args.trace_size)
                    root.set("viewBox", f"{t.vb_x} {t.vb_y} {t.vb_w} {t.vb_h}")
                    rgba = _render_svg_bytes_rgba(etree.tostring(root), t.content_w, t.content_h)
                    image = Path(tmp) / ("input.jpg" if args.jpeg else "input.png")
                    if args.jpeg:
                        Image.fromarray(rgba).convert("RGB").save(image, quality=args.jpeg)
                        rgba = np.asarray(Image.open(image).convert("RGBA"))
                    else:
                        Image.fromarray(rgba).save(image)
                    data = trace_map(args.exe, image, args.mode)
                    if kept is not None:
                        np.savez_compressed(kept, rgba=rgba, map=np.frombuffer(data, dtype=np.uint8))
                b = graph_from_map(data, rgba)
                va, rows_a, thin_a = graph_inputs(a, samples, 128, 3)
                vb, rows_b, _ = graph_inputs(b, samples, 128, 3)
                if max(len(va["xy"]), len(vb["xy"])) > MAX_RINGS or not rows_a or not rows_b:
                    raise ValueError("size")
            except Exception:  # noqa: BLE001 - drawings the builder or the bridge refuses
                skipped += 1
                continue
            same_a, class_a = graph_labels(a, rows_a, thin_a)
            to_b = {i: j for i, (j, _) in match_regions(a, b)[0].items()}
            # The same questions for both graphs: only pairs and spans that have a twin.
            same_svg = np.full_like(same_a, -1)
            same_native = np.full((len(b["regions"]),) * 2, -1, dtype=same_a.dtype)
            for i1, i2 in zip(*np.nonzero(same_a >= 0)):
                if i1 in to_b and i2 in to_b:
                    j1, j2 = sorted((to_b[i1], to_b[i2]))
                    same_svg[i1, i2] = same_native[j1, j2] = same_a[i1, i2]
            class_svg = [-1] * len(rows_a)
            class_native = [-1] * len(rows_b)
            twins = twin_spans(va, vb, a, b, rows_a, rows_b, to_b)
            for row_a, row_b, turned in twins:
                label = class_a[row_a]
                class_svg[row_a] = label
                class_native[row_b] = 1 - label if turned and label in (0, 1) else label
            with torch.no_grad(), torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                                                 enabled=args.device == "cuda"):
                batch_a, batch_b = as_batch(va, args.device), as_batch(vb, args.device)
                if radio is not None:
                    rgb = torch.from_numpy(radio_image(rgba, args.radio_size))[None].to(args.device)
                    features = radio(rgb)
                    if args.blank_radio:
                        features = torch.zeros_like(features)
                    batch_a = attach_radio(batch_a, features, args.radio_size)
                    batch_b = attach_radio(batch_b, features, args.radio_size)
                group_a, relation_a, _ = model(batch_a)
                group_b, relation_b, _ = model(batch_b)
            said_a = svg.add(group_a, relation_a, va, same_svg, class_svg)
            said_b = native.add(group_b, relation_b, vb, same_native, class_native)
            for row_a, row_b, turned in twins:
                if class_a[row_a] < 0:
                    continue
                answer = int(said_b[row_b])
                answer = 1 - answer if turned and answer in (0, 1) else answer
                agree["spans"] += 1
                agree["same answer"] += int(said_a[row_a]) == answer
            drawings += 1
    report = {
        "model": str(args.model), "drawings": drawings, "skipped": skipped,
        "input": {"mode": args.mode, "trace size": args.trace_size, "ground": args.ground,
                  "jpeg": args.jpeg},
        "on svg graphs": svg.summary(), "on inkvec graphs": native.summary(),
        "span answers that are the same on both": round(agree["same answer"] / agree["spans"], 4)
        if agree["spans"] else None,
    }
    if radio is not None:
        report["input"].update(radio_size=args.radio_size, blank_radio=args.blank_radio)
    args.report.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    for kind in ("on svg graphs", "on inkvec graphs"):
        print(f"\nACTING ONLY WHEN SURE, {kind}")
        for action, points in report[kind]["acting only when sure"].items():
            if "coverage" in points:
                print(f"  {action:28s} right when it acts {points['right when it acts']}, coverage {points['coverage']}")
                continue
            for target, point in points.items():
                print(f"  {action:28s} aimed at {target}: " + (
                    "cannot reach it" if point is None else
                    f"right when it acts {point['right when it acts']}, coverage {point['coverage']}, "
                    f"acts on {point['acts on']}"))


if __name__ == "__main__":
    main()
