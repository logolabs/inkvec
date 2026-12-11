"""A learned completer: the hidden part of one shape, from the picture, what shows and what covers.

    python amodal_completer.py train <out_dir> --manifest FILE --corpus DIR --minutes 180
        [--per_source 200000] [--batch 64] [--lr 4e-4] [--queries Q.npz:EXPORT.npz ...]
    python amodal_completer.py predict <checkpoint> <queries.npz> <export.npz> <out.npz>

One query = the picture (3 channels), the visible mask V of one shape and a cover mask C (the
regions taken to lie over it). The answer is the part of the shape's full silhouette inside C;
outside C the shape is known (it is V), so the loss is counted inside C only. Hidden shapes
overlap each other freely, so every shape is its own query: nothing competes for a pixel.
This is the quantity `amodal_inkvec` / `amodal_candidates` score (completed silhouette against
the artist's full silhouette), learned directly.

Labels are free: the GPU label builder renders every shape alone (`full_masks`) and the owner
of every pixel. Training queries are made to look like the queries the pipeline will ask:
  cover    all shapes above (half the time), a random subset of them, or all of them plus a few
           that are not above (the order model is sometimes wrong; under those the answer is
           empty by construction, because a shape's silhouette never reaches a pixel owned by
           a shape below it);
  visible  whole, or cut by a random line (the pipeline sometimes holds one piece of a shape);
  shapes   covered shapes are oversampled; some with nothing hidden are kept, so that adding
           nothing is learned too.
Drawings come through the trainer's leak guard (`gather_rank_svg_records`): no validation or
test drawing of the manifest, and none of their families. The validation score printed during
training is on the manifest's validation drawings with their true regions and the true order.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Norm(nn.GroupNorm):
    def __init__(self, channels):
        super().__init__(1, channels)


class Block(nn.Module):
    """ConvNeXt block (Liu et al. 2022): 7x7 depthwise, norm, 1x1 expand, GELU, 1x1 project."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = Norm(channels)
        self.expand = nn.Conv2d(channels, 4 * channels, 1)
        self.project = nn.Conv2d(4 * channels, channels, 1)
        nn.init.zeros_(self.project.weight)

    def forward(self, x):
        return x + self.project(F.gelu(self.expand(self.norm(self.depthwise(x)))))


class Completer(nn.Module):
    """U-Net of ConvNeXt blocks: 5 channels in (picture, visible, cover), one logit map out."""

    def __init__(self, widths=(64, 128, 256, 512), depths=(2, 2, 6, 2)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(5, widths[0], 4, stride=2, padding=1), Norm(widths[0]))
        self.down = nn.ModuleList()
        self.encode = nn.ModuleList()
        for level, (width, depth) in enumerate(zip(widths, depths)):
            self.encode.append(nn.Sequential(*[Block(width) for _ in range(depth)]))
            if level + 1 < len(widths):
                self.down.append(nn.Sequential(Norm(width), nn.Conv2d(width, widths[level + 1], 2, stride=2)))
        self.merge = nn.ModuleList()
        self.decode = nn.ModuleList()
        for level in range(len(widths) - 2, -1, -1):
            self.merge.append(nn.Conv2d(widths[level + 1] + widths[level], widths[level], 1))
            self.decode.append(Block(widths[level]))
        self.full = nn.Sequential(nn.Conv2d(5, 16, 3, padding=1), nn.GELU())
        self.head = nn.Sequential(nn.Conv2d(widths[0] + 16, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        skips, y = [], self.stem(x)
        for level, stage in enumerate(self.encode):
            y = stage(y)
            if level < len(self.down):
                skips.append(y)
                y = self.down[level](y)
        for merge, block in zip(self.merge, self.decode):
            skip = skips.pop()
            y = block(merge(torch.cat([F.interpolate(y, size=skip.shape[-2:], mode="nearest"), skip], dim=1)))
        y = F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([y, self.full(x)], dim=1))[:, 0]


def model_input(rgb_u8, visible, cover):
    """[B, 5, H, W] float: picture in -1..1, the two masks as 0/1."""
    return torch.cat([rgb_u8.float() / 127.5 - 1, visible[:, None].float(), cover[:, None].float()], dim=1)


def labels_of(records, device, size=384):
    """(picture uint8 [3,H,W], owner [H,W], full silhouettes [K,H,W]) per drawing, on the GPU."""
    import vello_zerodisk

    calls = []
    original = vello_zerodisk.derive_svg_labels_from_op_coverage_gpu

    def keeping(*a, **k):
        labels = original(*a, **k)
        calls.append((labels["owner_id"], labels["full_masks"]))
        return labels

    vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = keeping
    try:
        samples = vello_zerodisk.build_zero_disk_samples_from_records(
            raw_records=records, split="completer", target_size=size, n_vars=1, max_ops=64,
            include_peeled=False, device=device, log_stats=False, all_peel_states=False)
    finally:
        vello_zerodisk.derive_svg_labels_from_op_coverage_gpu = original
    out, pointer = [], 0
    for sample in samples:
        owner_cpu = sample["owner_id"]
        while not torch.equal(calls[pointer][0].to(torch.int16).cpu(), owner_cpu):
            pointer += 1
        owner, full = calls[pointer]
        pointer += 1
        out.append((sample["rgb"].to(device).permute(2, 0, 1).contiguous(), owner.long(), full))
    return out


def training_queries(drawings, generator, per_drawing=6):
    """Queries of a chunk of drawings: picture index, visible, cover, target (all on the GPU)."""
    index, visibles, covers, targets = [], [], [], []
    for number, (_, owner, full) in enumerate(drawings):
        count = full.shape[0]
        ids = torch.arange(count, device=owner.device).view(-1, 1, 1)
        shown = owner.unsqueeze(0) == ids
        shown_px = shown.flatten(1).sum(1)
        hidden_px = (full & ~shown).flatten(1).sum(1)
        usable = torch.nonzero(shown_px >= 16).flatten().tolist()
        covered = [k for k in usable if hidden_px[k] >= 8]
        plain = [k for k in usable if hidden_px[k] < 8 and k < count - 1]
        random.shuffle(covered)
        random.shuffle(plain)
        for k in covered[: per_drawing - 1] + plain[:1]:
            draw = float(torch.rand((), generator=generator))
            above = owner > k
            if draw < 0.5:
                cover = above
            else:
                keep = torch.rand(count, generator=generator).to(owner.device) < (0.6 if draw < 0.75 else 1.1)
                keep[: k + 1] = False
                if draw >= 0.75:                                # the order is sometimes wrong
                    keep[:k] = (torch.rand(k, generator=generator) < 0.2).to(owner.device)
                cover = keep[owner.clamp_min(0)] & (owner >= 0) & (owner != k)
            visible = shown[k]
            if float(torch.rand((), generator=generator)) < 0.2:   # one piece of the shape only
                ys, xs = torch.nonzero(visible, as_tuple=True)
                angle = float(torch.rand((), generator=generator)) * 6.2832
                side = (xs.float() - xs.float().mean()) * np.cos(angle) + (ys.float() - ys.float().mean()) * np.sin(angle)
                kept = torch.zeros_like(visible)
                kept[ys[side >= 0], xs[side >= 0]] = True
                if kept.sum() >= 16:
                    visible = kept
            if not cover.any():
                continue
            index.append(number)
            visibles.append(visible)
            covers.append(cover)
            targets.append(full[k] & cover)
    if not index:
        return None
    return (torch.tensor(index, device=drawings[0][1].device), torch.stack(visibles), torch.stack(covers),
            torch.stack(targets))


def completion_loss(logit, target, cover):
    """Cross-entropy and Dice, counted only inside the cover."""
    weight = cover.float()
    target = target.float()
    area = weight.flatten(1).sum(1).clamp_min(1)
    bce = (F.binary_cross_entropy_with_logits(logit.float(), target, reduction="none") * weight).flatten(1).sum(1) / area
    prob = torch.sigmoid(logit.float()) * weight
    overlap = (prob * target).flatten(1).sum(1)
    dice = 1 - (2 * overlap + 1) / (prob.flatten(1).sum(1) + target.flatten(1).sum(1) + 1)
    return (bce + dice).mean()


@torch.inference_mode()
def validation_score(model, drawings, batch=64):
    """Covered shapes of held-out drawings, true regions and true order: mean overlap of the
    completed silhouette with the artist's, beside the visible part alone."""
    model.eval()
    base, done = [], []
    for start in range(0, len(drawings), 16):
        group = drawings[start:start + 16]
        index, visibles, covers, fulls = [], [], [], []
        for number, (_, owner, full) in enumerate(group):
            ids = torch.arange(full.shape[0], device=owner.device).view(-1, 1, 1)
            shown = owner.unsqueeze(0) == ids
            shown_px = shown.flatten(1).sum(1).float()
            total = full.flatten(1).sum(1).float().clamp_min(1)
            for k in torch.nonzero((shown_px >= 8) & (1 - shown_px / total >= 0.02)).flatten().tolist():
                index.append(number)
                visibles.append(shown[k])
                covers.append(owner > k)
                fulls.append(full[k])
        for at in range(0, len(index), batch):
            which = torch.tensor(index[at:at + batch], device=group[0][1].device)
            visible, cover, truth = (torch.stack(x[at:at + batch]) for x in (visibles, covers, fulls))
            rgb = torch.stack([group[i][0] for i in which.tolist()])
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logit = model(model_input(rgb, visible, cover).contiguous(memory_format=torch.channels_last))
            whole = visible | ((logit.float() > 0) & cover)
            union = (whole | truth).flatten(1).sum(1).clamp_min(1)
            done.extend(((whole & truth).flatten(1).sum(1) / union).tolist())
            base.extend(((visible & truth).flatten(1).sum(1) / (visible | truth).flatten(1).sum(1).clamp_min(1)).tolist())
    model.train()
    return float(np.mean(base)), float(np.mean(done)), len(done)


@torch.inference_mode()
def predict_file(model, queries_path, export_path, out_path, device, batch=64):
    """Probabilities (uint8, 0 outside the cover) for every query of a file made by
    `amodal_queries.py`; the pictures come from the `amodal_export.py` file it was built on."""
    queries = np.load(queries_path)
    export = np.load(export_path)
    size = int(export["size"])
    drawing = queries["drawing"]
    unpack = lambda packed: torch.from_numpy(np.unpackbits(packed, axis=1)[:, : size * size].reshape(-1, size, size).astype(bool))
    probs = np.zeros((len(drawing), size, size), dtype=np.uint8)
    model.eval()
    for at in range(0, len(drawing), batch):
        rows = slice(at, at + batch)
        rgb = torch.stack([torch.from_numpy(export[f"rgb_{int(d)}"]).permute(2, 0, 1) for d in drawing[rows]]).to(device)
        visible, cover = unpack(queries["visible"][rows]).to(device), unpack(queries["cover"][rows]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logit = model(model_input(rgb, visible, cover).contiguous(memory_format=torch.channels_last))
        probs[rows] = (torch.sigmoid(logit.float()) * cover * 255).round().to(torch.uint8).cpu().numpy()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, prob=probs, key=queries["key"])
    print(f"[PREDICT] {len(drawing)} queries of {Path(queries_path).name} -> {out_path}", flush=True)


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = Completer().to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(saved["model"])
    return model, saved


def train(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    from train_full_corpus_ddp import gather_rank_svg_records

    started = time.perf_counter()
    records, _ = gather_rank_svg_records(0, 1, Path(args.corpus), Path(args.manifest), max_ops=64,
                                         include_diagrams=True, max_records_per_source=args.per_source)
    records = [r for r in records if not r.get("is_peeled") and r.get("svg_text")]
    random.shuffle(records)
    sources = {}
    for record in records:
        sources[record.get("domain", "?")] = sources.get(record.get("domain", "?"), 0) + 1
    held = []
    with open(args.manifest, encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                record = json.loads(line)
                if record.get("split") == "val" and not record.get("is_peeled") and record.get("svg_text"):
                    held.append(record)
    held = held[: args.val_drawings]
    validation = []
    for at in range(0, len(held), 64):
        validation.extend(labels_of(held[at:at + 64], device))
    print(f"[DATA] {len(records)} training drawings {sources}; {len(validation)} validation drawings; "
          f"gathered in {time.perf_counter() - started:.0f}s", flush=True)

    model = Completer().to(device).to(memory_format=torch.channels_last)
    print(f"[MODEL] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    forward = torch.compile(model) if args.compile else model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    budget = args.minutes * 60
    begun = time.perf_counter()
    next_report = args.report_minutes * 60
    step = seen = cursor = 0
    running, built_seconds = [], 0.0
    best = -1.0

    def save(name, scores):
        temporary = out / (name + ".part")
        torch.save({"model": model.state_dict(), "step": step, "seen": seen, "scores": scores,
                    "sources": sources, "args": vars(args)}, temporary)
        temporary.replace(out / name)

    def report():
        nonlocal best
        base, done, shapes = validation_score(model, validation)
        elapsed = time.perf_counter() - begun
        line = {"minutes": round(elapsed / 60, 1), "step": step, "queries_seen": seen,
                "loss": round(float(np.mean(running[-200:])), 4) if running else None,
                "val_visible_only": round(base, 4), "val_completed": round(done, 4), "val_shapes": shapes,
                "queries_per_sec": round(seen / max(elapsed, 1), 1), "label_share": round(built_seconds / max(elapsed, 1), 3)}
        print("[VAL] " + json.dumps(line), flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(line) + "\n")
        save("last.pt", line)
        if done > best:
            best = done
            save("best.pt", line)

    done_training = False
    while not done_training:
        if cursor >= len(records):
            random.shuffle(records)
            cursor = 0
        t0 = time.perf_counter()
        try:
            drawings = labels_of(records[cursor:cursor + args.chunk], device)
            queries = training_queries(drawings, generator) if drawings else None
        except Exception as error:                              # one bad chunk must not end the run
            print(f"[SKIP] chunk at {cursor}: {error!r}"[:200], flush=True)
            drawings, queries = [], None
        cursor += args.chunk
        built_seconds += time.perf_counter() - t0
        if queries is None:
            continue
        index, visible, cover, target = queries
        pictures = torch.stack([d[0] for d in drawings])
        for rows in torch.randperm(len(index), device=device).split(args.batch):
            elapsed = time.perf_counter() - begun
            if elapsed >= budget:
                done_training = True
                break
            share = elapsed / budget
            rate = args.lr * (min(1.0, share / 0.03) * 0.5 * (1 + np.cos(np.pi * share)) + 0.01)
            for group in optimizer.param_groups:
                group["lr"] = rate
            if len(rows) < args.batch:                          # one batch shape: no recompiling
                continue
            v, c, t = visible[rows], cover[rows], target[rows]
            rgb = pictures[index[rows]]
            if float(torch.rand((), generator=generator)) < 0.5:
                rgb, v, c, t = rgb.flip(-1), v.flip(-1), c.flip(-1), t.flip(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logit = forward(model_input(rgb, v, c).contiguous(memory_format=torch.channels_last))
            loss = completion_loss(logit, t, c)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            seen += len(rows)
            if step % 20 == 0:
                running.append(float(loss))
            if elapsed >= next_report:
                next_report += args.report_minutes * 60
                report()
        import vello_zerodisk

        if (cursor // args.chunk) % 8 == 0:
            vello_zerodisk.reset_vello_cuda_renderer()
    report()
    for item in args.queries or []:
        queries_path, export_path = item.split(":", 1)
        for name in ("last", "best"):
            chosen, _ = load_model(out / f"{name}.pt", device)
            predict_file(chosen, queries_path, export_path, out / f"pred_{name}_{Path(queries_path).stem}.npz", device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("out")
    t.add_argument("--manifest", required=True)
    t.add_argument("--corpus", required=True)
    t.add_argument("--minutes", type=float, required=True)
    t.add_argument("--report_minutes", type=float, default=15)
    t.add_argument("--per_source", type=int, default=200000)
    t.add_argument("--chunk", type=int, default=192, help="drawings rendered per chunk")
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=4e-4)
    t.add_argument("--val_drawings", type=int, default=300)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--queries", nargs="*", help="QUERIES.npz:EXPORT.npz pairs to answer when training ends")
    p = sub.add_parser("predict")
    p.add_argument("checkpoint")
    p.add_argument("queries")
    p.add_argument("export")
    p.add_argument("out")
    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        device = torch.device("cuda")
        model, _ = load_model(args.checkpoint, device)
        predict_file(model, args.queries, args.export, args.out, device)


if __name__ == "__main__":
    main()
