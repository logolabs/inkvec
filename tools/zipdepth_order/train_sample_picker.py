"""A picker for the flow matcher's samples: which of several completions is the right one?

    python train_sample_picker.py train <out_dir> --flow FLOW.pt --data_dir DIR --minutes 60 [--init COMPLETER.pt]
    python train_sample_picker.py pick <picker.pt> <queries.npz> <out.npz>

On real logos the best of 8 samples of the flow matcher overlaps the true shape 0.851 against
0.806 for its single answer (2026-11-18): the right completion is often among the samples, and
nothing says which. Simple rules (least spill outside the cover, least or most added area) do
not find it. The picker is a small network of the completer's shape that reads the usual input
with one candidate completion in the place where the flow matcher keeps its current state, and
gives the candidate a score. It is trained on the flow matcher's own samples (frozen), to rank
the candidates of one shape by their overlap with the true shape: the target is each
candidate's overlap minus the mean overlap of the shape's candidates, so that it learns which
is better, not how hard the shape is. (Sample-then-rerank; the scoring of hypotheses as in
Letzelter et al. 2023, from memory, not re-checked.)

Printed while training, on held-out outlines with real hidden stretches: the mean sample, the
picker's choice, the flow matcher's one-pass answer, and the best of the samples.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import outline_many
import train_outline1d as T
import train_outline_flow as FL


def flow_of(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    made = saved["args"]
    model = FL.FlowNet(width=made["width"], middle=made["middle"], outer=made["outer"], layers=made["layers"], heads=made["heads"],
                       channels=FL.CHANNELS + (FL.ROOM if made.get("room") else 0)).to(device)
    model.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()})
    return model.eval().requires_grad_(False), bool(made.get("room")), float(saved.get("noise", FL.NOISE))


def picker_of(sizes, room, device):
    return outline_many.JudgeNet(channels=FL.CHANNELS + (FL.ROOM if room else 0), **sizes).to(device)


@torch.no_grad()
def samples_of(flow, base, on, count, steps, generator, noise):
    """`count` completions per shape as offsets from the straight join [B, count, N, 2], and the one-pass answer."""
    out, first = [], None
    for _ in range(count):
        state, one = FL.sample(flow, base, on.float(), steps, generator, noise)
        out.append(state.clone())
        first = one.clone() if first is None else first
    return torch.stack(out, 1), first


def scores_of(picker, base, states):
    """The picker's score of every candidate [B, K]."""
    count, many = states.shape[:2]
    wide = base.repeat_interleave(many, 0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        votes = picker(FL.flow_input(wide, states.reshape(count * many, -1, 2), torch.zeros(count * many, device=base.device)))[0]
    return votes[:, 0].float().reshape(count, many)


@torch.no_grad()
def overlaps_of(guess, states, target, on):
    count, many = states.shape[:2]
    loops = (guess[:, None] + states * on[:, None, :, None]).reshape(count * many, -1, 2)
    return T.loop_overlap(loops, target.repeat_interleave(many, 0)).reshape(count, many)


@torch.no_grad()
def held_report(flow, picker, views, room, noise, device, shapes=1024):
    picker.eval()
    generator = torch.Generator(device=device).manual_seed(11)
    rows = {"sample": [], "picked": [], "one_pass": [], "best": [], "right": []}
    for at in range(0, min(shapes, len(views["xy"])), 256):
        part = {k: v[at:at + 256] for k, v in views.items()}
        base, guess, target = FL.inputs(part, room)
        on = part["flag"] > 0.5
        states, first = samples_of(flow, base, on, 8, 8, generator, noise)
        overlap = overlaps_of(guess, states, target, on)
        pick = scores_of(picker, base, states).argmax(1)
        rows["sample"].append(overlap.mean(1))
        rows["picked"].append(overlap.gather(1, pick[:, None])[:, 0])
        rows["best"].append(overlap.amax(1))
        rows["right"].append((overlap.gather(1, pick[:, None])[:, 0] >= overlap.amax(1) - 1e-6).float())
        rows["one_pass"].append(T.loop_overlap(guess + first * on[..., None], target))
    picker.train()
    return {k: round(float(torch.cat(v).mean()), 4) for k, v in rows.items()}


def train(args):
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    flow, room, noise = flow_of(args.flow, device)
    load = lambda name: {key: np.load(f"{args.data_dir}/{name}_{key}.npy") for key in T.KEYS if key != "pictures"}
    views = T.GpuViews(load("train"), device, real_share=0.9, gapped_share=0.7)
    own = T.GpuViews(load("held"), device, real_share=1.0)
    fixed = torch.Generator(device=device).manual_seed(1)
    held = own.batch(len(own.gapped), fixed, index=own.gapped, coarse=False, widths=(1.0, 1.0), disturb=False)
    sizes = dict(width=args.width, middle=args.middle, outer=args.outer, layers=args.layers, heads=args.heads)
    picker = picker_of(sizes, room, device)
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        state = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in saved["average"].items()}
        missing = picker.load_state_dict(FL.widen_stem(state, picker), strict=False)
        print(f"[INIT] completer weights from {args.init}; new: {sorted({k.split('.')[0] for k in missing.missing_keys})}", flush=True)
    optimizer = torch.optim.AdamW(picker.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95))
    generator = torch.Generator(device=device).manual_seed(args.seed)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    begun, step, next_report, losses = time.perf_counter(), 0, args.report_minutes * 60, []
    budget = args.minutes * 60

    def report():
        scores = held_report(flow, picker, held, room, noise, device)
        line = {"minutes": round((time.perf_counter() - begun) / 60, 1), "step": step, "loss": round(float(np.mean(losses[-200:])), 5) if losses else None, **scores}
        print("[VAL] " + json.dumps(line), flush=True)
        torch.save({"picker": picker.state_dict(), "sizes": sizes, "flow": args.flow, "step": step, "scores": scores}, Path(args.out) / "last.pt")

    while True:
        seconds = time.perf_counter() - begun
        if seconds >= budget:
            break
        if seconds >= next_report:
            next_report += args.report_minutes * 60
            report()
        batch = views.batch(args.batch, generator)
        base, guess, target = FL.inputs(batch, room)
        on = batch["flag"] > 0.5
        states, _ = samples_of(flow, base, on, args.candidates, args.steps, generator, noise)
        overlap = overlaps_of(guess, states, target, on)
        rate = args.lr * (min(1.0, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, seconds / budget))) + 0.01)
        for group in optimizer.param_groups:
            group["lr"] = rate
        scores = scores_of(picker, base.clone(), states)
        want = (overlap - overlap.mean(1, keepdim=True)) * 10.0
        loss = F.smooth_l1_loss(scores - scores.mean(1, keepdim=True), want, beta=0.1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(picker.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        step += 1
    report()


@torch.no_grad()
def pick(args):
    device = torch.device("cuda")
    saved = torch.load(args.picker, map_location="cpu", weights_only=False)
    flow, room, noise = flow_of(args.flow or saved["flow"], device)
    picker = picker_of(saved["sizes"], room, device)
    picker.load_state_dict(saved["picker"])
    picker.eval()
    queries = np.load(args.queries)
    xy, flag, t, chord = (torch.from_numpy(queries[k]).float().to(device) for k in ("xy", "flag", "t", "chord"))
    grids = torch.from_numpy(queries["cover"]).to(device) if room else None
    generator = torch.Generator(device=device).manual_seed(5)
    samples, scores, ones = [], [], []
    for start in range(0, len(xy), 128):
        part = slice(start, start + 128)
        low, high = xy[part].amin(1, keepdim=True), xy[part].amax(1, keepdim=True)
        centre, scale = (low + high) / 2, ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
        batch = {"xy": xy[part], "flag": flag[part], "t": t[part], "chord": chord[part]}
        if room:
            window = (high - low).amax(2, keepdim=True).clamp_min(1e-3)
            batch["room"] = T.room_of(xy[part], flag[part] > 0.5, T.unpack_grids(grids[part]), lambda spots: (spots - centre) / window)
        base, guess, _ = FL.inputs(batch, room)
        on = flag[part] > 0.5
        states, first = samples_of(flow, base, on, args.candidates, 8, generator, noise)
        scores.append(scores_of(picker, base, states).cpu().numpy())
        samples.append(((guess[:, None] + states * on[:, None, :, None]) * scale[:, None] + centre[:, None]).cpu().numpy())
        ones.append(((guess + first * on[..., None]) * scale + centre).cpu().numpy())
    samples, scores = np.concatenate(samples), np.concatenate(scores)
    np.savez_compressed(args.out, key=queries["key"], samples=samples.astype(np.float32), scores=scores, one=np.concatenate(ones).astype(np.float32),
                        picked=samples[np.arange(len(samples)), scores.argmax(1)].astype(np.float32))
    print(f"[PICK] {len(samples)} queries, {args.candidates} samples each -> {args.out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("train")
    one.add_argument("out")
    one.add_argument("--flow", required=True)
    one.add_argument("--data_dir", required=True)
    one.add_argument("--minutes", type=float, required=True)
    one.add_argument("--report_minutes", type=float, default=10)
    one.add_argument("--init", default="")
    one.add_argument("--batch", type=int, default=192)
    one.add_argument("--candidates", type=int, default=4)
    one.add_argument("--steps", type=int, default=4)
    one.add_argument("--lr", type=float, default=3e-4)
    one.add_argument("--width", type=int, default=96)
    one.add_argument("--middle", type=int, default=160)
    one.add_argument("--outer", type=int, default=1)
    one.add_argument("--layers", type=int, default=4)
    one.add_argument("--heads", type=int, default=4)
    one.add_argument("--seed", type=int, default=0)
    two = sub.add_parser("pick")
    two.add_argument("picker")
    two.add_argument("queries")
    two.add_argument("out")
    two.add_argument("--flow", default="")
    two.add_argument("--candidates", type=int, default=8)
    args = parser.parse_args()
    {"train": train, "pick": pick}[args.command](args)


if __name__ == "__main__":
    main()
