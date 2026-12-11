"""The outline completer with flow matching on the hidden stretches only. One or several GPUs.

    python train_outline_flow.py <out_dir> --manifest FILE --corpus DIR --minutes 120
        [--gpus 3] [--width 320 --middle 512 --layers 8] [--data_dir DIR] [--steps 8]

Same input as `train_outline1d` (a half-hidden outline as 1,024 points with the occlusion
stretches flagged and their straight-line guess) and the same U-shaped transformer, larger.
What is new: the answer is reached in several steps.

  state    for every hidden point, its offset from the straight line between its two junctions
           (the visible points are never touched: they are the condition);
  path     a straight path from noise to the true offset (rectified flow, Liu et al. 2022; flow
           matching, Lipman et al. 2022): at time s the model sees (1 - s) * noise + s * truth;
  target   the clean offset itself, from any point of the path. At s = 0 the input is pure noise
           and the answer is the one-pass completion, so the same weights serve one step or many;
  loss     the dot-to-dot loss on the hidden points, plus the two area terms.
At use the hidden points start as noise and take `--steps` Euler steps toward the model's answer.

Printed on outlines of held-out drawings, and on a fixed set of TRAINING outlines beside them (a
gap between the two means the model is memorising): the error and the overlap with the true
shape after one step, after `--steps` steps, and for the best of four samples.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import outline1d
import train_outline1d as T

CHANNELS = T.CHANNELS + 3          # the usual nine, the current offset of a hidden point (2), the time (1)
NOISE = 0.35
ROOM = 3        # the room under the cover to either side of the outline (2), and whether it is known (1)


PICTURE = 48    # channels the picture gives every outline point


class Block(torch.nn.Module):
    """ConvNeXt block: 7x7 depthwise, norm, two pointwise layers, residual."""

    def __init__(self, width):
        super().__init__()
        self.spread = torch.nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.norm = torch.nn.GroupNorm(1, width)
        self.mix = torch.nn.Sequential(torch.nn.Conv2d(width, 3 * width, 1), torch.nn.GELU(), torch.nn.Conv2d(3 * width, width, 1))

    def forward(self, x):
        return x + self.mix(self.norm(self.spread(x)))


class PictureTower(torch.nn.Module):
    """The drawing's picture (96 px) read by a small CNN at three scales (24, 12 and 6 cells a
    side). Every outline point takes the features at its own place from all three, so it knows
    what is painted around it, near and far. About 2.4M parameters."""

    def __init__(self, out=PICTURE):
        super().__init__()
        down = lambda a, b: torch.nn.Sequential(torch.nn.GroupNorm(1, a), torch.nn.Conv2d(a, b, 2, stride=2))
        self.stem = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 3, stride=2, padding=1), torch.nn.GELU(),
                                        torch.nn.Conv2d(32, 64, 3, stride=2, padding=1))
        self.fine = torch.nn.Sequential(Block(64), Block(64))
        self.middle = torch.nn.Sequential(down(64, 128), Block(128), Block(128))
        self.wide = torch.nn.Sequential(down(128, 256), Block(256), Block(256))
        self.out = torch.nn.Sequential(torch.nn.Linear(64 + 128 + 256, 256), torch.nn.GELU(), torch.nn.Linear(256, out))

    def forward(self, picture, where):
        """picture [B, 3, H, W] float, where [B, N, 2] in -1..1 -> [B, out, N]."""
        fine = self.fine(self.stem(picture))
        middle = self.middle(fine)
        wide = self.wide(middle)
        spots = where[:, :, None].to(fine.dtype)                                  # [B, N, 1, 2]
        taken = [F.grid_sample(level, spots, mode="bilinear", padding_mode="border", align_corners=False)[..., 0]
                 for level in (fine, middle, wide)]
        return self.out(torch.cat(taken, dim=1).transpose(1, 2)).transpose(1, 2)


def picture_input(picture, generator=None):
    """uint8 [B, H, W, 3 or 4] -> float [B, 3, H, W]. A picture with coverage (training) is put on
    a background of a random colour, as real pictures come on any background."""
    picture = picture.float() / 255
    colour = picture[..., :3]
    if picture.shape[-1] == 4:
        ground = torch.rand(len(picture), 1, 1, 3, device=picture.device, generator=generator)
        plain = torch.rand(len(picture), 1, 1, 1, device=picture.device, generator=generator)
        ground = torch.where(plain < 0.35, torch.ones_like(ground), ground)       # white is the common case
        colour = colour * picture[..., 3:] + ground * (1 - picture[..., 3:])
    return ((colour - 0.5) / 0.25).permute(0, 3, 1, 2).contiguous()


def inputs(batch, room):
    """Network input without the flow channels, the starting guess and the truth."""
    base, guess, target = T.features(batch["xy"], batch["flag"], batch["t"], batch["chord"], batch.get("truth"))
    if room:
        base = torch.cat([base, batch["room"].transpose(1, 2)], dim=1)
    if "cands" in batch:                                   # what ten library outlines say (outline_retrieve.py)
        base = torch.cat([base, batch["cands"]], dim=1)
    if "scene" in batch:                                   # the drawing's other shapes (outline_scene.py)
        base = torch.cat([base, batch["scene"]], dim=1)
    return base, guess, target


def widen_stem(state, room_model):
    """A checkpoint trained without the room channels, for a model that has them: the input
    layer gets three new columns per point, zero, so the model starts exactly where it was."""
    key = next(k for k in state if k.endswith("stem.weight"))
    old = state[key]
    patch_size = room_model.patch
    before = old.shape[1] // patch_size
    after = room_model.stem.in_features // patch_size
    if before == after:
        return state
    added = after - before
    column = [c if c < before - 3 else c + added for c in range(before)]     # the three flow channels stay last
    new = torch.zeros(old.shape[0], patch_size * after, dtype=old.dtype)
    for point in range(patch_size):
        for c in range(before):
            new[:, point * after + column[c]] = old[:, point * before + c]
    return {**state, key: new}                       # spread of the starting noise, in half-widths of the visible box


class HalfNorm(torch.nn.LayerNorm):
    """LayerNorm that stays in the precision of its input. Under autocast the stock one computes
    in 32-bit and converts back, twice per transformer layer (the BF16 trunk switch of
    perf_kit.pixel, for this network)."""

    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


def half_norms(model):
    count = 0
    for module in model.modules():
        for name, child in list(module.named_children()):
            if type(child) is torch.nn.LayerNorm:
                swap = HalfNorm(child.normalized_shape, eps=child.eps).to(child.weight.device)
                swap.load_state_dict(child.state_dict())
                setattr(module, name, swap)
                count += 1
    return count


class FlowNet(T.OutlineNetT):
    """The U-shaped transformer of `train_outline1d`, told the time at every level.

    Shape: groups of 4 points -> 256 positions (2 transformer layers) -> groups of 4 again ->
    64 positions (the middle layers) -> split back to 256 and joined with the earlier 256 (the
    one skip) -> 2 layers -> 4 points per position. Ring-relative rotary positions throughout.

    Time: a sinusoidal code of the flow time (as in DDPM / DiT) goes through a small MLP and is
    added to every position at the three places where a level starts: after the input layer,
    at the top of the middle, and after the skip. The time is also one plain input channel.
    This is lighter than DiT's adaptive layer norm in every block; the layers themselves are
    plain pre-norm transformer layers."""

    def __init__(self, picture=0, **kwargs):
        super().__init__(**kwargs)
        self.tower = PictureTower(picture) if picture else None
        width, middle = self.stem.out_features, self.merge.out_features
        self.time = torch.nn.Sequential(torch.nn.Linear(128, 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU())
        self.time_outer, self.time_middle, self.time_up = (torch.nn.Linear(256, width), torch.nn.Linear(256, middle),
                                                           torch.nn.Linear(256, width))
        for layer in (self.time_outer, self.time_middle, self.time_up):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    def with_picture(self, x, picture, where, on):
        """The input with the picture's channels put in before the three flow channels.
        `on` [B]: 1 where the view may look at its picture."""
        extra = self.tower(picture, where) * on.view(-1, 1, 1).to(x.dtype)
        return torch.cat([x[:, :-3], extra.to(x.dtype), x[:, -3:]], dim=1)

    def forward(self, x, picture=None, where=None, on=None, infill=True):
        if picture is not None:
            x = self.with_picture(x, picture, where, on)
        batch, _, points = x.shape
        moment = x[:, -1, 0].float()
        rates = torch.exp(-math.log(1000.0) * torch.arange(64, device=x.device) / 64)
        angle = moment[:, None] * 1000.0 * rates[None]
        code = self.time(torch.cat([angle.sin(), angle.cos()], dim=1).to(x.dtype))
        y = self.stem(x.transpose(1, 2).reshape(batch, points // self.patch, -1)) + self.time_outer(code)[:, None]
        outer = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.down_layers:
            y = layer(y, outer)
        skip = y
        y = self.merge(y.reshape(batch, y.shape[1] // self.patch, -1)) + self.time_middle(code)[:, None]
        inner = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.middle:
            y = layer(y, inner)
        y = self.join(torch.cat([self.split(y).reshape(batch, skip.shape[1], -1), skip], dim=2)) + self.time_up(code)[:, None]
        for layer in self.up_layers:
            y = layer(y, outer)
        return None, self.head(y).reshape(batch, points, 2).transpose(1, 2)


def flow_input(base, state, moment):
    """[B, 12, N]: the usual input, the current offsets of the hidden points, the time."""
    return torch.cat([base, state.transpose(1, 2), moment.view(-1, 1, 1).expand(-1, 1, base.shape[2])], dim=1)


@torch.no_grad()
def traced_view(batch, generator):
    """A view for the silhouette cleaner: the WHOLE outline as an imperfect trace would give it,
    and the artist's outline as the truth. Nothing is hidden; every point may move, so every
    point is flagged and the starting guess is the trace itself.

    A quarter of the views are left exact (a clean trace must come back unchanged). The others
    get, each with its own chance: softening over 5 to 25 points (corners rounded, as a blurry
    or upscaled picture gives), stair steps of a pixel grid 40 to 200 cells across the shape,
    and a slow wobble of up to 1.5 % of the shape's size (noise, JPEG)."""
    whole = batch["whole"]
    count, device = len(whole), whole.device
    rand = lambda *shape: torch.rand(*shape, device=device, generator=generator)
    size = (whole.amax(1, keepdim=True) - whole.amin(1, keepdim=True)).amax(2, keepdim=True)
    average = T.GpuViews.ring_average
    x = whole
    width = rand(count, 1, 1)
    soft = torch.where(width < 0.25, average(x, 5), torch.where(width < 0.5, average(x, 9), torch.where(width < 0.75, average(x, 17), average(x, 25))))
    x = torch.where(rand(count, 1, 1) < 0.5, soft, x)
    cell = size / (40 + 160 * rand(count, 1, 1))
    x = torch.where(rand(count, 1, 1) < 0.4, average(torch.round(x / cell) * cell, 3), x)
    wobble = average(torch.randn(count, whole.shape[1], 2, device=device, generator=generator), 17) * 4.0 * (0.015 * rand(count, 1, 1)) * size
    x = torch.where(rand(count, 1, 1) < 0.5, x + wobble, x)
    x = torch.where(rand(count, 1, 1) < 0.25, whole, x)
    out = {**batch, "xy": x, "flag": torch.ones_like(batch["flag"]), "t": torch.zeros_like(batch["t"]), "chord": x, "truth": whole}
    if "room" in out:
        out["room"] = torch.zeros_like(out["room"])
    return out


@torch.inference_mode()
def sample(model, base, on, steps, generator, noise=None):
    """Offsets of the hidden points after `steps` Euler steps from noise; also the first answer
    (the one-pass completion)."""
    count, points = base.shape[0], base.shape[2]
    state = (NOISE if noise is None else noise) * torch.randn(count, points, 2, device=base.device, generator=generator) * on[..., None]
    first = None
    for k in range(steps):
        now, then = k / steps, (k + 1) / steps
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            answer = model(flow_input(base, state, torch.full((count,), now, device=base.device)))[1]
        answer = answer.float().transpose(1, 2) * on[..., None]
        if first is None:
            first = answer
        state = state + (then - now) * (answer - state) / (1 - now)
    return state, first


@torch.inference_mode()
def score(model, views, steps, device, chunk=512, room=False, noise=None):
    """Error and overlap of the completed outline on a fixed set of views."""
    model.eval()
    generator = torch.Generator(device=device).manual_seed(7)
    rows = {"one_step": [], "many_steps": [], "best_of_4": [], "straight_line": []}
    overlap = {key: [] for key in rows}
    bends, true_bends = [], []
    for at in range(0, len(views["xy"]), chunk):
        part = {key: value[at:at + chunk] for key, value in views.items()}
        base, guess, target = inputs(part, room)
        if model.tower is not None:
            # The picture is read once; its channels then ride with the input through every step.
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                extra = model.tower(picture_input(part["picture"], generator), part["where"])
            base = torch.cat([base, extra.float() * part["real"].view(-1, 1, 1)], dim=1)
        on = part["flag"] > 0.5
        count = on.sum(1).clamp_min(1)
        error = lambda loop: ((loop - target).norm(dim=2) * on).sum(1) / count
        tries = [sample(model, base, on.float(), steps, generator, noise) for _ in range(1 if noise == 0 else 4)]
        loops = [guess + state for state, _ in tries]
        errors = torch.stack([error(loop) for loop in loops], 1)
        overlaps = torch.stack([T.loop_overlap(loop, target) for loop in loops], 1)
        first = guess + tries[0][1]
        bend = lambda loop: (torch.roll(loop, -1, 1) - 2 * loop + torch.roll(loop, 1, 1)) * 128.0
        bends.append((((bend(first) - bend(target)).norm(dim=2) * on).sum(1) / count))
        true_bends.append(((bend(target).norm(dim=2) * on).sum(1) / count))
        for name, e, o in (("one_step", error(first), T.loop_overlap(first, target)),
                           ("many_steps", errors[:, 0], overlaps[:, 0]),
                           ("best_of_4", errors.amin(1), overlaps.amax(1)),
                           ("straight_line", error(guess), T.loop_overlap(guess, target))):
            rows[name].append(e)
            overlap[name].append(o)
    model.train()
    out = {"bend_error_one_step": round(float(torch.cat(bends).mean()), 4), "bend_of_truth": round(float(torch.cat(true_bends).mean()), 4)}
    for name in rows:
        out[f"error_{name}"] = round(float(torch.cat(rows[name]).mean()), 4)
        out[f"overlap_{name}"] = round(float(torch.cat(overlap[name]).mean()), 4)
    return out


def worker(rank, world, args, data_dir, sources):
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    lead = rank == 0
    if world > 1:
        import torch.distributed as dist

        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{args.port}", rank=rank, world_size=world)
    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    out = Path(args.out)
    def load(name):
        data = {key: np.load(f"{data_dir}/{name}_{key}.npy") for key in T.KEYS if key != "pictures" or not args.more_bands}
        if name == "train" and args.more_bands:
            # Stacked-construction scenes added to a finished data folder. Their pictures are not
            # kept (no picture tower reads them); their drawing numbers follow the others'.
            more = {key: np.load(f"{args.out}/bands/{key}.npy") for key in T.KEYS if key != "pictures"}
            more["drawing"] = more["drawing"] + int(data["drawing"].max()) + 1
            for key, value in more.items():
                data[key] = np.concatenate([data[key], value.astype(data[key].dtype)])
        return data

    generator = torch.Generator(device=device).manual_seed(args.seed + rank)
    views = T.GpuViews(load("train"), device, real_share=args.real_share, gapped_share=args.gapped_share)
    library = None
    if args.retrieve:
        import outline_retrieve

        library = outline_retrieve.Library(views.rings, args.retrieve, device, size=args.library)
        if lead:
            print(f"[LIBRARY] {len(library.ids)} outlines fingerprinted; the completer reads {outline_retrieve.SHOWN} of them a shape", flush=True)
    scene = None
    if args.scene:
        import outline_scene

        scene = outline_scene.Scene(views)
    channels = (CHANNELS + (ROOM if args.room else 0) + (PICTURE if args.picture else 0)
                + (outline_retrieve.CHANNELS if library else 0))
    if lead:
        fixed = torch.Generator(device=device).manual_seed(1)
        plain = dict(coarse=False, widths=(1.0, 1.0), disturb=False)
        held = T.GpuViews(load("held"), device)
        own = T.GpuViews(load("held"), device, real_share=1.0)
        own_views = own.batch(len(own.gapped), fixed, index=own.gapped, **plain)      # real hidden stretches only
        held_views = held.batch(min(2048, held.count), fixed,
                                index=torch.randperm(held.count, device=device, generator=fixed)[:2048], **plain)
        seen_views = views.batch(2048, fixed, index=torch.randperm(views.count, device=device, generator=fixed)[:2048],
                                 **plain)
        if args.clean:
            held_views, own_views, seen_views = (traced_view(v, fixed) for v in (held_views, own_views, seen_views))
        if scene:
            held_scene = outline_scene.Scene(held)
            held_views["scene"], own_views["scene"], seen_views["scene"] = held_scene.read(held_views), held_scene.read(own_views), scene.read(seen_views)
            print(f"[SCENE] views with a neighbour, and with one above: training {scene.coverage(seen_views)}, held-out mix "
                  f"{held_scene.coverage(held_views)}, held-out real stretches {held_scene.coverage(own_views)}", flush=True)
        if library:
            # Held-out outlines are not in the library, so nothing has to be kept from them; a
            # training outline is never offered itself.
            for some, mine in ((held_views, None), (own_views, None), (seen_views, seen_views["index"])):
                parts = [library.read({k: v[at:at + 512] for k, v in some.items()}, None if mine is None else mine[at:at + 512])
                         for at in range(0, len(some["xy"]), 512)]
                some["cands"] = torch.cat(parts)

    if args.many or args.judge:
        import outline_many
    model = (outline_many.JudgeNet if args.judge else outline_many.ManyNet if args.many else outline_scene.SceneNet if scene else FlowNet)(width=args.width, middle=args.middle, outer=args.outer, layers=args.layers,
                    heads=args.heads, channels=channels, picture=PICTURE if args.picture else 0).to(device)
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        clean = lambda state: {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in state.items()}
        missing = model.load_state_dict(widen_stem(clean(saved["average"]), model), strict=False)   # the slow copy is the better one
        assert not missing.unexpected_keys and all(k.startswith(("tower.", "near.", "cross.", "slot", "nothing", "more.", "judge.")) for k in missing.missing_keys), missing
        if lead:
            print(f"[INIT] weights of step {saved.get('step')} from {args.init}", flush=True)
    if args.many:
        model.spread()
    model.embed.requires_grad_(False)                             # the fingerprint head is not used by this model
    if args.half_norm:
        swapped = half_norms(model)
        if lead:
            print(f"[SPEED] {swapped} layer norms kept in 16-bit", flush=True)
    average = copy.deepcopy(model).requires_grad_(False)          # slow copy of the weights, used for sampling
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as counter:
        model(torch.randn(4, channels + (outline_scene.EXTRA if scene else 0), outline1d.POINTS, device=device))
    forward_flops = counter.get_total_flops() / 4
    step_flops = 3 * forward_flops
    if lead:
        print(f"[MODEL] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters (width {args.width}, "
              f"middle {args.middle}, {args.layers} middle layers); {forward_flops / 1e9:.2f} GFLOP per outline forward; "
              f"{world} GPU(s), batch {args.batch} each", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95), fused=True)
    shared = model
    if world > 1:
        shared = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])
    run = torch.compile(shared) if args.compile else shared
    budget = args.minutes * 60
    begun = time.perf_counter()
    next_report = args.report_minutes * 60
    step, losses, best = 0, [], 1e9
    spent = [0.0]
    clock = torch.zeros(2, device=device)
    seconds = 0.0

    def save(name, scores):
        temporary = out / (name + ".part")
        torch.save({"model": model.state_dict(), "average": average.state_dict(), "step": step, "scores": scores,
                    "sources": sources, "args": vars(args), "noise": 0.0 if args.one_pass else NOISE}, temporary)
        temporary.replace(out / name)

    def report():
        nonlocal best
        elapsed = time.perf_counter() - begun
        plain = dict(room=args.room, noise=0.0 if args.one_pass else None)
        steps = 1 if args.one_pass else args.steps
        held_scores = score(average, held_views, steps, device, **plain)
        seen_scores = score(average, seen_views, steps, device, **plain)
        own_scores = score(average, own_views, steps, device, **plain)
        rate = step * args.batch * world / max(elapsed, 1)
        mean = lambda k: round(float(np.mean([l[k] for l in losses[-100:]])), 5) if losses else None
        line = {"minutes": round(elapsed / 60, 1), "step": step, "outlines_seen": step * args.batch * world,
                "loss_infill": mean(0), "loss_between": mean(1), "loss_enclosed": mean(2),
                **{f"held_{k}": v for k, v in held_scores.items()},
                **{f"real_{k}": v for k, v in own_scores.items() if k.startswith(("overlap", "bend"))},
                **{f"train_{k}": v for k, v in seen_scores.items() if "straight" not in k},
                "outlines_per_sec": round(rate), "tflops": round(rate * step_flops / 1e12, 1),
                "mfu": round(rate * step_flops / (T.PEAK_BF16 * world), 4)}
        print("[VAL] " + json.dumps(line), flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        save("last.pt", line)
        if held_scores["error_many_steps"] < best:
            best = held_scores["error_many_steps"]
            save("best.pt", line)

    while True:
        if step % 50 == 0:
            if lead:
                elapsed = time.perf_counter() - begun
                clock[0] = elapsed
                clock[1] = float(elapsed >= budget or (args.speed_only and step >= args.speed_only))
            if world > 1:
                dist.broadcast(clock, 0)
            seconds, stopping = clock.tolist()
            if stopping > 0:
                break
            if lead and not args.speed_only and seconds >= next_report:
                next_report += args.report_minutes * 60
                report()
        timing = lead and args.speed_only and 50 <= step < args.speed_only
        if timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        if step % args.reuse == 0:
            # A built view with new noise and a new time is a new training example, so each batch
            # of views serves `--reuse` steps: building them is the costly part outside the network.
            batch = traced_view(views.batch(args.batch, generator, coarse=False, disturb=False), generator) if args.clean else views.batch(args.batch, generator)
            if library:
                batch["cands"] = library.read(batch, batch["index"], generator=generator, training=True, blank=args.blank)
            if scene:
                batch["scene"] = scene.read(batch, generator=generator, training=True)
            base, guess, target = inputs(batch, args.room)
            on = batch["flag"] > 0.5
            truth = (target - guess) * on[..., None]
            if args.picture:
                look = batch["real"].float() * (torch.rand(len(truth), device=device, generator=generator) > args.picture_drop)
                seen = (picture_input(batch["picture"], generator), batch["where"], look)
        if timing:
            torch.cuda.synchronize()
            spent[0] += time.perf_counter() - t0
        share = min(1.0, seconds / budget)
        rate = args.lr * (min(1.0, (step + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * share)) + 0.005)
        for group in optimizer.param_groups:
            group["lr"] = rate
        moment = torch.rand(len(truth), device=device, generator=generator)
        moment = torch.where(torch.rand(len(truth), device=device, generator=generator) < 0.15,
                             torch.zeros_like(moment), moment)      # the one-pass case is trained on purpose
        if args.one_pass:
            moment = torch.zeros_like(moment)
        noise = (0.0 if args.one_pass else NOISE) * torch.randn(truth.shape, device=device, generator=generator) * on[..., None]
        state = (1 - moment.view(-1, 1, 1)) * noise + moment.view(-1, 1, 1) * truth
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            votes_of = run(flow_input(base, state, moment), *seen) if args.picture else run(flow_input(base, state, moment))
            answer = votes_of[1]
        if args.many:
            # Several answers: only the closest is trained on each example, and a judge learns which.
            loss, infill, wins, judged = outline_many.loss_of(votes_of[0], answer, guess, target, on, args.bend_weight)
            between = enclosed = torch.zeros((), device=device)
            if lead and step % args.many_log == 0:
                print(f"[MANY] step {step}: wins per answer {[round(float(w), 2) for w in wins]}, judge right {float(judged):.2f}, "
                      f"{outline_many.loss_of.seen}, lr {rate:.2e}", flush=True)
        else:
            predicted = guess + answer.float().transpose(1, 2) * on[..., None]
            infill = (F.smooth_l1_loss(predicted, target, beta=0.01, reduction="none").sum(2) * on).sum() / on.sum().clamp_min(1)
            between, enclosed = T.area_terms(predicted, target, on)
            loss = args.infill_weight * infill + args.area_weight * between + args.enclosed_weight * enclosed
            if args.judge and step % 4 == 0:
                # Which of the model's answer, the straight join and the shape as seen is best (outline_many.py).
                judged, labels, right = outline_many.judge_loss(votes_of[0], predicted, guess, base[:, :2].transpose(1, 2), target, on)
                loss = loss + 0.2 * judged
                if lead and step % 2000 == 0:
                    print(f"[JUDGE] step {step}: best is model / line / as seen {[round(float(w), 2) for w in labels]}, judge right {float(right):.2f}", flush=True)
        if args.bend_weight and not args.many:
            # The answer must bend where the true outline bends and nowhere else: the second
            # difference along the loop (junctions included) is matched to the truth's. Without
            # it the hidden points are right on average but jitter, and a jittery outline needs
            # many curves to write down.
            bend = lambda loop: (torch.roll(loop, -1, 1) - 2 * loop + torch.roll(loop, 1, 1)) * 128.0
            near = (on.float() + torch.roll(on, 1, 1).float() + torch.roll(on, -1, 1).float()).clamp(max=1)
            bent = (F.smooth_l1_loss(bend(predicted), bend(target), beta=0.01, reduction="none").sum(2) * near).sum() / near.sum().clamp_min(1)
            loss = loss + args.bend_weight * bent
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            keep = min(0.999, (1 + step) / (10 + step))
            for slow, fast in zip(average.parameters(), model.parameters()):
                slow.lerp_(fast, 1 - keep)
        step += 1
        if lead and step % 20 == 0:
            losses.append(tuple(float(v.detach()) for v in (infill, between, enclosed)))
        if lead and args.speed_only and step in (50, args.speed_only):
            torch.cuda.synchronize()
            if step == 50:
                mark = time.perf_counter()
            else:
                rate = (step - 50) * args.batch * world / (time.perf_counter() - mark)
                whole = time.perf_counter() - mark
                print(f"[SPEED] steady: {rate:.0f} outlines/s, {rate * step_flops / 1e12:.1f} TFLOPS, "
                      f"MFU {rate * step_flops / (T.PEAK_BF16 * world):.3f} (batch {args.batch} x {world} GPUs, "
                      f"reuse {args.reuse}, half_norm {args.half_norm}); building views {spent[0] / whole:.0%} of the time",
                      flush=True)
    if lead:
        report()
    if world > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--report_minutes", type=float, default=15)
    parser.add_argument("--per_source", type=int, default=60000)
    parser.add_argument("--max_svg_kb", type=int, default=150)
    parser.add_argument("--data_dir", default="", help="keep the outline arrays here and reuse them when present")
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--workers", type=int, default=56)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--middle", type=int, default=512)
    parser.add_argument("--outer", type=int, default=2)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8, help="Euler steps when sampling")
    parser.add_argument("--infill_weight", type=float, default=20.0)
    parser.add_argument("--area_weight", type=float, default=10.0)
    parser.add_argument("--enclosed_weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=29000 + os.getpid() % 2000)
    parser.add_argument("--shm", default="/dev/shm")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speed_only", type=int, default=0)
    parser.add_argument("--reuse", type=int, default=4, help="training steps per built batch of views")
    parser.add_argument("--half_norm", action=argparse.BooleanOptionalAction, default=False,
                        help="keep the layer norms in 16-bit under autocast")
    parser.add_argument("--room", action=argparse.BooleanOptionalAction, default=True,
                        help="give the model the room under the cover (needs outline arrays with the cover grid)")
    parser.add_argument("--judge", action="store_true", help="a judge of the model's answer, the straight join and the shape as seen")
    parser.add_argument("--many_log", type=int, default=2000)
    parser.add_argument("--many", action="store_true", help="several answers and a judge (outline_many.py) instead of one averaged answer")
    parser.add_argument("--clean", action="store_true", help="train a silhouette cleaner: an imperfect trace in, the artist's outline out")
    parser.add_argument("--more_bands", type=int, default=0, help="stacked-construction scenes added to a finished data folder")
    parser.add_argument("--scene", action="store_true", help="the completer reads the drawing's other shapes, with above or below")
    parser.add_argument("--retrieve", default="", help="embedder checkpoint (train_outline1d.py): the completer reads ten library outlines")
    parser.add_argument("--library", type=int, default=500000, help="outlines in the library (drawn from the training outlines)")
    parser.add_argument("--blank", type=float, default=0.15, help="share of training views shown no candidates")
    parser.add_argument("--glyphs", default="", help="folder of the font collection's shards: adds lettering scenes to the data")
    parser.add_argument("--glyph_scenes", type=int, default=16, help="scenes made from every font")
    parser.add_argument("--bands", type=int, default=0, help="stacked-construction scenes (strips, shadows, offset copies) to add to the data")
    parser.add_argument("--bend_weight", type=float, default=0.0,
                        help="weight of matching the outline's bending (second difference) to the truth's")
    parser.add_argument("--one_pass", action="store_true",
                        help="a plain one-pass model: no noise, no time; the answer is read in one go (for a tiny shipped model)")
    parser.add_argument("--picture", action=argparse.BooleanOptionalAction, default=False,
                        help="a vision tower reads the drawing's picture (needs outline arrays with pictures)")
    parser.add_argument("--picture_drop", type=float, default=0.1, help="share of views that may look but are not shown the picture")
    parser.add_argument("--real_share", type=float, default=0.6,
                        help="share of views of an outline with hidden stretches of its own that use them")
    parser.add_argument("--gapped_share", type=float, default=0.0,
                        help="share of views drawn from the outlines that have a hidden stretch of their own")
    parser.add_argument("--init", default="", help="start from this checkpoint (weights only)")
    parser.add_argument("--build_only", action="store_true", help="write the outline arrays to --data_dir and stop")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    data_dir, sources = T.stage_data(args)
    if args.more_bands:
        import band_scenes

        made = outline1d.build_dataset(list(band_scenes.scenes(args.more_bands)), processes=48)
        Path(args.out, "bands").mkdir(exist_ok=True)
        for key in T.KEYS:
            if key != "pictures":
                np.save(Path(args.out, "bands", f"{key}.npy"), made[key])
        print(f"[DATA] {args.more_bands} stacked-construction scenes -> {len(made['rings'])} more outlines "
              f"({float((made['gaps'] > 0).mean()):.0%} with a real hidden stretch)", flush=True)
        del made
    if args.build_only:
        return
    try:
        if args.gpus > 1:
            torch.multiprocessing.spawn(worker, args=(args.gpus, args, str(data_dir), sources), nprocs=args.gpus, join=True)
        else:
            worker(0, 1, args, str(data_dir), sources)
    finally:
        if not args.data_dir:
            shutil.rmtree(data_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
