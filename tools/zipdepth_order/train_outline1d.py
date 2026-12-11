"""The masked-view outline model: one encoder for retrieval and for infilling. One GPU.

    python train_outline1d.py <out_dir> --manifest FILE --corpus DIR --minutes 240
        [--per_source 60000] [--batch 1024] [--lr 1e-3] [--workers 56] [--data FILE.npz]

Input: a closed outline as 1,024 points (`outline1d`). The masked view is what would be seen of
a covered shape (occlusion stretches flagged, each with its straight-line starting guess); the
full view is the whole outline.

Network (a 1D U-Net with a transformer in the middle):
  down   circular convolutions (ConvNeXt blocks, Liu et al. 2022) with stride 2:
         1024 -> 512 -> 256 -> 128 -> 64 positions; a loop has no start, and circular padding
         keeps it that way;
  middle transformer layers over the 64 positions, with no position code (every position carries
         its own coordinates), so the whole stays independent of where the loop starts;
  up     the mirror, with skips, back to 1,024 positions: an offset from the starting guess at
         every hidden slot;
  embed  the mean of the 64 middle positions, projected to a unit vector.

Training (one set of weights; a slow moving-average copy is the target network):
  infill    hidden slots regress to the true outline at the same fraction of the stretch;
  retrieve  the masked view's vector must match the moving-average copy's vector of the FULL
            view of the same shape and differ from the other shapes of the batch (InfoNCE,
            van den Oord et al. 2018; a momentum target as in MoCo, He et al. 2020).
Positions are scaled to the visible loop's own box and each point also carries its direction of
travel, so the vector depends little on where a shape sits or how large it is.

Held-out score (validation drawings of the manifest, never trained on): how often the masked
view's nearest full outline is its own (among the held-out outlines plus training distractors),
and the infill error beside the straight-line guess.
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
from torch import nn

import outline1d

PEAK_BF16 = 989e12            # dense bf16 FLOP/s of one GH200, the figure perf_kit uses for MFU
CHANNELS = 9


class Block(nn.Module):
    """ConvNeXt block on a loop: 7-wide circular depthwise, norm, expand, GELU, project."""

    def __init__(self, width):
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, 7, padding=3, padding_mode="circular", groups=width)
        self.norm = nn.GroupNorm(1, width)
        self.expand = nn.Conv1d(width, 4 * width, 1)
        self.project = nn.Conv1d(4 * width, width, 1)
        nn.init.zeros_(self.project.weight)

    def forward(self, x):
        return x + self.project(F.gelu(self.expand(self.norm(self.depthwise(x)))))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class OutlineNet(nn.Module):
    def __init__(self, widths=(64, 128, 256, 384), depths=(1, 2, 2, 2), middle=384, layers=4, heads=6, embed=256):
        super().__init__()
        self.stem = nn.Conv1d(CHANNELS, widths[0], 7, padding=3, padding_mode="circular")
        self.encode = nn.ModuleList([nn.Sequential(*[Block(w) for _ in range(d)]) for w, d in zip(widths, depths)])
        nexts = (*widths[1:], middle)
        self.down = nn.ModuleList([nn.Sequential(nn.GroupNorm(1, w), nn.Conv1d(w, n, 2, stride=2))
                                   for w, n in zip(widths, nexts)])
        self.middle = nn.ModuleList([Attention(middle, heads) for _ in range(layers)])
        self.merge = nn.ModuleList([nn.Conv1d(n + w, w, 1) for w, n in zip(widths[::-1], nexts[::-1])])
        self.decode = nn.ModuleList([Block(w) for w in widths[::-1]])
        self.head = nn.Conv1d(widths[0], 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.embed = nn.Sequential(nn.Linear(middle, middle), nn.GELU(), nn.Linear(middle, embed))

    def forward(self, x, infill=True):
        """x [B, 9, N] -> (unit vector [B, E], offsets [B, 2, N] or None)."""
        skips, y = [], self.stem(x)
        for stage, down in zip(self.encode, self.down):
            y = stage(y)
            skips.append(y)
            y = down(y)
        y = y.transpose(1, 2)
        for layer in self.middle:
            y = layer(y)
        vector = self.embed(y.mean(1)).float()
        if not infill:
            return vector, None
        y = y.transpose(1, 2)
        for merge, block in zip(self.merge, self.decode):
            skip = skips.pop()
            y = block(merge(torch.cat([F.interpolate(y, scale_factor=2.0, mode="nearest"), skip], dim=1)))
        return vector, self.head(y)


def ring_rotation(length, width, device):
    """Rotary position code for a ring (Su et al. 2021, RoFormer), with whole-number
    frequencies: turning positions i and j by it makes attention depend on (i - j) round the
    ring only, so the network still has no first point."""
    half = width // 2
    frequency = torch.unique(torch.logspace(0, math.log10(max(length // 2, 2)), half, device=device).round())
    frequency = torch.cat([frequency, torch.zeros(half - len(frequency), device=device)])
    angle = 2 * math.pi * torch.arange(length, device=device)[:, None] * frequency[None] / length
    return angle.cos(), angle.sin()


class RingLayer(nn.Module):
    """Transformer layer on a ring of positions [B, L, W], ring-relative attention."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, turn):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        cos, sin = turn[0].to(q.dtype), turn[1].to(q.dtype)

        def rotate(y):
            a, b = y[..., 0::2], y[..., 1::2]
            return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)

        x = x + self.out(F.scaled_dot_product_attention(rotate(q), rotate(k), v).transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class OutlineNetT(nn.Module):
    """The same U shape built from matrix products only, which this hardware runs best:
    groups of 4 points become one position (1,024 -> 256), transformer layers there, groups of 4
    again (256 -> 64) for the middle, then back up with a skip. Merging and splitting are
    reshapes followed by a linear map; there are no convolutions and no per-channel norms."""

    def __init__(self, width=256, middle=384, outer=2, layers=6, heads=8, embed=256, patch=4, channels=CHANNELS):
        super().__init__()
        self.patch, self.heads = patch, heads
        self.stem = nn.Linear(channels * patch, width)
        self.down_layers = nn.ModuleList([RingLayer(width, heads) for _ in range(outer)])
        self.merge = nn.Linear(width * patch, middle)
        self.middle = nn.ModuleList([RingLayer(middle, heads) for _ in range(layers)])
        self.split = nn.Linear(middle, width * patch)
        self.join = nn.Linear(2 * width, width)
        self.up_layers = nn.ModuleList([RingLayer(width, heads) for _ in range(outer)])
        self.head = nn.Linear(width, 2 * patch)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.embed = nn.Sequential(nn.Linear(middle, middle), nn.GELU(), nn.Linear(middle, embed))
        self.turns = {}

    def turn(self, length, width, device):
        key = (length, width, str(device))
        if key not in self.turns:
            self.turns[key] = ring_rotation(length, width // self.heads, device)
        return self.turns[key]

    def forward(self, x, infill=True):
        batch, _, points = x.shape
        y = self.stem(x.transpose(1, 2).reshape(batch, points // self.patch, -1))
        outer = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.down_layers:
            y = layer(y, outer)
        skip = y
        y = self.merge(y.reshape(batch, y.shape[1] // self.patch, -1))
        inner = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.middle:
            y = layer(y, inner)
        vector = self.embed(y.mean(1)).float()
        if not infill:
            return vector, None
        y = self.join(torch.cat([self.split(y).reshape(batch, skip.shape[1], -1), skip], dim=2))
        for layer in self.up_layers:
            y = layer(y, outer)
        return vector, self.head(y).reshape(batch, points, 2).transpose(1, 2)


SIZES = (64, 128, 256)       # every prefix of the vector is trained as a fingerprint of its own
REDRAW = 128                 # points of the rough whole shape drawn from the fingerprint alone


class Redraw(nn.Module):
    """The whole shape, roughly, from the fingerprint and nothing else: no skip connection
    reaches this path, so whatever it needs must be in the vector. The points come in no fixed
    order (a loop has no first point); they are scored as a set."""

    def __init__(self, embed=256, width=768, points=REDRAW):
        super().__init__()
        self.points = points
        self.net = nn.Sequential(nn.Linear(embed, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, 2 * points))

    def forward(self, vector):
        return self.net(vector).float().view(len(vector), self.points, 2)


def set_distance(drawn, truth):
    """Chamfer distance between two point sets [B, K, 2] and [B, M, 2], per sample."""
    apart = torch.cdist(drawn.float(), truth.float())
    return apart.amin(2).mean(1) + apart.amin(1).mean(1)


def whole_shape(full, points=REDRAW):
    """The full outline in its own box, thinned to `points` points: the redraw target."""
    low, high = full.amin(1, keepdim=True), full.amax(1, keepdim=True)
    scaled = (full - (low + high) / 2) / ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
    return scaled[:, :: full.shape[1] // points]


def fingerprint(vector, size=None):
    """Unit fingerprint from the first `size` numbers of a raw vector (Matryoshka representation
    learning, Kusupati et al. 2022: one vector, usable at several lengths)."""
    return F.normalize(vector if size is None else vector[:, :size], dim=1)


def features(xy, flag=None, t=None, chord=None, truth=None, gap_input="line"):
    """Network input [B, 9, N] from points [B, N, 2] (any frame), and the truth in the same
    scaled frame. Channels: position (2), direction of travel (2), on an occlusion edge (1),
    fraction along the stretch (1), straight-line guess minus position (2), log loop length (1)."""
    low, high = xy.amin(1, keepdim=True), xy.amax(1, keepdim=True)
    centre = (low + high) / 2
    scale = ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
    p = (xy - centre) / scale
    ahead = torch.roll(p, -1, 1) - torch.roll(p, 1, 1)
    direction = ahead / ahead.norm(dim=2, keepdim=True).clamp_min(1e-6)
    length = (torch.roll(p, -1, 1) - p).norm(dim=2).sum(1, keepdim=True)
    zeros = torch.zeros_like(p[..., 0])
    flag = zeros if flag is None else flag
    t = zeros if t is None else t
    guess = p if chord is None else (chord - centre) / scale
    if gap_input == "zeros":
        # The comparison the owner asked about: a gap is only flagged; position, direction,
        # fraction and starting guess are blank there, and the answer is predicted outright.
        seen = (1 - flag)[..., None]
        guess = p * seen
        x = torch.cat([p * seen, direction * seen, flag[..., None], torch.zeros_like(p[..., :1]),
                       torch.zeros_like(p), (length.log() / 3)[..., None].expand(-1, p.shape[1], 1)], dim=2).transpose(1, 2)
    else:
        x = torch.cat([p, direction, flag[..., None], t[..., None], guess - p,
                       (length.log() / 3)[..., None].expand(-1, p.shape[1], 1)], dim=2).transpose(1, 2)
    target = None if truth is None else (truth - centre) / scale
    return x.contiguous(), guess, target


ROOM_STEPS, ROOM_STEP = 16, 0.1


def unpack_grids(packed):
    """[B, G*G/8] uint8 (numpy packbits order) -> [B, G, G] float."""
    side = outline1d.GRID
    shifts = torch.arange(7, -1, -1, device=packed.device)
    return ((packed[:, :, None] >> shifts) & 1).reshape(len(packed), side, side).float()


def room_of(xy, on, grids, to_grid):
    """How far the cover reaches from each point, to either side of the outline: [B, N, 3].

    From every point a ray runs along the outline's normal, one each way, in ROOM_STEPS steps
    of ROOM_STEP of the visible loop's half-size (the unit of the network's input). The room is
    the length of the run of cover cells from the point on. Third channel: 1 where the room is
    known (`on`), and the first two are zero elsewhere. `to_grid` maps points [B, M, 2] of the
    frame of `xy` to grid coordinates in -1..1; `grids` is [B, G, G] with 1 on the cover."""
    count, points = xy.shape[:2]
    low, high = xy.amin(1, keepdim=True), xy.amax(1, keepdim=True)
    scale = ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
    ahead = torch.roll(xy, -1, 1) - torch.roll(xy, 1, 1)
    ahead = ahead / ahead.norm(dim=2, keepdim=True).clamp_min(1e-6)
    normal = torch.stack([ahead[..., 1], -ahead[..., 0]], -1)
    reach = (torch.arange(1, ROOM_STEPS + 1, device=xy.device) * ROOM_STEP)[None, None, :, None] * scale[:, :, None]
    rooms = []
    for sign in (1.0, -1.0):
        spots = xy[:, :, None] + sign * normal[:, :, None] * reach                    # [B, N, K, 2]
        where = to_grid(spots.reshape(count, -1, 2)).reshape(count, points, ROOM_STEPS, 2)
        inside = F.grid_sample(grids[:, None], where, mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
        rooms.append((inside > 0.5).float().cumprod(2).sum(2) * ROOM_STEP)
    known = on.float()
    return torch.stack([rooms[0] * known, rooms[1] * known, known], -1)


class GpuViews:
    """Masked and full views built on the GPU, a whole batch at once (`outline1d.masked_view`
    and `outline1d.Views`, vectorised). The outlines live in GPU memory; no worker processes.

    A hidden stretch covers a run of the loop's own points. Each of those points is replaced by
    the occlusion edge at the same fraction of the stretch, so the visible loop keeps its point
    order and the true outline at a slot is simply the point that was replaced. The visible
    loop is then resampled evenly along its length."""

    def __init__(self, data, device, real_share=0.6, gapped_share=0.0):
        self.device = device
        # `gapped_share` of the views are drawn from the outlines that have a hidden stretch of
        # their own (0: outlines are drawn evenly, as before).
        self.gapped_share = gapped_share
        self.gapped = torch.from_numpy(np.flatnonzero(data["gaps"] > 0)).to(device)
        self.cover = torch.from_numpy(data["cover"]).to(device) if "cover" in data else None
        self.pictures = torch.from_numpy(data["pictures"]).to(device) if "pictures" in data else None
        self.drawing = torch.from_numpy(data["drawing"]).to(device).long() if "drawing" in data else None
        self.rings = torch.from_numpy(data["rings"]).to(device)
        self.intervals = torch.from_numpy(data["intervals"]).to(device)
        self.edges = torch.from_numpy(data["edges"]).to(device)
        self.has_edge = torch.from_numpy(data["has_edge"]).to(device)
        self.gaps = torch.from_numpy(data["gaps"]).to(device).long()
        self.real_share = real_share
        self.count = len(self.rings)

    @staticmethod
    def at(loop, fraction):
        """Points of closed loops [B, P, 2] at fractions [B, K] of their point index."""
        points = loop.shape[1]
        where = fraction % 1.0 * points
        low = where.floor().long() % points
        part = (where - where.floor())[..., None]
        take = lambda index: loop.gather(1, index[..., None].expand(-1, -1, 2))
        return take(low) * (1 - part) + take((low + 1) % points) * part

    @staticmethod
    def ring_average(values, width):
        """Running mean of [B, N, 2] round the ring over `width` neighbours (odd)."""
        half = width // 2
        padded = torch.cat([values[:, -half:], values, values[:, :half]], 1).transpose(1, 2)
        return F.avg_pool1d(padded, width, stride=1).transpose(1, 2)

    @torch.no_grad()
    def batch(self, size, generator, index=None, n=outline1d.POINTS, coarse=True, widths=(0.7, 2.0), disturb=True):
        device = self.device
        rand = lambda *shape: torch.rand(*shape, device=device, generator=generator)
        randn = lambda *shape: torch.randn(*shape, device=device, generator=generator)
        if index is None:
            index = torch.randint(self.count, (size,), device=device, generator=generator)
            if self.gapped_share > 0 and len(self.gapped):
                own = self.gapped[torch.randint(len(self.gapped), (size,), device=device, generator=generator)]
                index = torch.where(rand(size) < self.gapped_share, own, index)
        loop = self.rings[index].float() / outline1d.QUANT                     # [B, P, 2]
        stored_loop = loop
        full_loop = loop
        if coarse:
            # The outline as a source of fewer points would give it: resampled to a random count
            # (one count per batch), everything below is built at that count, and the visible
            # loop is brought back to `n` points by straight-line interpolation at the end.
            few = int(math.exp(float(rand(1)) * (math.log(loop.shape[1]) - math.log(96)) + math.log(96)))
            loop = self.at(loop, (torch.arange(few, device=device) / few)[None].expand(size, -1))
        edges = self.edges[index].float() / outline1d.QUANT                    # [B, G, E, 2]
        points, gaps_max, edge_points = loop.shape[1], edges.shape[1], edges.shape[2]
        slot = torch.arange(gaps_max, device=device)[None]

        # Which stretches are hidden: the drawing's own, or made-up ones.
        gaps = self.gaps[index]
        real = (gaps > 0) & (rand(size) < self.real_share)
        keep = (slot < gaps[:, None]) & (rand(size, gaps_max) < 0.85)
        keep[:, 0] |= ~keep.any(1)
        made = 1 + torch.multinomial(torch.tensor([0.7, 0.22, 0.08], device=device), size, replacement=True,
                                     generator=generator)
        made_on = slot < made[:, None]
        total = 0.08 + 0.52 * rand(size)
        share = (0.15 + rand(size, gaps_max)) * made_on
        share = share / share.sum(1, keepdim=True) * total[:, None]
        free = (0.15 + rand(size, gaps_max)) * made_on
        free = free / free.sum(1, keepdim=True) * (1 - total[:, None])
        run = share + free
        made_start = rand(size, 1) + run.cumsum(1) - run
        a = torch.where(real[:, None], self.intervals[index][..., 0], made_start) % 1.0
        length = torch.where(real[:, None], self.intervals[index][..., 1] - self.intervals[index][..., 0], share)
        active = torch.where(real[:, None], keep, made_on) & (length > 2.0 / points)
        use_edge = real[:, None] & self.has_edge[index] & active

        # One random view: mild turn and stretch, mirror (the loop is then walked backwards so
        # that it stays counter clockwise).
        centre = full_loop.mean(1, keepdim=True)
        angle = 0.06 * randn(size)
        stretch = torch.exp(0.06 * randn(size, 2))
        mirror = rand(size) < 0.5
        matrix = torch.stack([torch.stack([angle.cos(), -angle.sin()], 1), torch.stack([angle.sin(), angle.cos()], 1)], 1)
        matrix = matrix * stretch[:, :, None]
        matrix[:, :, 0] = torch.where(mirror[:, None], -matrix[:, :, 0], matrix[:, :, 0])
        loop = (loop - centre) @ matrix.transpose(1, 2)
        full_loop = (full_loop - centre) @ matrix.transpose(1, 2)
        full_loop = torch.where(mirror[:, None, None], full_loop.flip(1), full_loop)
        edges = (edges - centre[:, None]) @ matrix.transpose(1, 2)[:, None]
        loop = torch.where(mirror[:, None, None], loop.flip(1), loop)
        edges = torch.where(mirror[:, None, None, None], edges.flip(2), edges)
        a = torch.where(mirror[:, None], (1.0 - a - length) % 1.0, a)

        # Per point of the loop: is it hidden, by which stretch, and how far along it.
        fraction = (torch.arange(points, device=device) / points)[None, None]
        past = (fraction - a[:, :, None]) % 1.0                               # [B, G, P]
        inside = active[:, :, None] & (past < length[:, :, None])
        t_all = past / length.clamp_min(1e-6)[:, :, None]
        start, stop = self.at(loop, a), self.at(loop, a + length)             # the junctions [B, G, 2]
        line = start[:, :, None] + (stop - start)[:, :, None] * t_all[..., None]
        place = t_all.clamp(0, 1) * (edge_points - 1)
        low = place.floor().long().clamp(0, edge_points - 2)
        part = (place - low)[..., None]
        grab = lambda at_index: edges.gather(2, at_index[..., None].expand(-1, -1, -1, 2))
        stored = grab(low) * (1 - part) + grab(low + 1) * part
        stored = (stored + (start - edges[:, :, 0])[:, :, None] * (1 - t_all[..., None])
                  + (stop - edges[:, :, -1])[:, :, None] * t_all[..., None])
        across = torch.stack([-(stop - start)[..., 1], (stop - start)[..., 0]], -1)[:, :, None]
        bow = (0.25 * randn(size, gaps_max, 1) * 4 * t_all * (1 - t_all)
               + 0.06 * randn(size, gaps_max, 1) * torch.sin(2 * math.pi * t_all))
        edge = torch.where(use_edge[:, :, None, None], stored, line + bow[..., None] * across)
        hidden = inside.any(1)                                                # [B, P]
        which = inside.float().argmax(1)
        choose = lambda values: values.gather(1, which[:, None, :, None].expand(-1, 1, -1, 2))[:, 0]
        xy = torch.where(hidden[..., None], choose(edge), loop)
        chord = torch.where(hidden[..., None], choose(line), loop)
        t = torch.where(hidden, t_all.gather(1, which[:, None])[:, 0], torch.zeros_like(fraction[0]).expand(size, -1))

        # Resample the visible loop evenly along its length.
        step = (torch.roll(xy, -1, 1) - xy).norm(dim=2)
        # A gap is given a random share of the points, 0.7 to 2 times its length's share: the
        # true hidden length is unknown at use, so the count must not hint at it.
        wide = widths[0] + (widths[1] - widths[0]) * rand(size, 1)
        step = step * torch.where(hidden & torch.roll(hidden, -1, 1), wide, torch.ones_like(wide))
        along = torch.cat([torch.zeros(size, 1, device=device), step.cumsum(1)], 1)
        where = (torch.arange(n, device=device)[None] + rand(size, 1)) / n * along[:, -1:]
        low = (torch.searchsorted(along, where.contiguous(), right=True) - 1).clamp(0, points - 1)
        part = ((where - along.gather(1, low)) / step.gather(1, low).clamp_min(1e-9)).clamp(0, 1)
        high = (low + 1) % points

        def even(values):
            if values.dim() == 2:
                return values.gather(1, low) * (1 - part) + values.gather(1, high) * part
            pick = lambda at_index: values.gather(1, at_index[..., None].expand(-1, -1, 2))
            return pick(low) * (1 - part[..., None]) + pick(high) * part[..., None]

        flag = even(hidden.float()) > 0.5
        xy_n = even(xy)
        if disturb:
            # The visible edge as an imperfect trace would give it: a third of the views get a
            # slow wobble of up to about 1 % of the shape's size (a noisy picture), a third are
            # softened (a blurry one), a third stay clean. The truth is never disturbed.
            size_of = (xy_n.amax(1, keepdim=True) - xy_n.amin(1, keepdim=True)).amax(2, keepdim=True)
            kind = rand(size, 1, 1)
            wobble = self.ring_average(randn(size, n, 2), 17) * 4.0 * (0.012 * rand(size, 1, 1)) * size_of
            rough = torch.where(kind < 1 / 3, xy_n + wobble, xy_n)
            soft = torch.where(rand(size, 1, 1) < 0.5, self.ring_average(xy_n, 5), self.ring_average(xy_n, 13))
            changed = torch.where(kind > 2 / 3, soft, rough)
            xy_n = torch.where(flag[..., None], xy_n, changed)
        whole = full_loop.shape[1]
        full = full_loop.gather(1, ((torch.arange(whole, device=device)[None]
                                     + torch.randint(whole, (size, 1), device=device, generator=generator)) % whole)
                                [..., None].expand(-1, -1, 2))
        room = None
        seen = {}
        if self.pictures is not None:
            # The drawing's picture, and where each point of the view lies in it (-1..1). Only a
            # view of the drawing's own hidden stretches may look: under a made-up stretch the
            # picture shows the very outline that was removed.
            original = xy_n @ torch.linalg.inv(matrix.transpose(1, 2)) + centre
            seen = {"picture": self.pictures[self.drawing[index]], "where": original / (outline1d.FRAME / 2) - 1,
                    "real": real}
        if self.cover is not None:
            # The room under the cover, for the drawing's own stretches (a made-up stretch has no
            # cover). Points of the view go back to the drawing's frame, where the grid lies.
            low_w, high_w = stored_loop.amin(1, keepdim=True), stored_loop.amax(1, keepdim=True)
            window_centre, window_half = (low_w + high_w) / 2, (high_w - low_w).amax(2, keepdim=True).clamp_min(1e-3)
            back = torch.linalg.inv(matrix.transpose(1, 2))
            to_grid = lambda spots: (spots @ back + centre - window_centre) / window_half
            room = room_of(xy_n, flag & real[:, None], unpack_grids(self.cover[index]), to_grid)
        return {"index": index, "centre": centre, "matrix": matrix, **seen, **({} if room is None else {"room": room}),
                "xy": xy_n, "flag": flag.float(), "t": even(t) * flag,
                "chord": torch.where(flag[..., None], even(chord), xy_n),
                "truth": torch.where(flag[..., None], even(loop), xy_n), "full": full, "whole": even(loop)}


def area_terms(predicted, target, on):
    """Two losses that look at the shape drawn, not at which dot sits where.

    between   the area between the predicted and the true hidden outline: at every hidden dot,
              the part of its error that points ACROSS the true outline, times the spacing of the
              dots. Sliding a dot along the outline costs nothing; moving it off costs the area
              it opens up.
    enclosed  the difference of the two whole loops' enclosed areas (polygon area formula).
    Secondary to the dot-to-dot loss: by themselves errors on either side can cancel."""
    ahead = torch.roll(target, -1, 1) - torch.roll(target, 1, 1)
    spacing = ahead.norm(dim=2) / 2
    along = ahead / ahead.norm(dim=2, keepdim=True).clamp_min(1e-6)
    error = predicted - target
    sideways = (error[..., 0] * along[..., 1] - error[..., 1] * along[..., 0]).abs()
    between = (sideways * spacing * on).sum(1)

    def enclosed(loop):
        return 0.5 * (loop[..., 0] * torch.roll(loop[..., 1], -1, 1) - torch.roll(loop[..., 0], -1, 1) * loop[..., 1]).sum(1)

    return between.mean(), (enclosed(predicted) - enclosed(target)).abs().mean()


@torch.inference_mode()
def loop_overlap(first, second, grid=96, span=1.6, chunk=32):
    """Overlap (intersection over union) of two filled closed loops [B, N, 2], per sample: both
    are filled on a grid by the even-odd crossing rule. The same measure the raster completer
    and the pipeline are scored with."""
    axis = torch.linspace(-span, span, grid, device=first.device)
    py, px = torch.meshgrid(axis, axis, indexing="ij")
    px, py = px.reshape(1, -1, 1), py.reshape(1, -1, 1)

    def inside(loop):
        loop = loop[:, ::2].float()
        x0, y0 = loop[..., 0][:, None], loop[..., 1][:, None]
        x1, y1 = torch.roll(x0, -1, 2), torch.roll(y0, -1, 2)
        crosses = (y0 > py) != (y1 > py)
        at = (x1 - x0) * (py - y0) / torch.where(y1 == y0, torch.ones_like(y0), y1 - y0) + x0
        return (crosses & (px < at)).sum(2) % 2 == 1

    out = []
    for start in range(0, len(first), chunk):
        a, b = inside(first[start:start + chunk]), inside(second[start:start + chunk])
        out.append((a & b).sum(1) / (a | b).sum(1).clamp_min(1))
    return torch.cat(out)


@torch.inference_mode()
def held_out_score(student, teacher, held, distractors, device, chunk=1024, gap_input="line", redraw=None):
    student.eval()
    vectors_s, vectors_t, errors, guesses, shares, redrawn, overlaps = [], [], [], [], [], [], []
    for at in range(0, len(held["xy"]), chunk):
        part = {key: value[at:at + chunk] for key, value in held.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x, guess, target = features(part["xy"], part["flag"], part["t"], part["chord"], part["truth"], gap_input)
            vector, offset = student(x)
            full, _, _ = features(part["full"])
            vector_t, _ = teacher(full, infill=False)
        on = part["flag"] > 0.5
        predicted = guess + offset.float().transpose(1, 2)
        count = on.sum(1).clamp_min(1)
        errors.append(((predicted - target).norm(dim=2) * on).sum(1) / count)
        guesses.append(((guess - target).norm(dim=2) * on).sum(1) / count)
        overlaps.append(torch.stack([loop_overlap(predicted, target), loop_overlap(guess, target)], 1))
        if redraw is not None:
            redrawn.append(set_distance(redraw(vector), whole_shape(part["full"])))
        vectors_s.append(vector)
        vectors_t.append(vector_t)
        shares.append(part["hidden_share"])
    gallery = []
    for at in range(0, len(distractors), chunk):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            full, _, _ = features(distractors[at:at + chunk].to(device))
            gallery.append(teacher(full, infill=False)[0])
    vectors_s, vectors_t = torch.cat(vectors_s), torch.cat(vectors_t)
    everything = torch.cat([vectors_t, *gallery])
    def ranks(size):
        scores = fingerprint(vectors_s, size) @ fingerprint(everything, size).t()
        own = scores[torch.arange(len(vectors_s)), torch.arange(len(vectors_s))]
        return (scores > own[:, None]).sum(1)

    rank = ranks(None)
    errors, guesses, shares = torch.cat(errors), torch.cat(guesses), torch.cat(shares)
    out = {"held_out": len(vectors_s), "gallery": len(everything),
           "recall_at_1": float((rank < 1).float().mean()), "recall_at_10": float((rank < 10).float().mean()),
           "infill_error": float(errors.mean()), "straight_line_error": float(guesses.mean())}
    overlaps = torch.cat(overlaps)
    out["overlap_model"], out["overlap_straight_line"] = float(overlaps[:, 0].mean()), float(overlaps[:, 1].mean())
    if redrawn:
        out["redraw_error"] = float(torch.cat(redrawn).mean())
    for size in SIZES[:-1]:
        out[f"recall_at_1_first_{size}"] = float((ranks(size) < 1).float().mean())
    for name, low, high in (("under_20pct", 0.0, 0.2), ("20_to_40pct", 0.2, 0.4), ("over_40pct", 0.4, 1.1)):
        mask = (shares >= low) & (shares < high)
        if mask.any():
            out[f"recall_at_1_hidden_{name}"] = float((rank[mask] < 1).float().mean())
            out[f"infill_error_hidden_{name}"] = float(errors[mask].mean())
    student.train()
    return {key: (round(value, 4) if isinstance(value, float) else value) for key, value in out.items()}


KEYS = ("rings", "intervals", "edges", "has_edge", "gaps", "cover", "drawing", "pictures")


class Trainable(nn.Module):
    """What receives gradients: the network and the redraw head, behind one forward call (so
    that several GPUs can average their gradients)."""

    def __init__(self, student, redraw):
        super().__init__()
        self.student, self.redraw = student, redraw

    def forward(self, x):
        vector, offset = self.student(x)
        return vector, offset, self.redraw(vector)


def prepare(args):
    """Outline arrays of the training corpus and of the held-out drawings (CPU only).

    The corpus is read in slices of 20,000 drawings: each slice is turned into outlines and its
    text dropped before the next is read. Drawings pass the trainer's own leak guard (no
    validation or test drawing of the manifest, none of their families), and an SVG text longer
    than `--max_svg_kb` is skipped: a few very heavy files otherwise take gigabytes each to cut
    into shapes."""
    import hashlib

    import pyarrow.parquet as pq
    from lxml import etree

    from prepare_svgs import compute_family_id
    from train_full_corpus_ddp import _fast_svg_ok, load_leakage_guards

    started = time.perf_counter()
    builder = outline1d.Builder(processes=min(64, args.workers + 8))      # workers first, while this process is small
    blocked_hashes, blocked_families, manifest_train = load_leakage_guards(Path(args.manifest))
    limit = args.max_svg_kb * 1024
    seen, sources, heavy = set(), {}, 0

    def held_out(digest, family):
        return digest in blocked_hashes or digest[:16] in blocked_hashes or family in blocked_families

    waiting = []

    def take(svg, domain, flush=False):
        if svg is not None:
            waiting.append(svg)
            sources[domain] = sources.get(domain, 0) + 1
        if len(waiting) >= 20000 or (flush and waiting):
            builder.add(waiting)
            waiting.clear()

    for record in manifest_train:
        svg, digest = record.get("svg_text"), str(record.get("source_hash", ""))
        if not svg or record.get("is_peeled") or held_out(digest, str(record.get("family_id", ""))):
            continue
        if len(svg) > limit:
            heavy += 1
            continue
        seen.add(digest[:16])
        take(svg, record.get("domain", "?"))
    for domain in ("svg-stack", "svg-icons", "svg-emoji", "svg-diagrams"):
        file = Path(args.corpus) / f"{domain}.kept.parquet"
        if not file.is_file():
            continue
        taken = 0
        for rows in pq.ParquetFile(file).iter_batches(batch_size=1024, columns=["Filename", "Svg", "n_elements"]):
            for filename, svg, elements in zip(rows.column("Filename").to_pylist(), rows.column("Svg").to_pylist(),
                                               rows.column("n_elements").to_pylist()):
                if taken >= args.per_source:
                    break
                if (elements is not None and (elements < 2 or elements > 64)) or not _fast_svg_ok(svg):
                    continue
                if len(svg) > limit:
                    heavy += 1
                    continue
                digest = hashlib.sha256(svg.encode("utf-8")).hexdigest()
                if digest[:16] in seen:
                    continue
                try:
                    family = compute_family_id(svg, source_name=domain, filename=str(filename or "x.svg"))
                except (ValueError, TypeError, AttributeError, etree.XMLSyntaxError):
                    continue
                if held_out(digest, family):
                    continue
                seen.add(digest[:16])
                taken += 1
                take(svg, domain)
            if taken >= args.per_source:
                break
        print(f"[DATA] {domain}: {taken} drawings read, {len(builder.rings)} outlines so far, "
              f"{time.perf_counter() - started:.0f}s", flush=True)
    if getattr(args, "glyphs", ""):
        # Lettering: scenes of glyphs under covers and over each other, from the font collection
        # (`glyph_scenes.py`). They go through the same builder as any drawing.
        import glyph_scenes

        count = 0
        for svg in glyph_scenes.scenes(args.glyphs, per_font=args.glyph_scenes):
            take(svg, "glyphs")
            count += 1
        print(f"[DATA] glyphs: {count} scenes read, {len(builder.rings)} outlines so far, "
              f"{time.perf_counter() - started:.0f}s", flush=True)
    if getattr(args, "bands", 0):
        # Stacked construction as logos use it: strips, shadows, offset copies (`band_scenes.py`).
        import band_scenes

        for svg in band_scenes.scenes(args.bands):
            take(svg, "bands")
        print(f"[DATA] bands: {args.bands} scenes read, {len(builder.rings)} outlines so far, "
              f"{time.perf_counter() - started:.0f}s", flush=True)
    take(None, "", flush=True)
    drawings, usable = builder.drawings, builder.usable
    train = builder.finish()
    held_texts = []
    with open(args.manifest, encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                record = json.loads(line)
                if record.get("split") == "val" and not record.get("is_peeled") and record.get("svg_text"):
                    held_texts.append(record["svg_text"])
    held = outline1d.build_dataset(held_texts, processes=16)
    covered = float((train["gaps"] > 0).mean())
    print(f"[DATA] {drawings} drawings ({usable} gave outlines, {heavy} skipped as over {args.max_svg_kb} KB) -> "
          f"{len(train['rings'])} training outlines ({covered:.0%} with a real hidden stretch) from {sources}; "
          f"{len(held['rings'])} held-out outlines; ready in {time.perf_counter() - started:.0f}s", flush=True)
    return train, held, sources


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
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    load = lambda name: {key: np.load(f"{data_dir}/{name}_{key}.npy") for key in KEYS}
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)
    views = GpuViews(load("train"), device)
    if lead:
        held = load("held")
        fixed = torch.Generator(device=device).manual_seed(1)
        held_count = min(4096, len(held["rings"]))
        held_views = GpuViews(held, device).batch(
            held_count, fixed, index=torch.randperm(len(held["rings"]), device=device, generator=fixed)[:held_count],
            coarse=False, widths=(1.0, 1.0), disturb=False)
        held_views["hidden_share"] = held_views["flag"].mean(1)
        pick = torch.randperm(views.count, device=device, generator=fixed)[:20000]
        distractors = views.rings[pick].float() / outline1d.QUANT

    student = (OutlineNetT(layers=args.layers) if args.arch == "tfm" else OutlineNet(layers=args.layers)).to(device)
    redraw = Redraw().to(device)
    teacher = copy.deepcopy(student)
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        student.load_state_dict(saved["student"])
        teacher.load_state_dict(saved["teacher"])
        redraw.load_state_dict(saved["redraw"])
        if lead:
            print(f"[INIT] weights from {args.init} (step {saved.get('step')})", flush=True)
    teacher.requires_grad_(False)
    from torch.utils.flop_counter import FlopCounterMode

    probe = torch.randn(4, CHANNELS, outline1d.POINTS, device=device)
    with FlopCounterMode(display=False) as counter:
        student(probe)
    forward_flops = counter.get_total_flops() / 4
    with FlopCounterMode(display=False) as counter:
        teacher(probe, infill=False)
    step_flops = 3 * forward_flops + counter.get_total_flops() / 4      # forward + backward, and the target pass
    if lead:
        print(f"[MODEL] {sum(p.numel() for p in student.parameters()) / 1e6:.2f}M parameters; "
              f"{forward_flops / 1e9:.2f} GFLOP per outline forward, {step_flops / 1e9:.2f} per training step; "
              f"{world} GPU(s), batch {args.batch} each", flush=True)

    trainable = Trainable(student, redraw)
    optimizer = torch.optim.AdamW(trainable.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.95), fused=True)
    shared = trainable
    if world > 1:
        shared = torch.nn.parallel.DistributedDataParallel(trainable, device_ids=[rank])
    run_student = torch.compile(shared) if args.compile else shared
    run_teacher = torch.compile(teacher) if args.compile else teacher
    budget = args.minutes * 60
    begun = time.perf_counter()
    next_report = args.report_minutes * 60
    step, waited, losses = 0, 0.0, []
    best = -1.0
    clock = torch.zeros(2, device=device)                        # seconds on the lead's clock, stop flag

    def save(name, scores):
        temporary = out / (name + ".part")
        torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(), "redraw": redraw.state_dict(),
                    "step": step, "scores": scores, "sources": sources, "args": vars(args)}, temporary)
        temporary.replace(out / name)

    def report():
        nonlocal best
        elapsed = time.perf_counter() - begun
        scores = held_out_score(student, teacher, held_views, distractors, device, gap_input=args.gap_input,
                                redraw=redraw)
        rate = step * args.batch * world / max(elapsed, 1)
        mean = lambda k: round(float(np.mean([l[k] for l in losses[-100:]])), 5) if losses else None
        line = {"minutes": round(elapsed / 60, 1), "step": step, "outlines_seen": step * args.batch * world,
                "loss_infill": mean(0), "loss_retrieve": mean(1), "loss_redraw": mean(2), "loss_between": mean(3),
                "loss_enclosed": mean(4), **scores, "outlines_per_sec": round(rate),
                "tflops": round(rate * step_flops / 1e12, 1), "mfu": round(rate * step_flops / (PEAK_BF16 * world), 4),
                "building_views": round(waited / max(elapsed, 1), 3)}
        print("[VAL] " + json.dumps(line), flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        save("last.pt", line)
        if scores["recall_at_1"] > best:
            best = scores["recall_at_1"]
            save("best.pt", line)

    while True:
        if step % 50 == 0:
            # Every GPU reads the time from the lead, so all of them use one learning rate and
            # stop at the same step.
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
        t0 = time.perf_counter()
        batch = views.batch(args.batch, generator)
        if step % 50 == 0:                                       # time the view building now and then
            torch.cuda.synchronize()
            waited += (time.perf_counter() - t0) * 50
        share = min(1.0, seconds / budget)
        rate = args.lr * (min(1.0, (step + 1) / 500) * 0.5 * (1 + math.cos(math.pi * share)) + 0.005)
        for group in optimizer.param_groups:
            group["lr"] = rate
        momentum = 1 - 0.01 * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * share)))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x, guess, target = features(batch["xy"], batch["flag"], batch["t"], batch["chord"], batch["truth"],
                                        args.gap_input)
            vector, offset, drawn = run_student(x)
            with torch.no_grad():
                full, _, _ = features(batch["full"])
                vector_t, _ = run_teacher(full, infill=False)
        on = batch["flag"] > 0.5
        predicted = guess + offset.float().transpose(1, 2)
        infill = (F.smooth_l1_loss(predicted, target, beta=0.01, reduction="none").sum(2) * on).sum() / on.sum().clamp_min(1)
        between, enclosed = area_terms(predicted, target, on)
        redrawn = set_distance(drawn, whole_shape(batch["full"])).mean()
        same = torch.arange(len(vector), device=device)
        retrieve = sum(F.cross_entropy(fingerprint(vector, size) @ fingerprint(vector_t, size).t() / args.temperature, same)
                       for size in SIZES) / len(SIZES)
        loss = (args.infill_weight * infill + retrieve + args.redraw_weight * redrawn
                + args.area_weight * between + args.enclosed_weight * enclosed)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for slow, fast in zip(teacher.parameters(), student.parameters()):
                slow.lerp_(fast, 1 - momentum)
        step += 1
        if lead and step % 20 == 0:
            losses.append(tuple(float(v.detach()) for v in (infill, retrieve, redrawn, between, enclosed)))
        if lead and args.speed_only and step in (50, args.speed_only):
            torch.cuda.synchronize()
            if step == 50:
                mark = time.perf_counter()
            else:
                rate = (step - 50) * args.batch * world / (time.perf_counter() - mark)
                print(f"[SPEED] steady: {rate:.0f} outlines/s, {rate * step_flops / 1e12:.1f} TFLOPS, "
                      f"MFU {rate * step_flops / (PEAK_BF16 * world):.3f} (batch {args.batch} x {world} GPUs)", flush=True)
    if lead:
        report()
    if world > 1:
        dist.destroy_process_group()


def stage_data(args):
    """The outline arrays as files the GPU processes read: built from the corpus, or taken from
    `--data_dir` when a finished copy is there (and left there when it is given)."""
    kept = Path(args.data_dir) if args.data_dir else None
    if kept and (kept / "sources.json").is_file():
        print(f"[DATA] outlines reused from {kept}", flush=True)
        return kept, json.loads((kept / "sources.json").read_text(encoding="utf-8"))
    train, held, sources = prepare(args)
    data_dir = kept or Path(args.shm) / f"outline1d_{os.getpid()}"
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, arrays in (("train", train), ("held", held)):
        for key in KEYS:
            np.save(data_dir / f"{name}_{key}.npy", arrays[key])
    if kept:
        (kept / "sources.json").write_text(json.dumps(sources), encoding="utf-8")       # written last: marks it complete
    return data_dir, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--report_minutes", type=float, default=15)
    parser.add_argument("--per_source", type=int, default=60000)
    parser.add_argument("--max_svg_kb", type=int, default=150, help="SVG texts longer than this are skipped")
    parser.add_argument("--data_dir", default="", help="keep the outline arrays here and reuse them when present")
    parser.add_argument("--gpus", type=int, default=1, help="GPUs to train on (each takes its own batch)")
    parser.add_argument("--init", default="", help="continue from this checkpoint (weights only)")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=56)
    parser.add_argument("--infill_weight", type=float, default=20.0)
    parser.add_argument("--redraw_weight", type=float, default=10.0)
    parser.add_argument("--area_weight", type=float, default=10.0,
                        help="weight of the area between the predicted and the true hidden outline")
    parser.add_argument("--enclosed_weight", type=float, default=2.0,
                        help="weight of the difference in enclosed area of the two loops")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--arch", choices=("unet", "tfm"), default="tfm")
    parser.add_argument("--gap_input", choices=("line", "zeros"), default="line",
                        help="what a gap position carries: the straight-line guess, or nothing but the flag")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=29000 + os.getpid() % 2000)
    parser.add_argument("--shm", default="/dev/shm", help="where the outline arrays are put for the GPU processes")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--speed_only", type=int, default=0, help="time this many steps and stop")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    data_dir, sources = stage_data(args)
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
