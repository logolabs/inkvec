"""A library of finished outlines that the completer reads while it redraws a hidden stretch.

For a half-hidden outline the ten most similar library outlines are looked up by fingerprint
(the masked-view embedder of `train_outline1d.py`: the student reads the half-hidden outline,
the teacher has fingerprinted every library outline whole), near-duplicates among them are
dropped, and each of the ten is laid onto the outline's visible edge. What a candidate then
says about the hidden stretch is handed to the completer as extra input per outline point:

    per candidate (4 numbers a point, 40 in all for ten candidates)
      dx, dy   where the candidate's outline runs, minus the straight-line guess; on the
               shape's own edge this is how far the candidate lies from the edge there
      sim      the fingerprint similarity of this candidate (the same at every point)
      miss     how badly the candidate fits the visible edge after it was laid on

The completer is not told to copy anything. It sees ten proposals with their credentials and
learns when to follow one, blend several, or ignore them (retrieval-augmented generation in
the sense of Lewis et al. 2020, with the retrieved items aligned first because an outline, unlike
text, means nothing until it is in the right place).

Laying on: the candidate starts in its own box frame and is moved, turned and scaled onto the
visible points by a few rounds of iterative closest point (Besl and McKay 1992) with a weighted
similarity fit (Umeyama 1991); only the query's visible points pull, so a candidate that is whole
can sit on a query that is half hidden. The hidden stretch is then read off the candidate
between the two places where the query's junctions landed on it, walking the same way round
(all outlines are stored counter clockwise).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import outline1d
import train_outline1d as T

SHOWN = 10                    # candidates the completer sees
CHANNELS = 4 * SHOWN
COARSE = 256                  # points per outline at which candidates are laid on (every fourth of 1,024)


class Library:
    def __init__(self, rings, embedder, device, size=500000, seed=0):
        """`rings`: int16 [M, 1024, 2] on the device (the training outlines, QUANT units).
        `embedder`: checkpoint of `train_outline1d.py` (student and teacher)."""
        saved = torch.load(embedder, map_location="cpu", weights_only=False)
        layers = saved["args"].get("layers", 6)
        self.student = T.OutlineNetT(layers=layers).to(device).eval().requires_grad_(False)
        self.teacher = T.OutlineNetT(layers=layers).to(device).eval().requires_grad_(False)
        self.student.load_state_dict(saved["student"])
        self.teacher.load_state_dict(saved["teacher"])
        self.rings, self.device = rings, device
        picker = torch.Generator().manual_seed(seed)            # the same library on every GPU
        count = min(size, len(rings))
        self.ids = torch.randperm(len(rings), generator=picker)[:count].sort().values.to(device)
        prints = []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for at in range(0, count, 8192):
                x, _, _ = T.features(rings[self.ids[at:at + 8192]].float() / outline1d.QUANT)
                prints.append(T.fingerprint(self.teacher(x, infill=False)[0]).half())
        self.prints = torch.cat(prints)                          # [count, 256]

    @torch.no_grad()
    def look_up(self, batch, own=None, fetch=50, alike=0.97, generator=None, training=False):
        """Indices into `rings` [B, SHOWN] and similarities [B, SHOWN] of the candidates shown.
        `own`: each query's own outline index, never offered back. In training the first few
        candidates are sometimes skipped, so that the completer also learns to work from
        candidates that are only roughly right."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x, _, _ = T.features(batch["xy"], batch["flag"], batch["t"], batch["chord"])
            asked = T.fingerprint(self.student(x)[0]).half()
        scores = asked @ self.prints.t()                         # [B, count]
        if own is not None:
            at = torch.searchsorted(self.ids, own).clamp(max=len(self.ids) - 1)
            mine = self.ids[at] == own
            scores[torch.arange(len(own), device=self.device)[mine], at[mine]] = -1.0
        best, where = scores.topk(fetch, dim=1)
        near = self.prints[where].float()                        # [B, fetch, 256]
        among = near @ near.transpose(1, 2)                      # [B, fetch, fetch]
        keep = torch.ones_like(best, dtype=torch.bool)
        for j in range(1, fetch):                                # a candidate too like a kept, better one is dropped
            keep[:, j] = (among[:, j, :j] * keep[:, :j]).amax(1) < alike
        rank = torch.argsort((~keep).float() * 1e3 + torch.arange(fetch, device=self.device)[None], dim=1)
        skip = torch.zeros(len(best), dtype=torch.long, device=self.device)
        if training:
            skip = torch.multinomial(torch.tensor([0.55, 0.2, 0.15, 0.1], device=self.device), len(best), replacement=True,
                                     generator=generator)
        take = rank.gather(1, skip[:, None] + torch.arange(SHOWN, device=self.device)[None])
        return self.ids[where.gather(1, take)], best.gather(1, take).float()

    @torch.no_grad()
    def read(self, batch, own=None, generator=None, training=False, blank=0.0):
        """Candidate channels [B, CHANNELS, N] for a batch of views (`xy`, `flag`, `t`, `chord`).
        `blank`: share of views shown no candidates at all (training)."""
        chosen, alike = self.look_up(batch, own, generator=generator, training=training)
        out = laid_on(batch, self.rings[chosen].float() / outline1d.QUANT, alike)
        if blank > 0:
            shown = torch.rand(len(out), device=self.device, generator=generator) >= blank
            out = out * shown[:, None, None]
        return out


def prev_next(visible):
    """For every point of closed loops [B, K]: the index of the nearest visible point going
    backwards (itself if visible) and going forwards."""
    count = visible.shape[1]
    index = torch.arange(count, device=visible.device)[None].expand_as(visible)
    marked = torch.where(visible, index, torch.full_like(index, -count))
    before = torch.cat([marked - count, marked], 1).cummax(1).values[:, count:] % count
    flipped = torch.where(visible, index, torch.full_like(index, 2 * count)).flip(1)
    after = torch.cat([flipped + count, flipped], 1).cummin(1).values[:, count:].flip(1) % count
    return before, after


def similarity_fit(source, target, weight):
    """Scale s, rotation R [.., 2, 2] and shift so that s * source @ R + shift ~ target, by
    weighted least squares (Umeyama 1991); source, target [P, K, 2], weight [P, K]."""
    total = weight.sum(1, keepdim=True).clamp_min(1e-6)
    mean_s = (source * weight[..., None]).sum(1, keepdim=True) / total[..., None]
    mean_t = (target * weight[..., None]).sum(1, keepdim=True) / total[..., None]
    a, b = (source - mean_s) * weight[..., None], target - mean_t
    cross = a.transpose(1, 2) @ b                                 # [P, 2, 2]
    u, sizes, vh = torch.linalg.svd(cross)
    sign = torch.sign(torch.linalg.det(u @ vh))
    fix = torch.stack([torch.ones_like(sign), sign], 1)
    turn = (u * fix[:, None]) @ vh
    spread = (a * (source - mean_s)).sum((1, 2)).clamp_min(1e-9)
    scale = ((sizes * fix).sum(1) / spread).clamp(0.4, 2.5)
    return scale, turn, mean_s, mean_t


def laid_on(batch, rings, alike, rounds=12):
    """Candidate channels from candidate outlines `rings` [B, S, 1024, 2] (any frame) and their
    similarities [B, S]."""
    xy, flag, t, chord = batch["xy"], batch["flag"], batch["t"], batch["chord"]
    count, points = xy.shape[:2]
    shown = rings.shape[1]
    step = points // COARSE
    low, high = xy.amin(1, keepdim=True), xy.amax(1, keepdim=True)
    centre, scale = (low + high) / 2, ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
    q = ((xy - centre) / scale)[:, ::step]                        # the query, coarse, in the completer's frame
    hidden = flag[:, ::step] > 0.5
    guess = torch.where(hidden[..., None], ((chord - centre) / scale)[:, ::step], q)
    along = t[:, ::step] * hidden

    c = rings[:, :, ::step]                                       # [B, S, K, 2]
    c_low, c_high = c.amin(2, keepdim=True), c.amax(2, keepdim=True)
    c = (c - (c_low + c_high) / 2) / ((c_high - c_low).amax(3, keepdim=True) / 2).clamp_min(1e-3)
    c = c.reshape(count * shown, COARSE, 2)
    target = q.repeat_interleave(shown, 0)
    weight = (~hidden).float().repeat_interleave(shown, 0)
    nearest = None
    for _ in range(rounds):                                       # closest point, then the best similarity move
        nearest = torch.cdist(target, c).argmin(2)                # [P, K]: for each query point, a candidate point
        matched = c.gather(1, nearest[..., None].expand(-1, -1, 2))
        size, turn, mean_s, mean_t = similarity_fit(matched, target, weight)
        c = size[:, None, None] * ((c - mean_s) @ turn) + mean_t
    apart = torch.cdist(target, c)
    gap, nearest = apart.min(2)
    miss = ((gap * weight).sum(1) / weight.sum(1).clamp_min(1)).reshape(count, shown)

    before, after = prev_next(~hidden)                            # the junctions either side of each hidden point
    before, after = before.repeat_interleave(shown, 0), after.repeat_interleave(shown, 0)
    start, stop = nearest.gather(1, before), nearest.gather(1, after)
    span = (stop - start) % COARSE
    span = torch.where(span > 0.75 * COARSE, span - COARSE, span).float()
    place = (start.float() + along.repeat_interleave(shown, 0) * span) % COARSE
    low_at = place.floor().long() % COARSE
    part = (place - place.floor())[..., None]
    grab = lambda at: c.gather(1, at[..., None].expand(-1, -1, 2))
    proposal = grab(low_at) * (1 - part) + grab((low_at + 1) % COARSE) * part
    offset = (proposal - guess.repeat_interleave(shown, 0)).reshape(count, shown, COARSE, 2)

    fine = F.interpolate(torch.cat([offset, offset[:, :, :1]], 2).permute(0, 1, 3, 2).reshape(count, shown * 2, COARSE + 1),
                         size=points + 1, mode="linear", align_corners=True)[..., :points].reshape(count, shown, 2, points)
    tags = torch.stack([alike, miss.clamp(max=1.0)], 2)[..., None].expand(-1, -1, -1, points)   # [B, S, 2, N]
    return torch.cat([fine, tags], 2).reshape(count, shown * 4, points).contiguous()


def self_test():
    """A circle of which the right third is hidden, with the same circle (shifted, larger) as a
    candidate: the proposal must put the hidden points back on the circle."""
    angles = torch.arange(1024) / 1024 * 2 * math.pi
    circle = torch.stack([angles.cos(), angles.sin()], 1)[None] * 50 + 100
    flag = ((angles < 1.0) | (angles > 2 * math.pi - 1.0)).float()[None]
    a, b = circle[0, 163], circle[0, 1024 - 163]
    turn = torch.where(angles < math.pi, angles + 2 * math.pi, angles)          # the gap runs from -1 rad to +1 rad
    t = ((turn - (2 * math.pi - 1.0)) / 2.0).clamp(0, 1)[None] * flag
    chord = torch.where(flag[0, :, None] > 0.5, b + (a - b) * t[0, :, None], circle[0])[None]
    xy = chord.clone()                                                          # the cover's edge is the straight cut here
    batch = {"xy": xy, "flag": flag, "t": t, "chord": chord}
    candidate = (circle * 1.7 + 300)[:, None]
    out = laid_on(batch, candidate.roll(100, 2), torch.ones(1, 1))
    low, high = xy.amin(1, keepdim=True), xy.amax(1, keepdim=True)
    centre, scale = (low + high) / 2, (high - low).amax(2, keepdim=True) / 2
    back = (chord - centre) / scale + out[:, :2].transpose(1, 2)
    radius = ((back * scale + centre - 100).norm(dim=2) / 50)[flag > 0.5]
    print(f"hidden points after reading the candidate: radius {float(radius.mean()):.3f} of the true circle "
          f"(spread {float(radius.std()):.3f}); straight line alone {float((((chord - 100).norm(dim=2)) / 50)[flag > 0.5].mean()):.3f}; "
          f"fit miss {float(out[0, 3, 0]):.4f}")


if __name__ == "__main__":
    self_test()
