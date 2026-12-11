"""The completer reads the other shapes of the drawing while it redraws a hidden stretch.

A hidden stretch is hidden BY something and lies NEXT TO something: the cover, and the shapes
around it (the next band of a stack, the next letter of a word). Their visible outlines, in the
same coordinates as the shape being completed, and whether each lies above or below it, are
given to the completer as a set of extra positions its middle layers attend to (cross
attention, Vaswani et al. 2017; the set-of-context-tokens reading of Perceiver, Jaegle et al.
2021 - from memory, not re-checked).

What a neighbour is, exactly as it would be at use: its VISIBLE outline (its own hidden
stretches follow the cover's edge, as a tracer would return them), 64 points, and one bit,
above or below, which in training is the paint order with a few bits flipped, because at use
it is a guess of the order model.

    per neighbour point: x, y in the completer's frame (the visible box of the shape being
    completed is -1..1), above (+1) or below (-1), and 1 for "this neighbour is there"

Eight neighbours, the nearest by box distance, from a window of the paint order round the
shape. They travel with the ordinary input as two extra channels (8 x 64 x 4 numbers = 2 x
1,024), placed just before the three flow channels, so nothing else in the trainer changes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

import outline1d
import train_outline_flow as FL

NEAR = 8                      # neighbours read
DOTS = 64                     # points per neighbour
EXTRA = 2                     # input channels the neighbours travel in
WINDOW = 32                   # shapes of the paint order looked at round the shape


def pack(points, above, valid):
    """[B, NEAR, DOTS, 2], [B, NEAR], [B, NEAR] -> [B, EXTRA, 1024]."""
    count = len(points)
    tags = torch.stack([above, torch.ones_like(above)], 2)[:, :, None].expand(-1, -1, DOTS, -1)
    out = torch.cat([points.clamp(-4, 4), tags], 3) * valid[:, :, None, None]
    return out.reshape(count, EXTRA, outline1d.POINTS)


def framed(xy, points):
    """Neighbour points (the frame of `xy`) in the completer's frame: the box of `xy` is -1..1."""
    low, high = xy.amin(1, keepdim=True), xy.amax(1, keepdim=True)
    centre, scale = (low + high) / 2, ((high - low).amax(2, keepdim=True) / 2).clamp_min(1e-3)
    return (points - centre[:, None]) / scale[:, None]


class Scene:
    """Every outline's visible form at 64 points, and who its neighbours are."""

    @torch.no_grad()
    def __init__(self, views):
        self.views, device = views, views.device
        drawing = views.drawing
        assert bool((drawing[1:] >= drawing[:-1]).all()), "outlines of a drawing must lie together"
        self.first = torch.searchsorted(drawing, drawing, right=False)
        self.last = torch.searchsorted(drawing, drawing, right=True) - 1
        seen = [self.visible(torch.arange(at, min(at + 8192, views.count), device=device)) for at in range(0, views.count, 8192)]
        seen = torch.cat(seen)
        self.box = torch.cat([seen.amin(1), seen.amax(1)], 1)                           # [M, 4]
        self.seen = (seen * outline1d.QUANT).round().clamp(-32768, 32767).short()       # [M, DOTS, 2]

    def visible(self, index):
        """The outline as it is seen: its own hidden stretches follow the cover's edge."""
        views, device = self.views, self.views.device
        loop = views.rings[index].float() / outline1d.QUANT
        edges = views.edges[index].float() / outline1d.QUANT
        count, points, gaps_max, edge_points = loop.shape[0], loop.shape[1], edges.shape[1], edges.shape[2]
        a = views.intervals[index][..., 0] % 1.0
        length = views.intervals[index][..., 1] - views.intervals[index][..., 0]
        active = (torch.arange(gaps_max, device=device)[None] < views.gaps[index][:, None]) & (length > 2.0 / points)
        use_edge = views.has_edge[index] & active
        fraction = (torch.arange(points, device=device) / points)[None, None]
        past = (fraction - a[:, :, None]) % 1.0
        inside = active[:, :, None] & (past < length[:, :, None])
        t_all = past / length.clamp_min(1e-6)[:, :, None]
        start, stop = views.at(loop, a), views.at(loop, a + length)
        line = start[:, :, None] + (stop - start)[:, :, None] * t_all[..., None]
        place = t_all.clamp(0, 1) * (edge_points - 1)
        low = place.floor().long().clamp(0, edge_points - 2)
        part = (place - low)[..., None]
        grab = lambda at_index: edges.gather(2, at_index[..., None].expand(-1, -1, -1, 2))
        stored = grab(low) * (1 - part) + grab(low + 1) * part
        stored = (stored + (start - edges[:, :, 0])[:, :, None] * (1 - t_all[..., None])
                  + (stop - edges[:, :, -1])[:, :, None] * t_all[..., None])
        edge = torch.where(use_edge[:, :, None, None], stored, line)
        hidden = inside.any(1)
        which = inside.float().argmax(1)
        xy = torch.where(hidden[..., None], edge.gather(1, which[:, None, :, None].expand(-1, 1, -1, 2))[:, 0], loop)
        return even(xy, DOTS)

    @torch.no_grad()
    def read(self, batch, generator=None, training=False, flip=0.07, blank=0.1):
        """Neighbour channels [B, EXTRA, 1024] for a batch of views of these outlines."""
        views, device = self.views, self.views.device
        index = batch["index"]
        count = len(index)
        first, last = self.first[index], self.last[index]
        low = torch.minimum(index - WINDOW // 2, last - WINDOW + 1)
        low = torch.maximum(low, first)
        others = low[:, None] + torch.arange(WINDOW, device=device)[None]
        there = (others <= last[:, None]) & (others != index[:, None])
        others = others.clamp(max=views.count - 1)
        mine, theirs = self.box[index][:, None], self.box[others]                      # [B, 1, 4], [B, W, 4]
        apart = torch.maximum(mine[..., :2] - theirs[..., 2:], theirs[..., :2] - mine[..., 2:]).clamp_min(0).norm(dim=2)
        size = (mine[..., 2:] - mine[..., :2]).amax(2)
        there &= apart < 0.5 * size                                                    # a far shape says nothing
        nearest = (apart + (~there) * 1e6).topk(NEAR, dim=1, largest=False).indices
        chosen, valid = others.gather(1, nearest), there.gather(1, nearest)
        points = self.seen[chosen].float() / outline1d.QUANT                           # the drawing's frame
        points = (points - batch["centre"][:, None]) @ batch["matrix"].transpose(1, 2)[:, None]   # the view's frame
        above = (chosen > index[:, None]).float() * 2 - 1                              # painted later = above
        if training:
            rand = lambda *shape: torch.rand(*shape, device=device, generator=generator)
            above = torch.where(rand(count, NEAR) < flip, -above, above)               # the order is a guess at use
            valid = valid & (rand(count, NEAR) > 0.1) & (rand(count, 1) > blank)
        return pack(framed(batch["xy"], points), above, valid.float())

    def coverage(self, batch):
        """Share of views with a neighbour at all, and with one above (for the log)."""
        got = self.read(batch).reshape(len(batch["index"]), NEAR, DOTS, 4)[:, :, 0]
        return float((got[..., 3] > 0).any(1).float().mean()), float(((got[..., 3] > 0) & (got[..., 2] > 0)).any(1).float().mean())


def even(xy, n):
    """Closed loops [B, P, 2] resampled to n points evenly along their length."""
    step = (torch.roll(xy, -1, 1) - xy).norm(dim=2)
    along = torch.cat([torch.zeros(len(xy), 1, device=xy.device), step.cumsum(1)], 1)
    where = torch.arange(n, device=xy.device)[None] / n * along[:, -1:]
    points = xy.shape[1]
    low = (torch.searchsorted(along, where.contiguous(), right=True) - 1).clamp(0, points - 1)
    part = ((where - along.gather(1, low)) / step.gather(1, low).clamp_min(1e-9)).clamp(0, 1)[..., None]
    pick = lambda at: xy.gather(1, at[..., None].expand(-1, -1, 2))
    return pick(low) * (1 - part) + pick((low + 1) % points) * part


class Cross(torch.nn.Module):
    """The ring's positions [B, L, W] look at the neighbours' positions [B, C, W]."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm, self.q, self.kv, self.out = torch.nn.LayerNorm(width), torch.nn.Linear(width, width), torch.nn.Linear(width, 2 * width), torch.nn.Linear(width, width)
        torch.nn.init.zeros_(self.out.weight)                  # starts as the completer without neighbours
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, y, context, mask):
        batch, length, width = y.shape
        split = lambda v: v.view(batch, -1, self.heads, width // self.heads).transpose(1, 2)
        k, v = self.kv(context).chunk(2, dim=2)
        got = F.scaled_dot_product_attention(split(self.q(self.norm(y))), split(k), split(v), attn_mask=mask)
        return y + self.out(got.transpose(1, 2).reshape(batch, length, width))


class SceneNet(FL.FlowNet):
    """`FlowNet` whose middle layers also read the neighbours."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        middle = self.merge.out_features
        self.group = 4                                         # neighbour points per position
        self.near = torch.nn.Sequential(torch.nn.Linear(4 * self.group, middle), torch.nn.GELU(), torch.nn.Linear(middle, middle))
        self.slot = torch.nn.Parameter(torch.zeros(1, 1, DOTS // self.group, middle))
        self.nothing = torch.nn.Parameter(torch.zeros(1, 1, middle))
        self.cross = torch.nn.ModuleList([Cross(middle, self.heads) for _ in self.middle])
        torch.nn.init.normal_(self.slot, std=0.02)

    def context(self, packed):
        batch = len(packed)
        dots = packed.reshape(batch, NEAR, DOTS // self.group, self.group * 4)
        valid = dots[:, :, :, 3] > 0.5                                                  # [B, NEAR, positions]
        tokens = (self.near(dots) + self.slot.to(dots.dtype)).reshape(batch, -1, self.slot.shape[-1])
        tokens = torch.cat([self.nothing.to(dots.dtype).expand(batch, -1, -1), tokens], 1)
        mask = torch.cat([torch.ones(batch, 1, dtype=torch.bool, device=packed.device), valid.reshape(batch, -1)], 1)
        return tokens, mask[:, None, None]

    def forward(self, x, picture=None, where=None, on=None, infill=True):
        import math

        packed, x = x[:, -3 - EXTRA:-3], torch.cat([x[:, :-3 - EXTRA], x[:, -3:]], dim=1)
        batch, _, points = x.shape
        moment = x[:, -1, 0].float()
        rates = torch.exp(-math.log(1000.0) * torch.arange(64, device=x.device) / 64)
        angle = moment[:, None] * 1000.0 * rates[None]
        code = self.time(torch.cat([angle.sin(), angle.cos()], dim=1).to(x.dtype))
        context, mask = self.context(packed)
        y = self.stem(x.transpose(1, 2).reshape(batch, points // self.patch, -1)) + self.time_outer(code)[:, None]
        outer = self.turn(y.shape[1], y.shape[2], x.device)
        for layer in self.down_layers:
            y = layer(y, outer)
        skip = y
        y = self.merge(y.reshape(batch, y.shape[1] // self.patch, -1)) + self.time_middle(code)[:, None]
        inner = self.turn(y.shape[1], y.shape[2], x.device)
        for layer, cross in zip(self.middle, self.cross):
            y = cross(layer(y, inner), context, mask)
        y = self.join(torch.cat([self.split(y).reshape(batch, skip.shape[1], -1), skip], dim=2)) + self.time_up(code)[:, None]
        for layer in self.up_layers:
            y = layer(y, outer)
        return None, self.head(y).reshape(batch, points, 2).transpose(1, 2)
