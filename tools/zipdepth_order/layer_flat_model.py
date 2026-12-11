"""A flat transformer for the layer graph: one sequence of region, boundary and outline tokens.

`layer_graph_model.LayerGraphTransformer` encodes every outline on its own (1,024 samples, nine
layers) and squeezes it into one vector before regions can compare notes. Nearly all of its
arithmetic goes there, on work a GPU does badly: many small, memory-bound operations that do
not compile. This model answers the same two questions (which regions are one object, and
which side of each shared boundary is in front) with one plain transformer over three kinds of
token:

    region tokens     one per traced region: fill, size, shape facts
    span tokens       one per shared boundary: the junction features of `prepare_layer_graphs`
    piece tokens      short pieces of every boundary, 8 points each, in page coordinates

The graph is not thrown away: who touches whom, which piece lies on which boundary and which
boundaries meet at a junction are handed to the attention as learned biases, one per kind of
link (structure as attention bias, as in Graphormer: Ying et al., "Do Transformers Really
Perform Badly for Graph Representation?", NeurIPS 2021; edges as tokens of their own, as in
TokenGT: Kim et al., "Pure Transformers are Powerful Graph Learners", NeurIPS 2022). Pieces of
different regions attend to each other directly, so "this outline runs on behind that shape"
is something the model can see, where the pooled design could not.

Coordinates enter through Fourier features (Tancik et al., "Fourier Features Let Networks
Learn High Frequency Functions in Low Dimensional Domains", NeurIPS 2020), capped at a period
of 12 px on a 384 px page: junctions sit 0.2 px apart between an SVG graph and Inkvec's, and
2 px at the 95th percentile, so finer bands would carry phase noise. Fine shape is carried by
each piece's own points relative to its centre.

Everything is dense and of fixed shape once padded, so it compiles.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from layer_graph_model import (
    FILL_SIMILARITY_SCALE, PAIR_FEATURES, REGION_FEATURES, SPAN_FEATURES, SPAN_POINTS,
    gather_nodes, pair_features, span_reversal,
)

PIECE_POINTS = 8
PIECE_SCALE = 14 / 384        # a piece's length as a share of the page: scales its own points
FOURIER_BANDS = 6             # 1, 2, ... 32 cycles per page
POINT_CODE = 4 * FOURIER_BANDS
# Kinds of link between two tokens; each has one learned attention offset per head.
(NONE, REGIONS_TOUCH, SPAN_LEFT, SPAN_RIGHT, LEFT_OF_SPAN, RIGHT_OF_SPAN, PIECE_OF_SPAN,
 SPAN_HAS_PIECE, PIECE_BESIDE, BESIDE_PIECE, PIECE_NEXT, PIECE_SAME_SPAN, PIECES_MEET,
 SPAN_TWIN, MEETS_AT_START, MEETS_AT_END, SELF) = range(17)
LINKS = 17
FLAT_PRESETS = {
    "pilot": dict(width=128, heads=4, layers=6),
    "medium": dict(width=384, heads=8, layers=8),
    "large": dict(width=512, heads=8, layers=12),
}


def fourier(xy):
    """Sines and cosines of page coordinates at FOURIER_BANDS octaves: [..., 2] -> [..., 24]."""
    bands = 2 * math.pi * 2 ** torch.arange(FOURIER_BANDS, device=xy.device, dtype=xy.dtype)
    phase = xy[..., None] * bands
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)


def reverse_spans(batch, pick):
    """The same drawing with the picked spans walked the other way.

    Which way a boundary is walked is a convention (the region with the smaller number on the
    left), and regions are numbered differently in an SVG graph and in an Inkvec graph. Walking
    a span the other way swaps its two sides, turns its points and pieces round, and turns
    "left in front" into "right in front". The flat model's answer does not depend on it (see
    `FlatLayerTransformer.forward`); this function is how the tests check that.
    `pick` is [batch, spans], true where a span is reversed.
    """
    out = dict(batch)
    order = torch.as_tensor(span_reversal(), device=pick.device)
    out["span"] = torch.where(pick[..., None], batch["span"].index_select(-1, order), batch["span"])
    for a, b in (("span_left", "span_right"), ("span_start", "span_end")):
        out[a] = torch.where(pick, batch[b], batch[a])
        out[b] = torch.where(pick, batch[a], batch[b])
    turned = pick.gather(1, batch["piece_span"]) & batch["piece_valid"]
    out["piece"] = torch.where(turned[..., None, None], batch["piece"].flip(2), batch["piece"])
    out["piece_k"] = torch.where(turned, batch["piece_n"] - 1 - batch["piece_k"], batch["piece_k"])
    if "radio_span" in batch:
        out["radio_span"] = torch.where(pick[..., None, None], batch["radio_span"].flip(-2),
                                        batch["radio_span"])
    if "span_class" in batch:
        label = batch["span_class"]
        out["span_class"] = torch.where(pick & (label == 0), torch.ones_like(label),
                                        torch.where(pick & (label == 1), torch.zeros_like(label), label))
    return out


def common_cover(relation, left, right, valid, length, regions):
    """For every pair of regions, how sure the span answers are that one neighbour lies in
    front of both: [batch, regions, regions], 0 to 1.

    Most objects that show as several regions are one shape seen through the gaps of a shape
    in front of it. With the true span answers, "same fill and a common neighbour in front of
    both" finds 73 % of same-object pairs on real drawings (42 % of what it finds is right;
    same fill alone: 6 %). So the grouping is told what the span answers say. The chance that
    c is in front of x is the length-weighted mean over the spans between them; the result
    for a pair is the sum over c of the two chances, capped at one.
    """
    count = relation.shape[0]
    weight = (valid * length).to(relation.dtype)
    chance = relation.softmax(dim=-1) * weight[..., None]
    front = relation.new_zeros(count, regions * regions)
    total = relation.new_zeros(count, regions * regions)
    for one, other, column in ((left, right, 0), (right, left, 1)):
        front.scatter_add_(1, one * regions + other, chance[..., column])
        total.scatter_add_(1, one * regions + other, weight)
    front = (front / total.clamp_min(1e-9)).view(count, regions, regions)    # front[c, x]
    return (front.transpose(1, 2) @ front).clamp(max=1)


class Block(nn.Module):
    """A pre-norm transformer block whose attention takes an additive bias per head."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GELU(approximate="tanh"), nn.Linear(4 * width, width))

    def forward(self, x, bias):
        batch, length, width = x.shape
        q, k, v = (self.qkv(self.norm(x)).view(batch, length, 3, self.heads, -1)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + self.project(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff(x)


class MaskedSilhouettePairs(nn.Module):
    """Compare two silhouettes using only the RADIO patches selected by each mask."""

    def __init__(self, radio_dim, width, pair_width, embedding):
        super().__init__()
        self.patch_in = nn.Sequential(nn.LayerNorm(radio_dim), nn.Linear(radio_dim, pair_width))
        self.position_in = nn.Linear(POINT_CODE, pair_width, bias=False)
        self.queries = nn.Parameter(torch.randn(4, pair_width) * 0.02)
        self.region = nn.Linear(4 * pair_width, width)
        self.descriptor = nn.Sequential(nn.LayerNorm(4 * pair_width),
                                        nn.Linear(4 * pair_width, embedding))
        self.compare = nn.Sequential(nn.Linear(2 * embedding, pair_width),
                                     nn.GELU(approximate="tanh"), nn.Linear(pair_width, 1))

    def forward(self, patches, coverage):
        side = math.isqrt(patches.shape[1])
        if side * side != patches.shape[1]:
            raise ValueError("Masked RADIO tokens require the square image patch grid")
        axis = (torch.arange(side, device=patches.device, dtype=torch.float32) + 0.5) / side
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        positions = fourier(torch.stack((x, y), dim=-1).flatten(0, 1))
        values = self.patch_in(patches.float()) + self.position_in(positions)
        scores = (values @ self.queries.T).transpose(1, 2).float()
        valid = coverage[:, :, None, :] > 0
        logits = scores[:, None] + coverage.float().clamp_min(1e-6).log()[:, :, None]
        weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(dim=-1) * valid
        pooled = (weights.flatten(1, 2).to(values.dtype) @ values).unflatten(1, (coverage.shape[1], 4))
        pooled = pooled.flatten(-2)
        short = self.descriptor(pooled)
        a, b = short[:, :, None], short[:, None, :]
        grouping = self.compare(torch.cat((a * b, (a - b).abs()), dim=-1)).squeeze(-1)
        return self.region(pooled), grouping.float(), F.normalize(short.float(), dim=-1)


class FlatLayerTransformer(nn.Module):
    def __init__(self, width=128, heads=4, layers=6, embedding=32, pair_width=64, cover_fact=False,
                 pieces=True, radio_dim=0):
        super().__init__()
        if width % heads:
            raise ValueError("The width must divide by the number of heads")
        # Without pieces the model reads regions and spans only: the test of what the outline
        # tokens add, at a fifth of the tokens.
        self.pieces = pieces
        # Tell the grouping what the span answers say about a common shape in front
        # (`common_cover`). Off for checkpoints trained before it existed.
        self.cover_fact = cover_fact

        def entry(size):
            return nn.Sequential(nn.Linear(size, width), nn.GELU(approximate="tanh"),
                                 nn.Linear(width, width))

        self.region_in = entry(REGION_FEATURES + 3 * POINT_CODE)
        self.span_in = entry(SPAN_FEATURES + 3 * POINT_CODE)
        if radio_dim:
            self.radio_pairs = MaskedSilhouettePairs(radio_dim, width, pair_width, embedding)
            self.span_image_in = nn.Sequential(nn.LayerNorm(radio_dim),
                                               nn.Linear(radio_dim, width),
                                               nn.GELU(approximate="tanh"))
            self.span_image_mix = nn.Linear(3 * width, width)
        self.radio_dim = radio_dim
        self.piece_in = entry(POINT_CODE + 2 + 4 + 2 * PIECE_POINTS)
        self.kind = nn.Parameter(torch.zeros(3, width))
        nn.init.normal_(self.kind, std=0.02)
        self.link_bias = nn.Embedding(LINKS, heads)
        nn.init.zeros_(self.link_bias.weight)
        self.fill_bias = nn.Parameter(torch.zeros(heads))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        if not radio_dim:
            self.grouping = nn.Linear(width, embedding)
            self.pair_in = nn.Linear(width, pair_width)
            self.pair_head = nn.Sequential(
                nn.Linear(2 * pair_width + PAIR_FEATURES + 2 * cover_fact, pair_width),
                nn.GELU(), nn.Linear(pair_width, 1))
        span_inputs = (5 if radio_dim else 3) * width
        self.span_head = nn.Sequential(nn.Linear(span_inputs, width), nn.GELU(), nn.Linear(width, 3))

    def links(self, batch, regions, spans, pieces, left, right, start, end, walked_ok):
        """The kind of link from every token (row) to every token (column): [batch, T, T].

        Tokens are the regions, then every span twice (walked each way), then the pieces.
        `left`, `right`, `start` and `end` describe the 2 x spans walked spans.
        """
        piece_ok = batch["piece_valid"]
        count, walked = left.shape[0], 2 * spans
        total = regions + walked + pieces
        device = left.device
        link = torch.zeros(count, total, total, dtype=torch.long, device=device)
        a, b = regions, regions + walked     # where the walked spans and the pieces begin

        touch = torch.zeros(count, regions * regions, dtype=torch.long, device=device)
        touch.scatter_add_(1, left * regions + right, walked_ok.long())
        link[:, :a, :a] = (touch.view(count, regions, regions) > 0) * REGIONS_TOUCH

        sides = torch.zeros(count, walked, regions, dtype=torch.long, device=device)
        sides.scatter_(2, left[..., None], SPAN_LEFT)
        sides.scatter_(2, right[..., None], SPAN_RIGHT)
        sides = sides * walked_ok[..., None]
        link[:, a:b, :a] = sides
        back = sides.transpose(1, 2)
        link[:, :a, a:b] = (back == SPAN_LEFT) * LEFT_OF_SPAN + (back == SPAN_RIGHT) * RIGHT_OF_SPAN

        owner = batch["piece_span"]
        member = torch.zeros(count, pieces, walked, dtype=torch.long, device=device)
        member.scatter_(2, owner[..., None], PIECE_OF_SPAN)
        member.scatter_(2, (owner + spans)[..., None], PIECE_OF_SPAN)
        member = member * piece_ok[..., None]
        link[:, b:, a:b] = member
        link[:, a:b, b:] = (member.transpose(1, 2) > 0) * SPAN_HAS_PIECE

        beside = torch.zeros(count, pieces, regions, dtype=torch.long, device=device)
        beside.scatter_(2, left.gather(1, owner)[..., None], PIECE_BESIDE)
        beside.scatter_(2, right.gather(1, owner)[..., None], PIECE_BESIDE)
        beside = beside * piece_ok[..., None]
        link[:, b:, :a] = beside
        link[:, :a, b:] = (beside.transpose(1, 2) > 0) * BESIDE_PIECE

        def meet(x, y):
            return (x[:, :, None] == y[:, None, :]) & (x[:, :, None] >= 0)

        both = piece_ok[:, :, None] & piece_ok[:, None, :]
        same = (owner[:, :, None] == owner[:, None, :]) & both
        k, n = batch["piece_k"], batch["piece_n"]
        gap = (k[:, :, None] - k[:, None, :]).abs()
        along = same * ((gap == 1) * PIECE_NEXT + (gap > 1) * PIECE_SAME_SPAN)
        # A span's first piece touches its start junction, its last piece its end junction.
        first = torch.where(k == 0, start.gather(1, owner), -1)
        last = torch.where(k == n - 1, end.gather(1, owner), -1)
        across = (meet(first, first) | meet(first, last) | meet(last, first) | meet(last, last))
        link[:, b:, b:] = torch.where(across & ~same & both, PIECES_MEET, along)

        # Between walked spans: its own other direction, and the spans it meets at each end.
        ok = walked_ok[:, :, None] & walked_ok[:, None, :]
        index = torch.arange(walked, device=device)
        twin = (index[:, None] - index[None, :]).abs() == spans
        at_start = (meet(start, start) | meet(start, end)) & ok & ~twin[None]
        at_end = (meet(end, start) | meet(end, end)) & ok & ~twin[None]
        between = torch.where(at_start, MEETS_AT_START, at_end * MEETS_AT_END)
        link[:, a:b, a:b] = torch.where(twin[None] & ok, SPAN_TWIN, between)
        link.diagonal(dim1=1, dim2=2).fill_(SELF)
        return link

    def forward(self, batch):
        """Grouping scores [batch, regions, regions], span answers [batch, spans, 3] and the
        region embeddings.

        Which way a span is walked is a convention, and it differs between an SVG graph and an
        Inkvec graph. So every span enters twice, once walked each way, each with its own
        "left" and "right"; a piece of boundary enters as the sum of its two readings. The
        stored direction only decides which of the two span tokens comes first, and the answer
        is their average with the sides swapped back: it cannot depend on the direction.
        """
        if not self.pieces:
            # One empty piece slot stands in for all of them.
            batch = {**batch, **{key: batch[key][:, :1] for key in
                                 ("piece", "piece_span", "piece_k", "piece_n")},
                     "piece_valid": torch.zeros_like(batch["piece_valid"][:, :1])}
        region, span = batch["region"].float(), batch["span"].float()
        piece = batch["piece"].float()
        regions, spans, pieces = region.shape[1], span.shape[1], piece.shape[1]
        order = torch.as_tensor(span_reversal(), device=span.device)
        walked = torch.cat((span, span.index_select(-1, order)), dim=1)
        left = torch.cat((batch["span_left"], batch["span_right"]), dim=1)
        right = torch.cat((batch["span_right"], batch["span_left"]), dim=1)
        start = torch.cat((batch["span_start"], batch["span_end"]), dim=1)
        end = torch.cat((batch["span_end"], batch["span_start"]), dim=1)
        walked_ok = torch.cat((batch["span_valid"], batch["span_valid"]), dim=1)

        region_token = self.region_in(torch.cat((
            region, fourier(region[..., 8:10]), fourier(region[..., 4:6]), fourier(region[..., 6:8])), dim=-1))
        points = walked[..., :2 * SPAN_POINTS].unflatten(-1, (SPAN_POINTS, 2))
        span_token = self.span_in(torch.cat((
            walked, fourier(points[..., 0, :]), fourier(points[..., SPAN_POINTS // 2, :]),
            fourier(points[..., -1, :])), dim=-1))
        if self.radio_dim:
            visual_region, group_logits, embedding = self.radio_pairs(
                batch["radio_patches"], batch["radio_coverage"])
            region_token = region_token + visual_region
            side = self.span_image_in(batch["radio_span"].float())
            walked_side = torch.cat((side, side.flip(-2)), dim=1)
            span_token = span_token + self.span_image_mix(walked_side.flatten(-2))
        centre = piece.mean(dim=2)
        place = ((batch["piece_k"] + 0.5) / batch["piece_n"].clamp_min(1)).to(piece.dtype)
        inward = torch.minimum(place, 1 - place)     # how far from the nearer end, either way
        common = (fourier(centre), centre, inward[..., None], (math.pi * place).sin()[..., None],
                  (1 / batch["piece_n"].clamp_min(1)).to(piece.dtype)[..., None],
                  (batch["piece_n"] == 1).to(piece.dtype)[..., None])
        shape = (piece - centre[:, :, None]) / PIECE_SCALE
        piece_token = (self.piece_in(torch.cat((*common, shape.flatten(2)), dim=-1))
                       + self.piece_in(torch.cat((*common, shape.flip(2).flatten(2)), dim=-1)))
        x = torch.cat((region_token + self.kind[0], span_token + self.kind[1],
                       piece_token + self.kind[2]), dim=1)

        link = self.links(batch, regions, spans, pieces, left, right, start, end, walked_ok)
        bias = self.link_bias(link).permute(0, 3, 1, 2).float()
        rgba = region[..., :4]
        painted = (rgba[..., 3] > 0) & batch["region_valid"]
        same_fill = torch.exp(-(torch.cdist(rgba[..., :3], rgba[..., :3]) / FILL_SIMILARITY_SCALE) ** 2)
        same_fill = same_fill * (painted[:, :, None] & painted[:, None, :])
        fill = F.pad(same_fill, (0, 2 * spans + pieces, 0, 2 * spans + pieces))
        bias = bias + fill[:, None] * self.fill_bias.float()[None, :, None, None]
        present = torch.cat((batch["region_valid"], walked_ok, batch["piece_valid"]), dim=1)
        # A batch slot with no drawing keeps every key open: a row of only -inf would give NaN.
        blocked = ~present[:, None, None, :] & present.any(dim=1)[:, None, None, None]
        bias = bias.masked_fill(blocked, float("-inf"))
        for block in self.blocks:
            x = block(x, bias)
        x = self.norm(x)
        region_out, span_out = x[:, :regions], x[:, regions:regions + 2 * spans]

        evidence = (span_out, gather_nodes(region_out, left), gather_nodes(region_out, right))
        if self.radio_dim:
            evidence += (gather_nodes(visual_region, left), gather_nodes(visual_region, right))
        answer = self.span_head(torch.cat(evidence, dim=-1)).float()
        relation = (answer[:, :spans] + answer[:, spans:][..., [1, 0, 2]]) / 2
        if self.radio_dim:
            return group_logits, relation, embedding

        embedding = self.grouping(region_out).float()
        inside = painted[..., None]
        embedding = embedding - (embedding * inside).sum(dim=1, keepdim=True) / inside.sum(dim=1, keepdim=True).clamp_min(1)
        embedding = F.normalize(embedding, dim=-1)
        short = self.pair_in(region_out)
        facts = pair_features(region, same_fill, painted, batch["span_left"], batch["span_right"],
                              batch["span_valid"])
        if self.cover_fact:
            # The span answers are read, not trained, through this: the grouping loss does
            # not reach back into them.
            cover = common_cover(relation.detach(), batch["span_left"], batch["span_right"],
                                 batch["span_valid"], span[..., 2 * SPAN_POINTS], regions)
            facts = torch.cat((facts, cover[..., None], (cover * same_fill)[..., None]), dim=-1)
        pair = self.pair_head(torch.cat((
            short[:, :, None] * short[:, None, :], (short[:, :, None] - short[:, None, :]).abs(),
            facts.to(short.dtype)), dim=-1)).squeeze(-1).float()
        group_logits = (embedding @ embedding.transpose(-1, -2) - 0.5) * 10 + pair
        return group_logits, relation, embedding


def flat_training_flops(batch, settings):
    """Forward and backward dense arithmetic of one step, padding included."""
    count = batch["region"].shape[0]
    pieces = batch["piece"].shape[1] if settings.get("pieces", True) else 1
    tokens = batch["region"].shape[1] + 2 * batch["span"].shape[1] + pieces
    width = settings["width"]
    return 3 * count * settings["layers"] * (24 * tokens * width ** 2 + 4 * tokens ** 2 * width)


def build_model(config):
    """The model a saved configuration describes: `arch` is "flat" or, by default, the graph model."""
    from layer_graph_model import LayerGraphTransformer

    settings = {key: value for key, value in config.items() if key != "arch"}
    if config.get("arch") == "radio-transformer":
        from layer_radio_transformer import RadioSceneTransformer

        return RadioSceneTransformer(**settings)
    if config.get("arch") in ("flat", "radio"):
        return FlatLayerTransformer(**settings)
    return LayerGraphTransformer(**settings)
