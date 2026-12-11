"""Contour encoder and scene Graph Transformer for InkVec's graph pilot."""

import math

import torch
from torch import nn
from torch.nn import functional as F


# Region layout, lengths in units of the image's longer side:
#   rgba (4), bounding box x0 y0 x1 y1 (4), centroid (2), area, hole count / 8, then the shape
#   facts Inkvec also knows about a face: perimeter, compactness (1 for a disc), solidity
#   (area over convex-hull area), mean width (2 area / perimeter), circle misfit, rectangle
#   fill (area over its smallest enclosing rectangle), touches the page edge, neighbour
#   count / 16, junction count / 16.
REGION_FEATURES = 21
# Shared-span layout, all in page coordinates divided by the image's longer side:
#   SPAN_POINTS (x, y) samples along the span, then SPAN_SCALARS: length, closed, canvas,
#   largest distance from its chord over its length, fill difference across it, how far it
#   bulges to the left and to the right (turning / pi, one of the two is zero), and its share
#   of the left and of the right region's perimeter,
#   then one block per end (start, end): junction degree, this span's direction leaving the
#   junction (2), and for the left and the right face the direction in which that face's
#   other boundary leaves the junction (2), a present flag (1) and how straight it runs on
#   from this span (their dot product; -1 is a contour passing straight through).
SPAN_POINTS = 16
SPAN_END_FEATURES = 11
SPAN_SCALARS = 9
SPAN_FEATURES = 2 * SPAN_POINTS + SPAN_SCALARS + 2 * SPAN_END_FEATURES
FILL_SIMILARITY_SCALE = 0.04
CONTOUR_DILATIONS = (1, 1, 2, 2, 4)


def span_reversal():
    """Feature order of the same span walked the other way: points reversed, ends and faces swapped."""
    points = [2 * i + axis for i in reversed(range(SPAN_POINTS)) for axis in (0, 1)]
    scalars = [2 * SPAN_POINTS + i for i in (0, 1, 2, 3, 4, 6, 5, 8, 7)]
    start = 2 * SPAN_POINTS + SPAN_SCALARS
    end = start + SPAN_END_FEATURES
    swap_faces = [0, 1, 2, 7, 8, 9, 10, 3, 4, 5, 6]
    return points + scalars + [end + i for i in swap_faces] + [start + i for i in swap_faces]
GRAPH_PRESETS = {
    "pilot": dict(width=128, contour_width=64, heads=4, contour_layers=2, graph_layers=4),
    "medium": dict(width=384, contour_width=256, heads=8, contour_layers=4, graph_layers=6,
                   contour_conv_width=192),
    "large": dict(width=512, contour_width=256, heads=8, contour_layers=4, graph_layers=10,
                  contour_conv_width=192),
}


class ConvNeXtV2ContourBlock(nn.Module):
    """ConvNeXt V2's depthwise convolution, channel MLP and GRN on a closed ring."""

    def __init__(self, width, dilation):
        super().__init__()
        self.depthwise = nn.Conv1d(width, width, 7, padding=3 * dilation,
                                   dilation=dilation, groups=width, padding_mode="circular")
        self.norm = nn.LayerNorm(width)
        self.expand = nn.Linear(width, 4 * width)
        self.reduce = nn.Linear(4 * width, width)
        self.grn_scale = nn.Parameter(torch.zeros(4 * width))
        self.grn_bias = nn.Parameter(torch.zeros(4 * width))

    def forward(self, x):
        local = self.depthwise(x.transpose(1, 2)).transpose(1, 2)
        features = F.gelu(self.expand(self.norm(local)), approximate="tanh")
        response = torch.linalg.vector_norm(features.float(), dim=1, keepdim=True)
        relative = (response / (response.mean(dim=-1, keepdim=True) + 1e-6)).to(features.dtype)
        features = features + self.grn_scale.to(features.dtype) * (features * relative)
        features = features + self.grn_bias.to(features.dtype)
        return x + self.reduce(features)


class AttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width),
            nn.GELU(approximate="tanh"), nn.Linear(4 * width, width),
        )

    def forward(self, x, mask=None, rotation=None):
        batch, length, width = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(batch, length, 3, self.heads, -1)
            .permute(2, 0, 3, 1, 4).unbind(0)
        )
        if rotation is not None:
            cos, sin = (r.to(q.dtype) for r in rotation)

            def rotate(values):
                a, b = values.chunk(2, dim=-1)
                return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

            q, k = rotate(q), rotate(k)
        if mask is not None and mask.is_floating_point():
            mask = mask.to(q.dtype)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.project(attn.transpose(1, 2).reshape(batch, length, width))
        return x + self.ff(x)


def gather_nodes(nodes, indices):
    return torch.gather(nodes, 1, indices[..., None].expand(-1, -1, nodes.shape[-1]))


PAIR_FEATURES = 10


def pair_features(region, same_fill, painted, left, right, span_valid):
    """Symmetric facts about every pair of regions, [batch, regions, regions, PAIR_FEATURES].

    Region layout: rgba (4), bounding box x0 y0 x1 y1 (4), centroid (2), area, hole count, all
    in units of the image's longer side.
    """
    batch, count, _ = region.shape
    colour = torch.cdist(region[..., :3], region[..., :3]).clamp_max(1)
    offset = (region[:, :, None, 8:10] - region[:, None, :, 8:10]).abs()
    low = torch.maximum(region[:, :, None, 4:6], region[:, None, :, 4:6])
    high = torch.minimum(region[:, :, None, 6:8], region[:, None, :, 6:8])
    overlap = (high - low).clamp_min(0).prod(dim=-1)
    box = (region[..., 6:8] - region[..., 4:6]).clamp_min(0).prod(dim=-1)
    union = (box[:, :, None] + box[:, None, :] - overlap).clamp_min(1e-9)
    size = region[..., 10].clamp_min(1e-9).log()
    adjacent = region.new_zeros(batch, count * count).scatter_add(
        1, left * count + right, span_valid.to(region.dtype)).view(batch, count, count)
    adjacent = ((adjacent + adjacent.transpose(1, 2)) > 0).to(region.dtype)
    # A region between the two: red piece - bar - red piece.
    bridged = ((adjacent @ adjacent) > 0).to(region.dtype)
    bridged = bridged * (1 - torch.eye(count, device=region.device, dtype=region.dtype))
    both = (painted[:, :, None] & painted[:, None, :]).to(region.dtype)
    return torch.stack((
        same_fill, colour, offset[..., 0], offset[..., 1], offset.norm(dim=-1), overlap / union,
        (size[:, :, None] - size[:, None, :]).abs().clamp_max(10) / 10, adjacent, bridged, both,
    ), dim=-1)


class LocalGraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(3 * width, width), nn.GELU())
        self.update = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))

    def forward(self, nodes, edge, left, right, valid, reverse_edge=None):
        targets = torch.cat((left, right), dim=1)
        sources = torch.cat((right, left), dim=1)
        message = self.message(torch.cat((gather_nodes(nodes, sources), gather_nodes(nodes, targets),
                                          torch.cat((edge, edge if reverse_edge is None else reverse_edge),
                                                    dim=1)), dim=-1))
        mask = torch.cat((valid, valid), dim=1)[..., None].to(message.dtype)
        agg = torch.zeros_like(nodes, dtype=message.dtype).scatter_add(
            1, targets[..., None].expand_as(message), message * mask
        )
        count = torch.zeros_like(nodes[..., :1], dtype=message.dtype).scatter_add(
            1, targets[..., None], mask
        )
        return nodes + self.update(agg / count.clamp_min(1))


class MapConvBlock(nn.Module):
    """ConvNeXt-style block on the page map: 7x7 depthwise, then a channel MLP."""

    def __init__(self, channels):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.GroupNorm(1, channels)
        self.expand = nn.Conv2d(channels, 4 * channels, 1)
        self.reduce = nn.Conv2d(4 * channels, channels, 1)

    def forward(self, x):
        return x + self.reduce(F.gelu(self.expand(self.norm(self.depthwise(x))), approximate="tanh"))


class SceneMapBlock(nn.Module):
    """Give the regions a 2D view of the page.

    Every map pixel lists the regions that cover it and by how much (a box-filtered region map,
    built with the graph). The block paints each region's vector into its pixels, runs ordinary
    convolutions at three scales, then averages the result back over each region's pixels. The
    pixel-to-region tie is the map itself, so nothing has to be matched by attention.
    """

    def __init__(self, width, channels):
        super().__init__()
        self.splat = nn.Linear(width, channels)
        self.down1 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.block1 = MapConvBlock(channels)
        self.down2 = nn.Conv2d(channels, 2 * channels, 3, stride=2, padding=1)
        self.block2 = MapConvBlock(2 * channels)
        self.up = nn.Conv2d(2 * channels, channels, 1)
        self.merge = MapConvBlock(channels)
        self.out = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.LayerNorm(channels)
        self.pool = nn.Linear(channels, width)
        # Start as a no-op, so adding the map never disturbs a model at initialisation.
        nn.init.zeros_(self.pool.weight)
        nn.init.zeros_(self.pool.bias)

    def forward(self, nodes, ids, weights):
        batch, height, width, top = ids.shape
        flat = ids.reshape(batch, -1)
        share = weights.reshape(batch, height * width, top, 1)
        painted = gather_nodes(self.splat(nodes), flat).view(batch, height * width, top, -1)
        share = share.to(painted.dtype)
        grid = (painted * share).sum(dim=2).transpose(1, 2).reshape(batch, -1, height, width)
        half = self.block1(self.down1(grid))
        quarter = self.block2(self.down2(half))
        half = self.merge(half + F.interpolate(self.up(quarter), size=half.shape[-2:]))
        grid = self.out(grid + F.interpolate(half, size=(height, width)))
        pixels = grid.flatten(2).transpose(1, 2)[:, :, None, :] * share
        channels = pixels.shape[-1]
        summed = torch.zeros(batch, nodes.shape[1], channels, dtype=pixels.dtype,
                             device=nodes.device).scatter_add(
            1, flat[..., None].expand(-1, -1, channels), pixels.reshape(batch, -1, channels))
        cover = torch.zeros(batch, nodes.shape[1], 1, dtype=pixels.dtype,
                            device=nodes.device).scatter_add(1, flat[..., None],
                                                             share.reshape(batch, -1, 1))
        seen = (cover > 0).to(pixels.dtype)
        update = self.pool(self.norm(summed / cover.clamp_min(1e-6))) * seen
        return nodes + update.to(nodes.dtype)


class LayerGraphTransformer(nn.Module):
    def __init__(self, samples=1024, width=128, contour_width=64, heads=4,
                 contour_layers=2, graph_layers=4, embedding=32, contour_conv_width=None,
                 refined_heads=False, map_channels=64):
        super().__init__()
        if samples < 4 or samples % 4 or width % heads or contour_width % (2 * heads):
            raise ValueError("Use samples divisible by 4 and compatible attention widths")
        if contour_conv_width is not None and samples // 4 < 3 * max(CONTOUR_DILATIONS):
            raise ValueError("ConvNeXt contour presets require at least 48 input samples")
        stem_width = contour_conv_width or contour_width
        self.stem = nn.Sequential(
            nn.Conv1d(2, stem_width, 7, stride=2, padding=3, padding_mode="circular"),
            nn.GELU(approximate="tanh"),
            nn.Conv1d(stem_width, stem_width, 5, stride=2, padding=2, padding_mode="circular"),
            nn.GELU(approximate="tanh"),
        )
        if contour_conv_width is not None:
            self.contour_conv = nn.Sequential(
                *(ConvNeXtV2ContourBlock(stem_width, dilation) for dilation in CONTOUR_DILATIONS),
                nn.LayerNorm(stem_width),
                nn.Linear(stem_width, contour_width),
            )
        else:
            self.contour_conv = nn.Identity()
        self.contour = nn.ModuleList(AttentionBlock(contour_width, heads) for _ in range(contour_layers))
        length = samples // 4
        harmonics = torch.arange(1, contour_width // (2 * heads) + 1)
        phase = torch.arange(length)[:, None] * harmonics * (2 * math.pi / length)
        self.register_buffer("cos", phase.cos(), persistent=False)
        self.register_buffer("sin", phase.sin(), persistent=False)
        self.ring_type = nn.Embedding(2, contour_width)
        self.ring_projection = nn.Linear(contour_width, width)
        self.region_projection = nn.Linear(REGION_FEATURES, width)
        self.span_projection = nn.Linear(SPAN_FEATURES, width)
        self.local = nn.ModuleList(LocalGraphBlock(width) for _ in range(graph_layers))
        self.global_attention = nn.ModuleList(AttentionBlock(width, heads) for _ in range(graph_layers))
        # One learned attention offset per layer and head for pairs of regions with the same fill.
        # Zero at the start, so the model begins exactly as it did without it.
        self.fill_bias = nn.Parameter(torch.zeros(graph_layers, heads))
        # The page map is read after the first scene layer and again half-way up. It is used
        # only when the batch carries a map ("map_ids", "map_weights").
        self.scene_map = nn.ModuleDict(
            {str(layer): SceneMapBlock(width, map_channels)
             for layer in sorted({0, graph_layers // 2})} if map_channels else {}
        )
        self.grouping = nn.Linear(width, embedding)
        # Direct evidence for "same object", added to the embedding score: the rules a person
        # would check first (same fill, neighbours, a shared neighbour between them, position
        # and size). Zero at the start, so the score begins as the embedding score alone.
        self.pair_head = nn.Sequential(nn.Linear(PAIR_FEATURES, 64), nn.GELU(), nn.Linear(64, 1))
        nn.init.zeros_(self.pair_head[-1].weight)
        nn.init.zeros_(self.pair_head[-1].bias)
        self.span_head = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(), nn.Linear(width, 3))
        self.refined_heads = refined_heads
        # Reverse sample order and swap the two faces at each exchanged endpoint.
        self.register_buffer("reverse_span", torch.tensor(span_reversal()), persistent=False)

    def forward(self, batch):
        b, rings, samples, _ = batch["xy"].shape
        # Encode only the rings that exist. Padding slots are most of a bucketed batch, and each
        # ring is encoded on its own, so skipping them changes nothing but the cost.
        real = batch["ring_valid"].flatten()
        xy = batch["xy"].flatten(0, 1)[real].float()
        if self.training:
            shift = torch.randint(samples, (xy.shape[0], 1), device=xy.device)
            indices = (torch.arange(samples, device=xy.device) + shift) % samples
            xy = xy.gather(1, indices[..., None].expand(-1, -1, 2))
        tokens = self.stem(xy.transpose(1, 2).contiguous()).transpose(1, 2)
        tokens = self.contour_conv(tokens)
        for block in self.contour:
            tokens = block(tokens, rotation=(self.cos, self.sin))
        pooled = tokens.mean(dim=1)
        ring = pooled.new_zeros(b * rings, pooled.shape[-1])
        ring[real] = pooled
        ring = ring.reshape(b, rings, -1)
        ring = ring + self.ring_type(batch["hole"]).to(ring.dtype)
        ring = self.ring_projection(ring)
        region = self.region_projection(batch["region"])
        ring_ids = batch["ring_region"][..., None]
        ring_mask = batch["ring_valid"][..., None].to(ring.dtype)
        region_rings = torch.zeros_like(region).scatter_add(
            1, ring_ids.expand_as(ring), ring * ring_mask
        )
        ring_count = torch.zeros_like(region[..., :1]).scatter_add(1, ring_ids, ring_mask)
        region = region + region_rings / ring_count.clamp_min(1)
        edge = self.span_projection(batch["span"])
        reverse_edge = (self.span_projection(batch["span"].index_select(-1, self.reverse_span))
                        if self.refined_heads else None)
        left, right = batch["span_left"], batch["span_right"]
        # Same-fill signal between every pair of painted regions: 1 for equal RGB, falling to 0
        # within a few levels, so near-equal traced inks still count.
        rgba = batch["region"][..., :4].float()
        painted = (rgba[..., 3] > 0) & batch["region_valid"]
        same_fill = torch.exp(-(torch.cdist(rgba[..., :3], rgba[..., :3]) / FILL_SIMILARITY_SCALE) ** 2)
        same_fill = same_fill * (painted[:, :, None] & painted[:, None, :])
        # A batch slot with no scene keeps every key open: a row of only -inf would give NaN.
        occupied = batch["region_valid"].any(dim=1)[:, None, None, None]
        blocked = ~batch["region_valid"][:, None, None, :] & occupied
        page = "map_ids" in batch and len(self.scene_map) > 0
        if page:
            map_ids = batch["map_ids"].long()
            map_weights = batch["map_weights"].float() / 255
        for layer, (local, global_block) in enumerate(zip(self.local, self.global_attention)):
            region = local(region, edge, left, right, batch["span_valid"], reverse_edge)
            bias = same_fill[:, None] * self.fill_bias[layer].float()[None, :, None, None]
            region = global_block(region, mask=bias.masked_fill(blocked, float("-inf")))
            if page and str(layer) in self.scene_map:
                region = self.scene_map[str(layer)](region, map_ids, map_weights)

        embedding = self.grouping(region).float()
        if self.refined_heads:
            mask = (batch["region_valid"] & (batch["region"][..., 3] > 0))[..., None]
            center = (embedding * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp_min(1)
            embedding = embedding - center
        embedding = F.normalize(embedding, dim=-1)
        group_logits = (embedding @ embedding.transpose(-1, -2) - 0.5) * 10
        pair = pair_features(batch["region"].float(), same_fill, painted, left, right,
                             batch["span_valid"])
        group_logits = group_logits + self.pair_head(pair).squeeze(-1).float()
        a, b = gather_nodes(region, left), gather_nodes(region, right)
        relation = self.span_head(torch.cat((a, b, edge), dim=-1))
        if reverse_edge is not None:
            reverse = self.span_head(torch.cat((b, a, reverse_edge), dim=-1))
            relation = (relation + reverse[..., [1, 0, 2]]) * 0.5
        return group_logits, relation, embedding


RULE_MARGIN = 0.25


def junction_rule(span):
    """Which side of each span is in front, by the rule a person uses: the baseline to beat.

    Where an outline ends against another shape, the two boundaries form a T. The shape whose
    outline runs straight through the junction is in front, and the one whose outline stops
    there continues behind it (the T-junction cue of figure-ground perception; used for
    layering drawings by Williams and Hanson, "Perceptual completion of occluded surfaces",
    Computer Vision and Image Understanding 64(1), 1996). A boundary that closes on itself
    with no junction is taken as the inner shape lying on the outer one. Returns 0 (left in
    front), 1 (right in front) or 2 (cannot tell) per span.
    """
    scalars = 2 * SPAN_POINTS
    ends = scalars + SPAN_SCALARS
    lead, seen = span.new_zeros(span.shape[:-1]), span.new_zeros(span.shape[:-1])
    for end in range(2):
        at = ends + end * SPAN_END_FEATURES
        both = span[..., at + 5] * span[..., at + 9]
        # The straight-through value is -1 for an outline that runs straight on.
        lead = lead + both * (span[..., at + 10] - span[..., at + 6])
        seen = seen + both
    lead = lead / seen.clamp_min(1)
    answer = torch.full(span.shape[:-1], 2, dtype=torch.long, device=span.device)
    answer[lead > RULE_MARGIN] = 0
    answer[lead < -RULE_MARGIN] = 1
    closed = span[..., scalars + 1] > 0.5
    inner_left = span[..., scalars + 7] > span[..., scalars + 8]
    return torch.where(closed, torch.where(inner_left, 0, 1), answer)


def layer_graph_loss_terms(group_logits, relation, batch, span_weights=None):
    same, span_class = batch["same"], batch["span_class"]
    group_valid, span_valid = same >= 0, span_class >= 0
    target = same.clamp_min(0).float()
    group_loss = F.binary_cross_entropy_with_logits(group_logits, target, reduction="none")
    # Average positive and negative contributions independently. Large scenes contain many negatives.
    positive = same == 1
    negative = group_valid & ~positive
    group_loss = ((group_loss * positive).sum() / positive.sum().clamp_min(1)
                  + (group_loss * negative).sum() / negative.sum().clamp_min(1))
    span_loss = F.cross_entropy(relation.transpose(1, 2), span_class, weight=span_weights,
                                ignore_index=-1, reduction="sum")
    count = (span_valid.sum() if span_weights is None else
             (span_weights[span_class.clamp_min(0)] * span_valid).sum())
    return torch.stack((group_loss, span_loss / count.clamp_min(1)))


def layer_graph_loss(group_logits, relation, batch):
    return layer_graph_loss_terms(group_logits, relation, batch).sum()
