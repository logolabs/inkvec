"""Attention-only scene and pair decoder over frozen dense RADIO features."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from layer_flat_model import Block, MaskedSilhouettePairs, POINT_CODE, fourier
from layer_graph_model import REGION_FEATURES, SPAN_FEATURES, gather_nodes, span_reversal


class RadioSceneTransformer(nn.Module):
    """Two marked silhouettes query shared scene tokens, with a separate local Z readout."""

    def __init__(self, radio_dim=1280, width=576, heads=8, layers=12, pair_width=128,
                 embedding=32, context_side=8):
        super().__init__()
        if width % heads or pair_width % heads:
            raise ValueError("Attention widths must be divisible by the head count")
        self.heads, self.context_side = heads, context_side
        self.silhouettes = MaskedSilhouettePairs(radio_dim, width, pair_width, embedding)
        self.region_in = nn.Linear(REGION_FEATURES + POINT_CODE, width)
        self.span_in = nn.Linear(SPAN_FEATURES + 2 * width, width)
        self.side_in = nn.Sequential(nn.LayerNorm(radio_dim), nn.Linear(radio_dim, width))
        self.side_mix = nn.Linear(3 * width, width)
        self.context = nn.Sequential(nn.LayerNorm(radio_dim), nn.Linear(radio_dim, width))
        self.context_position = nn.Linear(POINT_CODE, width, bias=False)
        self.kind = nn.Parameter(torch.zeros(3, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.pair_region = nn.Linear(width, pair_width)
        self.pair_query = nn.Linear(2 * pair_width, pair_width)
        self.pair_kv = nn.Linear(width, 2 * pair_width)
        self.group_head = nn.Sequential(nn.Linear(2 * pair_width, pair_width),
                                        nn.GELU(approximate="tanh"), nn.Linear(pair_width, 1))
        self.z_head = nn.Sequential(nn.Linear(3 * width, width), nn.GELU(approximate="tanh"),
                                    nn.Linear(width, 3))
        self.register_buffer("reverse_span", torch.tensor(span_reversal()), persistent=False)

    def forward(self, batch):
        patches, coverage = batch["radio_patches"], batch["radio_coverage"]
        b, p, d = patches.shape
        side = math.isqrt(p)
        if side * side != p:
            raise ValueError("Expected a square RADIO patch grid")
        visual, local_group, embeddings = self.silhouettes(patches, coverage)
        region = batch["region"].float()
        region_tokens = visual + self.region_in(torch.cat((region, fourier(region[..., 8:10])), dim=-1))

        left = torch.cat((batch["span_left"], batch["span_right"]), dim=1)
        right = torch.cat((batch["span_right"], batch["span_left"]), dim=1)
        raw_span = batch["span"].float()
        walked = torch.cat((raw_span, raw_span.index_select(-1, self.reverse_span)), dim=1)
        bands = self.side_in(batch["radio_span"].float())
        bands = torch.cat((bands, bands.flip(-2)), dim=1).flatten(-2)
        span_tokens = self.span_in(torch.cat((walked, gather_nodes(visual, left),
                                              gather_nodes(visual, right)), dim=-1))
        span_tokens = span_tokens + self.side_mix(bands)

        c = min(self.context_side, side)
        coarse = F.adaptive_avg_pool2d(patches.float().reshape(b, side, side, d)
                                       .permute(0, 3, 1, 2), (c, c)).flatten(2).transpose(1, 2)
        axis = (torch.arange(c, device=patches.device, dtype=torch.float32) + 0.5) / c
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        memory = self.context(coarse) + self.context_position(fourier(torch.stack((x, y), dim=-1).flatten(0, 1)))
        n, s = region_tokens.shape[1], raw_span.shape[1]
        valid = torch.cat((batch["region_valid"], batch["span_valid"], batch["span_valid"],
                           torch.ones(b, c * c, device=patches.device, dtype=torch.bool)), dim=1)
        tokens = torch.cat((region_tokens + self.kind[0], span_tokens + self.kind[1],
                            memory + self.kind[2]), dim=1)
        bias = tokens.new_zeros((b, 1, 1, tokens.shape[1])).masked_fill(~valid[:, None, None], -torch.inf)
        for block in self.blocks:
            tokens = block(tokens, bias)
        regions, spans, context = self.norm(tokens).split((n, 2 * s, c * c), dim=1)

        # The symmetric pair query marks the two regions and reads shared 2D context.
        short = self.pair_region(regions)
        a, z = short[:, :, None], short[:, None, :]
        query = self.pair_query(torch.cat((a * z, (a - z).abs()), dim=-1)).flatten(1, 2)
        q = query.view(b, n * n, self.heads, -1).transpose(1, 2)
        k, v = self.pair_kv(context).view(b, c * c, 2, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(query)
        group = self.group_head(torch.cat((query, attended), dim=-1)).reshape(b, n, n).float()
        answer = self.z_head(torch.cat((spans, gather_nodes(regions, left),
                                        gather_nodes(regions, right)), dim=-1)).float()
        relation = (answer[:, :s] + answer[:, s:][..., [1, 0, 2]]) / 2
        return group + local_group, relation, embeddings


def radio_transformer_training_flops(batch, settings):
    """Estimate scene-block dense arithmetic, including padding and backward."""
    count, n = batch["region"].shape[:2]
    s = batch["span"].shape[1]
    c = min(8, math.isqrt(batch["radio_patches"].shape[1]))
    tokens = n + 2 * s + c * c
    width = settings["width"]
    return 3 * count * settings["layers"] * (24 * tokens * width**2 + 4 * tokens**2 * width)
