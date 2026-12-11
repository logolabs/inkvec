"""Input noise for training the layer graph model.

The training graphs come from exact SVG geometry. In use the graphs come from an Inkvec trace
of pixels, and for the same drawing every input differs a little. The sizes here are those
differences as measured on 141 drawings (eval_inkvec_equivalence.py, Quality, 384 and 512 px):
most of the time the error is small (the measured median) and now and then it is large (the
measured 95th percentile). Each training step draws fresh noise, so the model cannot lean on
an input being exact.

The structural differences (a region kept or dropped, a junction sliding along a thin wedge)
are not noise on a number; `prepare_layer_graphs.varied_build` covers those.
"""

import math

import torch
from torch.nn import functional as F

from layer_graph_model import SPAN_END_FEATURES, SPAN_POINTS, SPAN_SCALARS

# (small sigma, large sigma, share of entries that get the large one), from the measured
# median m and 95th percentile q of the absolute difference: small = m / 0.674 and, with one
# entry in ten large, large = q / 0.674. Lengths are in units of the page's longer side.
OUTLINE = (0.0027, 0.02, 0.1)           # outline samples, in units of the shape's own size
JUNCTION = (0.0007, 0.0077, 0.1)        # 0.18 px and 2 px at 384 px
DIRECTION = (math.radians(1.6), math.radians(25), 0.05)
SPAN_LENGTH = (0.008, 0.3, 0.05)        # relative
OFF_CHORD = (0.0024, 0.07, 0.1)
BULGE = (0.019, 0.3, 0.05)
SHARE = (0.002, 0.07, 0.1)
BOX = (0.00035, 0.0115, 0.1)
CENTRE = (0.00004, 0.0012, 0.1)
AREA = (0.001, 0.022, 0.1)              # relative
PERIMETER = (0.003, 0.11, 0.1)          # relative, also the mean width
SHAPE = (0.002, 0.08, 0.1)              # compactness, solidity, rectangle fill
CIRCLE = (0.0005, 0.018, 0.1)
FILL = (1 / 255, 4 / 255, 0.1)          # the large one per scene: a lossy input
COUNT_FLIP = 0.05                       # neighbour and junction counts off by one


def heavy(shape, spec, strength, device):
    """Zero-mean noise with the small sigma, and the large sigma for the given share."""
    small, large, share = spec
    wide = torch.rand(shape, device=device) < share
    return torch.randn(shape, device=device) * torch.where(wide, large, small) * strength


def rotate(vector, angle):
    cos, sin = angle.cos(), angle.sin()
    return torch.stack((vector[..., 0] * cos - vector[..., 1] * sin,
                        vector[..., 0] * sin + vector[..., 1] * cos), dim=-1)


def perturb(batch, strength=1.0):
    """A copy of a training batch with measured-size noise on every geometric and colour input.

    Labels, masks, the graph's wiring and the page map are untouched.
    """
    if not strength:
        return batch
    out = dict(batch)
    device = batch["region"].device

    # Outlines: a smooth wobble along each ring, from 16 control offsets round it.
    xy = batch["xy"].float()
    b, rings, samples, _ = xy.shape
    control = heavy((b * rings, 2, 16), OUTLINE, 1.0, device)
    control = control * (heavy((b * rings, 1, 1), (1.0, 1.0, 0.0), strength, device).abs())
    wobble = F.interpolate(torch.cat((control, control[..., :1]), dim=-1), size=samples + 1,
                           mode="linear", align_corners=True)[..., :samples]
    out["xy"] = xy + wobble.transpose(1, 2).reshape(b, rings, samples, 2)

    region = batch["region"].float().clone()
    painted = region[..., 3:4] > 0
    lossy = torch.rand((b, 1, 1), device=device) < FILL[2]
    fill_sigma = torch.where(lossy, FILL[1], FILL[0]) * strength
    region[..., :3] = torch.where(painted, (region[..., :3] + torch.randn_like(region[..., :3])
                                            * fill_sigma).clamp(0, 1), region[..., :3])
    region[..., 4:8] += heavy(region[..., 4:8].shape, BOX, strength, device)
    region[..., 8:10] += heavy(region[..., 8:10].shape, CENTRE, strength, device)
    region[..., 10] *= heavy(region[..., 10].shape, AREA, strength, device).exp()
    stretch = heavy(region[..., 12].shape, PERIMETER, strength, device).exp()
    region[..., 12] *= stretch
    region[..., 15] /= stretch
    for index in (13, 14, 17):
        region[..., index] = (region[..., index]
                              + heavy(region[..., index].shape, SHAPE, strength, device)).clamp(0, 1)
    region[..., 16] = (region[..., 16] + heavy(region[..., 16].shape, CIRCLE, strength, device)).clamp(0, 1)
    for index in (19, 20):
        flip = torch.rand(region[..., index].shape, device=device) < COUNT_FLIP * strength
        step = torch.where(torch.rand(region[..., index].shape, device=device) < 0.5, -1.0, 1.0) / 16
        region[..., index] = (region[..., index] + flip * step).clamp_min(0)
    out["region"] = region

    span = batch["span"].float().clone()
    points = span[..., :2 * SPAN_POINTS].reshape(*span.shape[:-1], SPAN_POINTS, 2)
    # Each end moves on its own and the samples between follow in proportion.
    along = torch.linspace(0, 1, SPAN_POINTS, device=device)[:, None]
    first = heavy((*span.shape[:-1], 1, 2), JUNCTION, strength, device)
    last = heavy((*span.shape[:-1], 1, 2), JUNCTION, strength, device)
    points = points + first * (1 - along) + last * along
    span[..., :2 * SPAN_POINTS] = points.reshape(*span.shape[:-1], 2 * SPAN_POINTS)
    if "piece" in batch:
        # The pieces of a span move with its two ends, in proportion to where they lie on it,
        # plus a small wobble of their own.
        piece = batch["piece"].float()
        owner = batch["piece_span"]
        steps = piece.shape[2] - 1
        spot = (batch["piece_k"][..., None] * steps + torch.arange(steps + 1, device=device)) \
            / (batch["piece_n"][..., None].clamp_min(1) * steps)
        spot = spot[..., None].to(piece.dtype)
        index = owner[..., None, None].expand(-1, -1, 1, 2)
        moved = first.gather(1, index) * (1 - spot) + last.gather(1, index) * spot
        wobble = torch.randn((*piece.shape[:2], 1, 2), device=device) * JUNCTION[0] * strength
        out["piece"] = piece + moved + wobble
    scalars = 2 * SPAN_POINTS
    span[..., scalars] *= heavy(span[..., scalars].shape, SPAN_LENGTH, strength, device).exp()
    span[..., scalars + 3] = (span[..., scalars + 3]
                              + heavy(span[..., scalars].shape, OFF_CHORD, strength, device)).clamp_min(0)
    span[..., scalars + 4] = (span[..., scalars + 4]
                              + torch.randn_like(span[..., scalars]) * 0.004 * strength).clamp_min(0)
    # The bulge is one signed turn stored as two one-sided values.
    turn = (span[..., scalars + 5] - span[..., scalars + 6]
            + heavy(span[..., scalars].shape, BULGE, strength, device))
    span[..., scalars + 5], span[..., scalars + 6] = turn.clamp_min(0), (-turn).clamp_min(0)
    span[..., scalars + 7:scalars + 9] = (
        span[..., scalars + 7:scalars + 9]
        + heavy(span[..., scalars + 7:scalars + 9].shape, SHARE, strength, device)).clamp(0, 1)
    for end in range(2):
        at = scalars + SPAN_SCALARS + end * SPAN_END_FEATURES
        own = rotate(span[..., at + 1:at + 3], heavy(span[..., at].shape, DIRECTION, strength, device))
        span[..., at + 1:at + 3] = own
        for side in (at + 3, at + 7):
            other = rotate(span[..., side:side + 2],
                           heavy(span[..., at].shape, DIRECTION, strength, device))
            span[..., side:side + 2] = other
            # The straight-through value is the dot product of the two directions: keep it so.
            span[..., side + 3] = (own * other).sum(dim=-1) * span[..., side + 2]
    out["span"] = span
    return out
