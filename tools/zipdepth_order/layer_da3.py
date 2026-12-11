"""Depth Anything 3 (Mono Large) as a layer-order scorer.

The released model (ByteDance Seed, Apache 2.0, 0.35B parameters) is a DINOv2 ViT-L encoder with
a DPT head that predicts relative depth. Here the same two modules, with the released weights,
give one raw score per pixel: larger means nearer the viewer, the convention of this trainer
("larger = above"). The released head ends in exp(logit) = depth, where larger is farther, so
the score is the negated logit. Only the encoder and the depth head are built: the camera,
ray and Gaussian parts of the full network are not used for a single picture.

The released code runs the head in FP32 with autocast switched off. Here the caller's autocast
applies to the whole network, so under BF16 the head's convolutions run in BF16 as well.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PATCH = 14
OUT_LAYERS = (4, 11, 17, 23)


class _Dict(dict):
    """Stand-in for `addict.Dict` where that package is not installed: the head only wraps its
    output dictionary in it."""

    __getattr__ = dict.get
    __setattr__ = dict.__setitem__


def _import_modules(source):
    """The encoder and head classes from a checkout of the Depth-Anything-3 repository."""
    root = str(Path(source) / "src")
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        import addict  # noqa: F401
    except ImportError:
        import types

        shim = types.ModuleType("addict")
        shim.Dict = _Dict
        sys.modules["addict"] = shim
    if "depth_anything_3.model" not in sys.modules:
        # The package's own __init__ builds the full network and needs omegaconf; the encoder
        # and head do not. Register the folder as a bare package so its __init__ never runs.
        import types

        package = types.ModuleType("depth_anything_3.model")
        package.__path__ = [str(Path(root) / "depth_anything_3" / "model")]
        sys.modules["depth_anything_3.model"] = package
    from depth_anything_3.model.dinov2.dinov2 import DinoV2
    from depth_anything_3.model.dpt import DPT

    return DinoV2, DPT


class DepthAnything3Order(nn.Module):
    """`forward(rgb, normalize_input)` -> scores [B, 1, H, W], as `DepthAnythingPeel` gives."""

    def __init__(self, source, weights=None, negate=True):
        super().__init__()
        DinoV2, DPT = _import_modules(source)
        self.backbone = DinoV2(name="vitl", out_layers=list(OUT_LAYERS), alt_start=-1,
                               qknorm_start=-1, rope_start=-1, cat_token=False)
        self.head = DPT(dim_in=1024, output_dim=1, features=256,
                        out_channels=[256, 512, 1024, 1024])
        self.load_report = None
        if weights is not None:
            self.load_report = self.load_released(weights)
        # The score is the head's raw logit: no exp, and no sky map (its weights stay loaded
        # but are never run).
        self.head.activation = "linear"
        self.head.use_sky_head = False
        self.sign = -1.0 if negate else 1.0
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None], persistent=False)

    def load_released(self, weights):
        """Load the released checkpoint; every encoder and head weight must be found."""
        from safetensors.torch import load_file

        path = Path(weights)
        state = load_file(str(path / "model.safetensors" if path.is_dir() else path))
        state = {key.removeprefix("model."): value for key, value in state.items()}
        wanted = self.state_dict()
        missing = sorted(set(wanted) - set(state))
        wrong = sorted(key for key in set(wanted) & set(state) if wanted[key].shape != state[key].shape)
        extra = sorted(set(state) - set(wanted))
        if missing or wrong:
            raise RuntimeError(f"Released weights do not fit: missing {missing[:5]}, wrong shape {wrong[:5]}")
        self.load_state_dict({key: state[key] for key in wanted}, strict=True)
        return {"loaded": len(wanted), "unused_in_checkpoint": len(extra), "examples": extra[:5]}

    def logits(self, rgb):
        """The head's raw output before its exp activation, at the padded size: [B, 1, h, w]."""
        feats, _ = self.backbone(rgb[:, None], cam_token=None, export_feat_layers=[],
                                 ref_view_strategy="saddle_balanced")
        out = self.head._forward_impl([feat[0].flatten(0, 1) for feat in feats],
                                      rgb.shape[-2], rgb.shape[-1], 0)
        return out[self.head.head_main][:, None]

    def forward(self, rgb, normalize_input=True):
        if normalize_input:
            rgb = (rgb - self.mean) / self.std
        h, w = rgb.shape[-2:]
        size = (math.ceil(h / PATCH) * PATCH, math.ceil(w / PATCH) * PATCH)
        if size != (h, w):
            rgb = F.interpolate(rgb, size=size, mode="bilinear", align_corners=False)
        scores = self.sign * self.logits(rgb)
        if size != (h, w):
            scores = F.interpolate(scores, size=(h, w), mode="bilinear", align_corners=False)
        return scores
