#!/usr/bin/env python3
"""
ZipDepth Student Wrapper for Layer-Order Prediction (`zipdepth_order.py`)
=========================================================================
Implements Section 6 of the Engineering Handoff using the exact official
ZipDepth (`arXiv:2607.08771`) architecture:
1. Preserves the exact ZipDepth encoder (`stem_half`, `stem_quarter`, `stage1..4`,
   `QARepBlock`, `MinimalMultiScale`, `StripPoolingAttention`, `ChannelAttention`,
   `GlobalContextBlock`, `LightweightSPPF`, `MinimalCrossScale`) and decoder
   (`UltraLightFusion`, `head_half`, `FastConvexUpsample`).
2. Removes the trailing `F.relu(...)` clamp on the output depth head and convex
   upsampler so unconstrained continuous layer-order scores (`larger = above`,
   centered to zero mean / unit std) can take both positive and negative values
   without dead gradients.
3. Loads official pretrained checkpoints (`zipdepth_base_npu.pth` with
   `upsample_unfold=False` or `zipdepth_base.pth` with `upsample_unfold=True`),
   with an option (`reinit_head=True`) to re-initialize the final projection head.
4. Keeps `QARepBlock` unfused during training and exposes `.fuse_for_inference()`
   only at export/deployment time.
5. Provides `predict_in_source_coords(rgb_np, target_size)` returning both the
   score map in source-image coordinates and the `LetterboxTransform`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from render_labels import LetterboxTransform, letterbox_rgb, unletterbox_score_map

MODEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "small": {
        "dims": [24, 48, 96, 192],
        "depths": [2, 2, 4, 2],
        "heads": 4,
        "dec_ch": 32,
        "half_dec_ch": 24,
        "use_global": True,
    },
    "base": {
        "dims": [48, 96, 192, 384],
        "depths": [2, 2, 6, 2],
        "heads": 4,
        "dec_ch": 96,
        "half_dec_ch": 32,
        "use_global": True,
    },
    "large": {
        "dims": [64, 128, 256, 384],
        "depths": [2, 4, 10, 4],
        "heads": 8,
        "dec_ch": 192,
        "half_dec_ch": 48,
        "use_global": True,
    },
    "giant": {
        "dims": [96, 192, 384, 512],
        "depths": [2, 4, 14, 6],
        "heads": 8,
        "dec_ch": 288,
        "half_dec_ch": 64,
        "use_global": True,
    },
}


class ConvBN(nn.Module):
    """Conv2d + BatchNorm2d + Activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: Optional[int] = None,
        g: int = 1,
        d: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        if p is None:
            p = (k + (k - 1) * (d - 1)) // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class QARepBlock(nn.Module):
    """RepVGG Block: 3x3 + 1x1 + identity -> fused 3x3 at inference."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.stride = stride
        self.groups = groups
        self.has_identity = in_ch == out_ch and stride == 1

        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride, 1, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride, 0, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.act = nn.ReLU(inplace=True) if act else nn.Identity()

    @property
    def fused(self) -> bool:
        return hasattr(self, "fused_conv")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "fused_conv"):
            return self.act(self.fused_conv(x))

        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.has_identity:
            out = out + x
        return self.act(out)

    def fuse(self) -> None:
        if hasattr(self, "fused_conv"):
            return

        device = self.branch_3x3[0].weight.device
        dtype = self.branch_3x3[0].weight.dtype

        k3, b3 = self._fuse_conv_bn(self.branch_3x3[0], self.branch_3x3[1])
        k1, b1 = self._fuse_conv_bn(self.branch_1x1[0], self.branch_1x1[1])
        k1_padded = F.pad(k1, [1, 1, 1, 1])

        kernel = k3 + k1_padded
        bias = b3 + b1

        if self.has_identity:
            k_id = torch.zeros_like(kernel)
            for i in range(self.in_ch):
                k_id[i, i % (self.in_ch // self.groups), 1, 1] = 1.0
            kernel = kernel + k_id

        self.fused_conv = nn.Conv2d(
            self.in_ch,
            self.out_ch,
            3,
            self.stride,
            1,
            groups=self.groups,
            bias=True,
        ).to(device=device, dtype=dtype)
        self.fused_conv.weight.data.copy_(kernel)
        self.fused_conv.bias.data.copy_(bias)

        del self.branch_3x3, self.branch_1x1

    def fuse_for_inference(self) -> None:
        self.fuse()

    def _fuse_conv_bn(
        self, conv: nn.Conv2d, bn: nn.BatchNorm2d
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w = conv.weight.double()
        mean = bn.running_mean.double()
        var = bn.running_var.double()
        gamma = bn.weight.double()
        beta = bn.bias.double()
        eps = bn.eps
        std = (var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1, 1)
        return (w * t).to(conv.weight.dtype), (beta - mean * gamma / std).to(conv.weight.dtype)


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation with reduced bottleneck."""

    def __init__(self, dim: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class EfficientGlobalAttention(nn.Module):
    """Global attention via learnable global tokens."""

    def __init__(self, dim: int, num_tokens: int = 8, num_heads: int = 4) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.tokens = nn.Parameter(torch.randn(1, num_tokens, dim))
        nn.init.trunc_normal_(self.tokens, std=0.02)

        self.q_tokens = nn.Linear(dim, dim, bias=False)
        self.kv_spatial = nn.Conv2d(dim, dim * 2, 1, bias=False)

        self.q_spatial = nn.Conv2d(dim, dim, 1, groups=num_heads, bias=False)
        self.k_proj_tokens = nn.Linear(dim, dim, bias=False)

        self.proj_out = nn.Conv2d(dim, dim, 1)
        self.norm = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W

        kv = self.kv_spatial(x).reshape(B, 2, C, N).permute(1, 0, 2, 3)
        k_sp, v_sp = kv[0], kv[1]

        k_sp = k_sp.view(B, self.num_heads, self.head_dim, N).transpose(-1, -2)
        v_sp = v_sp.view(B, self.num_heads, self.head_dim, N).transpose(-1, -2)

        q_tok = (
            self.q_tokens(self.tokens)
            .reshape(1, self.num_tokens, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
            .expand(B, -1, -1, -1)
        )

        attn_t2s = (q_tok @ k_sp.transpose(-2, -1)) * self.scale
        tokens_updated = F.softmax(attn_t2s, dim=-1) @ v_sp

        q_sp = (
            self.q_spatial(x)
            .reshape(B, C, N)
            .view(B, self.num_heads, self.head_dim, N)
            .transpose(-1, -2)
        )

        k_tok = (
            self.k_proj_tokens(self.tokens)
            .reshape(1, self.num_tokens, self.num_heads, self.head_dim)
            .permute(0, 2, 1, 3)
            .expand(B, -1, -1, -1)
        )
        v_tok = tokens_updated

        attn_s2t = F.softmax((q_sp @ k_tok.transpose(-2, -1)) * self.scale, dim=-1)
        out = attn_s2t @ v_tok

        out = out.transpose(1, 2).reshape(B, N, C).transpose(1, 2).reshape(B, C, H, W)
        return x + self.norm(self.proj_out(out))


class StripPoolingAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_strip = x.mean(dim=3, keepdim=True)
        w_strip = x.mean(dim=2, keepdim=True)
        gate = self.gate_conv(h_strip + w_strip)
        return x * gate


class GlobalContextBlock(nn.Module):
    """GCNet-style global context."""

    def __init__(self, dim: int, reduction: int = 4) -> None:
        super().__init__()
        self.context_weight = nn.Conv2d(dim, 1, 1)

        hidden = max(dim // reduction, 8)
        self.transform = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        context_mask = self.context_weight(x).view(B, 1, H * W)
        context_mask = F.softmax(context_mask, dim=-1)

        x_flat = x.view(B, C, H * W)
        context = torch.bmm(x_flat, context_mask.transpose(1, 2)).unsqueeze(-1)
        context = self.transform(context)
        return x + context


class MinimalMultiScale(nn.Module):
    """Lightweight multi-scale context with 2 dilation rates."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.branch1 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.branch2 = nn.Conv2d(dim, dim, 3, 1, 2, dilation=2, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.bn(self.branch1(x) + self.branch2(x))


def _pick_groups(in_ch: int, out_ch: int, max_g: int = 4) -> int:
    for g in (max_g, 2, 1):
        if in_ch % g == 0 and out_ch % g == 0:
            return g
    return 1


class MinimalCrossScale(nn.Module):
    def __init__(self, dim_high: int, dim_low: int) -> None:
        super().__init__()
        g_h = _pick_groups(dim_low, dim_high, 4)
        g_l = _pick_groups(dim_high, dim_low, 4)

        self.low_to_high = nn.Conv2d(dim_low, dim_high, 1, groups=g_h, bias=False)
        self.high_to_low = nn.Conv2d(dim_high, dim_low, 1, groups=g_l, bias=False)

    def forward(
        self, x_high: torch.Tensor, x_low: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        low_up = F.interpolate(
            self.low_to_high(x_low), scale_factor=2, mode="nearest"
        )
        high_down = F.avg_pool2d(self.high_to_low(x_high), kernel_size=2, stride=2)
        return x_high + low_up * 0.3, x_low + high_down * 0.3


class LightweightSPPF(nn.Module):
    """SPPF with reduced hidden channels for lightweight deployment."""

    def __init__(self, c1: int, c2: int, k: int = 5) -> None:
        super().__init__()
        c_hidden = c1 // 4
        self.cv1 = ConvBN(c1, c_hidden, 1)
        self.cv2 = ConvBN(c_hidden * 4, c2, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat((x, y1, y2, y3), 1))


class UltraLightFusion(nn.Module):
    def __init__(self, high_ch: int, low_ch: int, out_ch: int) -> None:
        super().__init__()
        g_high = _pick_groups(high_ch, out_ch, 4)
        g_low = _pick_groups(low_ch, out_ch, 4)

        self.proj_high = nn.Conv2d(high_ch, out_ch, 1, groups=g_high, bias=False)
        self.proj_low = nn.Conv2d(low_ch, out_ch, 1, groups=g_low, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x_high: torch.Tensor, x_low: torch.Tensor) -> torch.Tensor:
        x_low = F.interpolate(
            x_low, scale_factor=2, mode="bilinear", align_corners=False
        )
        return self.act(self.bn(self.proj_high(x_high) + self.proj_low(x_low)))


class FastConvexUpsampleUnconstrained(nn.Module):
    """
    ZipDepth's `FastConvexUpsample` WITHOUT the trailing `F.relu(out)` clamp,
    allowing signed continuous layer-order scores while maintaining exact parameter
    compatibility with `zipdepth_base_npu.pth` and `zipdepth_base.pth`.
    """

    def __init__(
        self,
        feat_ch: int,
        edge_ch: int = 8,
        scale: int = 4,
        temperature: float = 1.0,
        use_unfold: bool = True,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.temperature = temperature
        self.use_unfold = use_unfold

        in_ch = feat_ch

        if use_unfold:
            hidden = max(feat_ch // 4, 8)
            self.mask_pred = nn.Sequential(
                nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, 9 * scale * scale, 1),
            )
        else:
            where_hidden = max(in_ch // 2, 8)
            self.where_conv = nn.Sequential(
                nn.Conv2d(in_ch, where_hidden, 1, bias=False),
                nn.BatchNorm2d(where_hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    where_hidden,
                    where_hidden,
                    5,
                    padding=2,
                    groups=where_hidden,
                    bias=False,
                ),
                nn.BatchNorm2d(where_hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(where_hidden, 1, 1, bias=False),
            )

    def forward(self, feat: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        if self.use_unfold:
            return self._forward_unfold(feat, depth)

        S = self.scale
        depth_nn = F.interpolate(depth, scale_factor=S, mode="nearest")
        depth_bi = F.interpolate(
            depth, scale_factor=S, mode="bilinear", align_corners=False
        )

        alpha = self.where_conv(feat)
        alpha = F.interpolate(
            alpha, scale_factor=S, mode="bilinear", align_corners=False
        )
        alpha = torch.sigmoid(alpha)

        out = alpha * depth_nn + (1.0 - alpha) * depth_bi
        # Unconstrained signed score (NO trailing F.relu clamp)
        return out

    def _forward_unfold(self, feat: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        B, _, H, W = depth.shape
        S = self.scale

        mask = self.mask_pred(feat)
        mask = mask.view(B, 9, S * S, H, W)
        mask = F.softmax(mask / self.temperature, dim=1)

        depth_pad = F.pad(depth, (1, 1, 1, 1), mode="replicate")
        neighbors = F.unfold(depth_pad, 3).view(B, 9, 1, H, W)

        up = (mask * neighbors).sum(1)
        up = F.pixel_shuffle(up.view(B, S * S, H, W), S)
        return up


class ZipDepthOrderDecoder(nn.Module):
    def __init__(
        self,
        enc_dims: List[int],
        half_ch: int,
        dec_ch: int,
        half_dec_ch: int = 16,
        upsample_unfold: bool = True,
        use_half_res: bool = True,
    ) -> None:
        super().__init__()
        self.use_half_res = use_half_res
        c1, c2, c3, c4 = enc_dims
        ch4 = dec_ch * 3
        ch3 = dec_ch * 2
        ch2 = int(dec_ch * 1.5)
        ch1 = dec_ch
        self.proj4 = ConvBN(c4, ch4, 1)
        self.fuse3 = UltraLightFusion(c3, ch4, ch3)
        self.fuse2 = UltraLightFusion(c2, ch3, ch2)
        self.fuse1 = UltraLightFusion(c1, ch2, ch1)

        if use_half_res:
            ch_half = half_dec_ch
            self.fuse_half = UltraLightFusion(
                high_ch=half_ch, low_ch=ch1, out_ch=ch_half
            )
            self.head_half = nn.Conv2d(ch_half, 1, 3, padding=1)
            nn.init.kaiming_normal_(
                self.head_half.weight, mode="fan_out", nonlinearity="linear"
            )
            nn.init.zeros_(self.head_half.bias)
            self.convex_up = FastConvexUpsampleUnconstrained(
                feat_ch=ch_half, scale=2, use_unfold=upsample_unfold
            )
        else:
            self.head_direct = nn.Conv2d(ch1, 1, 3, padding=1)
            nn.init.kaiming_normal_(
                self.head_direct.weight, mode="fan_out", nonlinearity="linear"
            )
            nn.init.zeros_(self.head_direct.bias)

    def forward(
        self,
        s_half: torch.Tensor,
        feats: List[torch.Tensor],
        size: Tuple[int, int],
    ) -> torch.Tensor:
        c1, c2, c3, c4 = feats
        f4 = self.proj4(c4)
        f3 = self.fuse3(c3, f4)
        f2 = self.fuse2(c2, f3)
        f1 = self.fuse1(c1, f2)

        if self.use_half_res:
            f_half = self.fuse_half(s_half, f1)
            depth_half = self.head_half(f_half)
            depth = self.convex_up(f_half, depth_half)
        else:
            depth_lr = self.head_direct(f1)
            depth = F.interpolate(
                depth_lr, scale_factor=4, mode="bilinear", align_corners=False
            )

        return depth

    def fuse(self) -> None:
        pass


class ZipDepthEncoder(nn.Module):
    def __init__(
        self,
        in_ch: int,
        dims: List[int],
        depths: List[int],
        num_heads: int = 4,
        use_global: bool = True,
        global_mode: str = "balanced",
    ) -> None:
        super().__init__()
        self.dims = dims
        self.use_global = use_global
        self.global_mode = global_mode

        self.stem_half = ConvBN(in_ch, dims[0] // 2, k=3, s=2)
        self.stem_quarter = ConvBN(dims[0] // 2, dims[0], k=3, s=2)

        self.stage1 = nn.Sequential(
            *[QARepBlock(dims[0], dims[0]) for _ in range(depths[0])]
        )

        self.down2 = QARepBlock(dims[0], dims[1], stride=2)
        stage2_blocks: List[nn.Module] = []
        for i in range(depths[1]):
            stage2_blocks.append(QARepBlock(dims[1], dims[1]))
            if i == depths[1] - 1:
                stage2_blocks.append(MinimalMultiScale(dims[1]))
                if use_global and global_mode in ["balanced", "full"]:
                    stage2_blocks.append(StripPoolingAttention(dims[1]))
        self.stage2 = nn.Sequential(*stage2_blocks)

        self.down3 = QARepBlock(dims[1], dims[2], stride=2)
        stage3_blocks: List[nn.Module] = []
        for i in range(depths[2]):
            stage3_blocks.append(QARepBlock(dims[2], dims[2]))
            if i == depths[2] - 1:
                stage3_blocks.append(ChannelAttention(dims[2], reduction=8))
                if use_global:
                    stage3_blocks.append(GlobalContextBlock(dims[2]))
        self.stage3 = nn.Sequential(*stage3_blocks)

        self.down4 = QARepBlock(dims[2], dims[3], stride=2)
        stage4_blocks: List[nn.Module] = []
        for i in range(depths[3]):
            stage4_blocks.append(QARepBlock(dims[3], dims[3]))
        if use_global and global_mode == "full":
            stage4_blocks.append(
                EfficientGlobalAttention(dims[3], num_tokens=8, num_heads=num_heads)
            )
        self.stage4 = nn.Sequential(*stage4_blocks)

        self.spp = LightweightSPPF(dims[3], dims[3])
        self.cross_scale = MinimalCrossScale(dims[2], dims[3])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        s_half = self.stem_half(x)
        s_quarter = self.stem_quarter(s_half)

        s1 = self.stage1(s_quarter)
        s2 = self.stage2(self.down2(s1))
        s3 = self.stage3(self.down3(s2))
        s4 = self.stage4(self.down4(s3))

        s4 = self.spp(s4)
        s3, s4 = self.cross_scale(s3, s4)

        return s_half, [s1, s2, s3, s4]

    def fuse(self) -> None:
        for m in self.modules():
            if m is not self and hasattr(m, "fuse") and callable(m.fuse):
                m.fuse()


class ZipDepthOrderStudent(nn.Module):
    """
    Official ZipDepth (`base`) student adapted for continuous SVG layer
    ordering (`larger = visually above`, unconstrained signed output).
    """

    def __init__(
        self,
        variant: str = "base",
        global_mode: str = "balanced",
        width_mult: float = 1.0,
        upsample_unfold: bool = False,
        pretrained_path: Optional[str | Path] = None,
        reinit_head: bool = False,
    ) -> None:
        super().__init__()
        cfg = MODEL_CONFIGS.get(variant, MODEL_CONFIGS["base"])
        dims = [max(8, int(round(d * width_mult))) for d in cfg["dims"]]
        dec_ch = max(8, int(round(cfg["dec_ch"] * width_mult)))
        half_dec_ch = max(8, int(round(cfg["half_dec_ch"] * width_mult)))

        self.variant = variant
        self.global_mode = global_mode
        self.width_mult = width_mult
        self.upsample_unfold = upsample_unfold

        use_global = cfg.get("use_global", True) and global_mode != "none"

        self.encoder = ZipDepthEncoder(
            in_ch=3,
            dims=dims,
            depths=cfg["depths"],
            num_heads=cfg.get("heads", 4),
            use_global=use_global,
            global_mode=global_mode,
        )

        self.decoder = ZipDepthOrderDecoder(
            enc_dims=dims,
            half_ch=dims[0] // 2,
            dec_ch=dec_ch,
            half_dec_ch=half_dec_ch,
            upsample_unfold=upsample_unfold,
        )

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        self.apply(self._init_weights)
        if hasattr(self.decoder, "head_half") and self.decoder.head_half.bias is not None:
            nn.init.zeros_(self.decoder.head_half.bias)

        if pretrained_path is not None and Path(pretrained_path).is_file():
            self.load_pretrained_zipdepth(Path(pretrained_path), reinit_head=reinit_head)
        elif reinit_head:
            self.reinitialize_head()

    @property
    def norm_mean(self) -> torch.Tensor:
        return self.mean

    @property
    def norm_std(self) -> torch.Tensor:
        return self.std

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def reinitialize_head(self) -> None:
        """Re-initialize final depth projection head and convex upsample mask/where layer."""
        if hasattr(self.decoder, "head_half"):
            nn.init.kaiming_normal_(
                self.decoder.head_half.weight, mode="fan_out", nonlinearity="linear"
            )
            if self.decoder.head_half.bias is not None:
                nn.init.zeros_(self.decoder.head_half.bias)
        if hasattr(self.decoder, "convex_up"):
            cu = self.decoder.convex_up
            last_conv = cu.mask_pred[-1] if cu.use_unfold else cu.where_conv[-1]
            if isinstance(last_conv, nn.Conv2d):
                nn.init.normal_(last_conv.weight, mean=0.0, std=0.01)
                if last_conv.bias is not None:
                    nn.init.zeros_(last_conv.bias)

    def load_pretrained_zipdepth(self, ckpt_path: Path, reinit_head: bool = False) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        cleaned: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            clean_k = k[len("module.") :] if k.startswith("module.") else k
            cleaned[clean_k] = v
        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        non_buffer_missing = [k for k in missing if k not in ("mean", "std")]
        if non_buffer_missing:
            raise RuntimeError(
                f"Missing keys loading ZipDepth checkpoint {ckpt_path}: {non_buffer_missing[:10]}"
            )
        if reinit_head:
            self.reinitialize_head()

    def is_unfused(self) -> bool:
        """Verify that QARepBlock training branches are still unfused."""
        for m in self.modules():
            if isinstance(m, QARepBlock):
                if m.fused or not hasattr(m, "branch_3x3") or not hasattr(m, "branch_1x1"):
                    return False
        return True

    def fuse_for_inference(self) -> "ZipDepthOrderStudent":
        """Fuse all QARepBlock multi-branch convolutions into single 3x3 convs for deployment."""
        self.eval()
        self.encoder.fuse()
        self.decoder.fuse()
        return self

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, rgb: torch.Tensor, normalize_input: bool = True) -> torch.Tensor:
        """
        Args:
            rgb: `(B, 3, H, W)` float tensor in `[0, 1]` (or `[0, 255]`).
            normalize_input: If True, applies ImageNet mean/std normalization.
        Returns:
            `score_map`: `(B, 1, H, W)` continuous signed score map (`larger = above`).
        """
        x = rgb
        H, W = x.shape[2], x.shape[3]
        if normalize_input:
            if x.dtype == torch.uint8:
                x = x.float() * (1.0 / 255.0)
            mean = self.mean.to(device=x.device, dtype=x.dtype)
            std = self.std.to(device=x.device, dtype=x.dtype)
            x = (x - mean) / std
        s_half, enc_feats = self.encoder(x)
        return self.decoder(s_half, enc_feats, (H, W))

    @torch.no_grad()
    def predict_in_source_coords(
        self,
        rgb_source: np.ndarray,
        target_size: int = 384,
        pad_rgb: Tuple[int, int, int] = (255, 255, 255),
        device: Optional[torch.device] = None,
    ) -> Tuple[np.ndarray, LetterboxTransform]:
        """
        Prediction contract (Section 3):
        1. Letterboxes `rgb_source` `(H_src, W_src, 3)` to `(target_size, target_size)`.
        2. Runs the student to predict one continuous score per pixel (`larger = above`).
        3. Un-letterboxes the score map back to `(H_src, W_src)` and returns
           `(score_source, transform)`.
        """
        if device is None:
            device = next(self.parameters()).device
        lb_rgb, content_mask, transform = letterbox_rgb(
            rgb_source, target_size=target_size, pad_rgb=pad_rgb
        )
        x = (
            torch.from_numpy(lb_rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )
        pred_lb = self.forward(x, normalize_input=True)[0, 0].detach().cpu().numpy()

        if content_mask.any():
            vals = pred_lb[content_mask]
            mu = float(vals.mean())
            sigma = max(float(vals.std()), 1e-4)
            pred_lb = (pred_lb - mu) / sigma

        score_src = unletterbox_score_map(pred_lb, transform)
        return score_src, transform

    @torch.no_grad()
    def predict_native_aspect(
        self,
        rgb_source: np.ndarray,
        max_long_side: Optional[int] = None,
        multiple_of: int = 32,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """
        Arbitrary-resolution, native-aspect-ratio fully-convolutional inference:
        Because `ZipDepthOrderStudent` uses convolutional strides up to 32x, adaptive
        `StripPoolingAttention` / `ChannelAttention` / `GlobalContextBlock`, and exact 2x
        upsampling in `MinimalCrossScale`, `UltraLightFusion`, and `FastConvexUpsampleUnconstrained`,
        it natively accepts ANY `(H, W)` divisible by 32 without square letterbox squashing!

        1. Optionally scales the longer dimension to `max_long_side` while preserving aspect ratio.
        2. Pads right/bottom by `0..31` pixels (`mode="replicate"`) so `(H_pad, W_pad)` is a multiple of 32.
        3. Runs a single forward pass, crops out the padding, normalizes to zero mean / unit std,
           and resizes back to `(H_src, W_src)` if `max_long_side` was used.
        """
        if device is None:
            device = next(self.parameters()).device
        H_src, W_src = int(rgb_source.shape[0]), int(rgb_source.shape[1])
        x = (
            torch.from_numpy(rgb_source)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )
        if max_long_side is not None and max(H_src, W_src) != max_long_side:
            scale = float(max_long_side) / float(max(H_src, W_src))
            H_work = max(multiple_of, int(round(H_src * scale)))
            W_work = max(multiple_of, int(round(W_src * scale)))
            x = F.interpolate(x, size=(H_work, W_work), mode="bilinear", align_corners=False)
        else:
            H_work, W_work = H_src, W_src

        pad_h = (multiple_of - (H_work % multiple_of)) % multiple_of
        pad_w = (multiple_of - (W_work % multiple_of)) % multiple_of
        if pad_h > 0 or pad_w > 0:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        else:
            x_pad = x

        pred_pad = self.forward(x_pad, normalize_input=True)
        pred_work = pred_pad[:, :, :H_work, :W_work]
        if (H_work, W_work) != (H_src, W_src):
            pred_src = F.interpolate(
                pred_work, size=(H_src, W_src), mode="bilinear", align_corners=False
            )[0, 0]
        else:
            pred_src = pred_work[0, 0]

        mu = pred_src.mean()
        sigma = torch.clamp(pred_src.std(), min=1e-4)
        pred_norm = (pred_src - mu) / sigma
        return pred_norm.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def predict_patchified_inkvec(
        self,
        rgb_source: np.ndarray,
        tile_size: int = 384,
        overlap: int = 96,
        global_anchor_size: int = 384,
        device: Optional[torch.device] = None,
    ) -> np.ndarray:
        """
        Arbitrary-resolution overlapping patchified inference with global canvas anchoring:
        - Solves the fundamental scale/shift ambiguity of independent patches in relative
          depth/order prediction by first running a fast coarse native-aspect global pass
          (`global_anchor_size=384`) to establish the global reference frame $S_{\\text{global}}$.
        - Extracts overlapping `tile_size x tile_size` (`384x384`) high-resolution tiles
          across `(H_src, W_src)`, runs all tiles in a single batched GPU pass, aligns each
          tile's local prediction $\\hat{S}_p$ to $S_{\\text{global}}$ via closed-form least-squares
          affine matching ($a_p \\hat{S}_p + b_p$, $a_p \\ge 0.1$), and blends all tiles with a 2D
          raised-cosine (Hann) window!
        """
        if device is None:
            device = next(self.parameters()).device
        H_src, W_src = int(rgb_source.shape[0]), int(rgb_source.shape[1])
        if H_src <= tile_size and W_src <= tile_size:
            return self.predict_native_aspect(rgb_source, max_long_side=None, device=device)

        # 1. Global coarse anchor map (preserves long-range ordering across disjoint regions)
        s_global_np = self.predict_native_aspect(
            rgb_source, max_long_side=global_anchor_size, device=device
        )
        s_global = torch.from_numpy(s_global_np).to(device=device, dtype=torch.float32)

        # 2. Compute overlapping tile coordinates covering (H_src, W_src)
        stride = max(32, tile_size - overlap)

        def _grid_starts(length: int, t_size: int, step: int) -> List[int]:
            if length <= t_size:
                return [0]
            starts = list(range(0, length - t_size, step))
            if not starts or starts[-1] + t_size < length:
                starts.append(length - t_size)
            return starts

        y_starts = _grid_starts(H_src, tile_size, stride)
        x_starts = _grid_starts(W_src, tile_size, stride)

        x_full = (
            torch.from_numpy(rgb_source)
            .permute(2, 0, 1)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )

        tiles: List[torch.Tensor] = []
        coords: List[Tuple[int, int]] = []
        for y0 in y_starts:
            for x0 in x_starts:
                tiles.append(x_full[:, y0 : y0 + tile_size, x0 : x0 + tile_size])
                coords.append((y0, x0))

        batch_tiles = torch.stack(tiles, dim=0)  # (N_tiles, 3, tile_size, tile_size)
        pred_tiles = self.forward(batch_tiles, normalize_input=True)[:, 0].float()

        # 3. 2D raised-cosine (Hann) blending window
        wy = 0.5 - 0.5 * torch.cos(
            2.0 * torch.pi * (torch.arange(tile_size, device=device, dtype=torch.float32) + 0.5) / float(tile_size)
        )
        wx = 0.5 - 0.5 * torch.cos(
            2.0 * torch.pi * (torch.arange(tile_size, device=device, dtype=torch.float32) + 0.5) / float(tile_size)
        )
        win2d = torch.clamp(wy[:, None] * wx[None, :], min=1e-3)

        accum_score = torch.zeros((H_src, W_src), device=device, dtype=torch.float32)
        accum_weight = torch.zeros((H_src, W_src), device=device, dtype=torch.float32)

        for idx, (y0, x0) in enumerate(coords):
            p_tile = pred_tiles[idx]
            g_tile = s_global[y0 : y0 + tile_size, x0 : x0 + tile_size]
            p_mu = p_tile.mean()
            g_mu = g_tile.mean()
            p_centered = p_tile - p_mu
            g_centered = g_tile - g_mu
            p_var = (p_centered * p_centered).mean()
            cov = (p_centered * g_centered).mean()
            scale_a = torch.clamp(cov / torch.clamp(p_var, min=1e-5), min=0.1, max=10.0)
            shift_b = g_mu - scale_a * p_mu
            aligned_tile = scale_a * p_tile + shift_b

            accum_score[y0 : y0 + tile_size, x0 : x0 + tile_size] += aligned_tile * win2d
            accum_weight[y0 : y0 + tile_size, x0 : x0 + tile_size] += win2d

        stitched = accum_score / torch.clamp(accum_weight, min=1e-6)
        # Blend 80% high-res stitched detail + 20% global anchor for long-range consistency
        final_map = 0.80 * stitched + 0.20 * s_global
        mu = final_map.mean()
        sigma = torch.clamp(final_map.std(), min=1e-4)
        final_map = (final_map - mu) / sigma
        return final_map.detach().cpu().numpy().astype(np.float32)

