#!/usr/bin/env python3
"""
render_labels.py — Independent SVG Renderer, 4x Supersampled Coverage/Ownership
Label Generator, and Single-Pass Nested-SVG Full-Mask Atlas Extractor.

Implements Sections 3, 4.1, and 4.2 of the Illustrator's Depth -> ZipDepth Handoff:
  - Letterboxes arbitrary-aspect SVGs or RGB rasters into 384x384 (or 512x512)
    with recorded resize/padding transform and `padding_valid_mask`.
  - Renders RGB at 4x target resolution (1536x1536) and box-downsamples in
    premultiplied-alpha space onto varied backgrounds while preserving `alpha`.
  - Extracts `owner_id` via 4x supersampled ID rendering + subpixel mode pooling
    (never bilinear interpolation).
  - Extracts `valid_mask` excluding padding, background, and uncertain antialias
    transitions (preserving high-coverage pixels for very thin shapes).
  - Extracts exact per-operation `full_masks` (before occlusion) in a single-pass
    nested-<svg> tile atlas, faithfully handling compound paths with holes,
    fill-rule, strokes, and ancestor transform chains.
"""
from __future__ import annotations

import copy
import hashlib
import io
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from lxml import etree
from PIL import Image

from prepare_svgs import (
    DRAWABLE_TAGS,
    SKIP_CONTAINER_TAGS,
    SVG_NS,
    XLINK_HREF,
    extract_paint_operations,
    get_effective_attr,
    local_tag,
    parse_style_dict,
)

RENDERER_VERSION = "1.0.0"
BG_SENTINEL = 65535
NUM_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")

VARIED_BACKGROUNDS: List[Tuple[int, int, int]] = [
    (255, 255, 255),  # Pure white
    (244, 245, 247),  # Cool light gray
    (250, 246, 238),  # Warm cream
    (34, 38, 44),     # Dark charcoal
    (18, 20, 24),     # Near black
    (128, 132, 138),  # Neutral mid-gray
    (232, 242, 252),  # Soft sky tint
    (248, 236, 242),  # Soft rose tint
]


@dataclass
class RenderConfig:
    target_size: int = 384
    supersample: int = 4
    bg_mode: str = "contrast"  # "white", "contrast", or "random"
    max_ops: int = 64
    min_interior_agreement: float = 0.875


@dataclass
class LetterboxTransform:
    target_h: int
    target_w: int
    vb_x: float
    vb_y: float
    vb_w: float
    vb_h: float
    scale: float
    content_h: int
    content_w: int
    pad_top: int
    pad_left: int
    source_h: Optional[int] = None
    source_w: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_h": self.target_h,
            "target_w": self.target_w,
            "vb_x": self.vb_x,
            "vb_y": self.vb_y,
            "vb_w": self.vb_w,
            "vb_h": self.vb_h,
            "scale": self.scale,
            "content_h": self.content_h,
            "content_w": self.content_w,
            "pad_top": self.pad_top,
            "pad_left": self.pad_left,
            "source_h": self.source_h,
            "source_w": self.source_w,
        }


@dataclass
class RenderedRecord:
    source_id: str
    family_id: str
    split: str
    source_hash: str
    renderer_version: str
    render_seed: int
    num_ops: int
    rgb: np.ndarray                 # (H, W, 3) uint8
    alpha: np.ndarray               # (H, W) float32
    padding_valid_mask: np.ndarray  # (H, W) bool
    full_masks: np.ndarray          # (K, H, W) bool
    visible_masks: np.ndarray       # (K, H, W) bool
    owner_id: np.ndarray            # (H, W) int32
    valid_mask: np.ndarray          # (H, W) bool
    source_order: List[int]
    letterbox_transform: Dict[str, Any]
    peel_depth: int = 0
    peeled_op_indices: Optional[List[int]] = None

    def __getitem__(self, key: str) -> Any:
        if key == "n_operations":
            return self.num_ops
        return getattr(self, key)


def letterbox_rgb(
    rgb_source: np.ndarray,
    target_size: int = 384,
    pad_rgb: Tuple[int, int, int] = (255, 255, 255),
) -> Tuple[np.ndarray, np.ndarray, LetterboxTransform]:
    """
    Letterboxes a source RGB image `(H_src, W_src, 3)` uint8 into `(target_size, target_size, 3)`,
    returning `(letterboxed_rgb, padding_valid_mask, LetterboxTransform)`.
    """
    src_h, src_w = int(rgb_source.shape[0]), int(rgb_source.shape[1])
    scale = min(float(target_size) / max(src_w, 1), float(target_size) / max(src_h, 1))
    content_w = max(1, min(target_size, int(round(src_w * scale))))
    content_h = max(1, min(target_size, int(round(src_h * scale))))
    pad_left = (target_size - content_w) // 2
    pad_top = (target_size - content_h) // 2

    pil_src = Image.fromarray(rgb_source.astype(np.uint8), mode="RGB")
    if (content_h, content_w) != (src_h, src_w):
        pil_res = pil_src.resize((content_w, content_h), resample=Image.BILINEAR)
    else:
        pil_res = pil_src

    canvas = np.broadcast_to(
        np.array(pad_rgb, dtype=np.uint8).reshape(1, 1, 3),
        (target_size, target_size, 3),
    ).copy()
    canvas[pad_top : pad_top + content_h, pad_left : pad_left + content_w] = np.asarray(pil_res, dtype=np.uint8)

    content_mask = np.zeros((target_size, target_size), dtype=bool)
    content_mask[pad_top : pad_top + content_h, pad_left : pad_left + content_w] = True

    transform = LetterboxTransform(
        target_h=target_size,
        target_w=target_size,
        vb_x=0.0,
        vb_y=0.0,
        vb_w=float(src_w),
        vb_h=float(src_h),
        scale=scale,
        content_h=content_h,
        content_w=content_w,
        pad_top=pad_top,
        pad_left=pad_left,
        source_h=src_h,
        source_w=src_w,
    )
    return canvas, content_mask, transform


def unletterbox_score_map(
    score_map: np.ndarray,
    transform: Dict[str, Any] | LetterboxTransform,
    source_h: Optional[int] = None,
    source_w: Optional[int] = None,
) -> np.ndarray:
    """Crops out letterbox padding and resizes the continuous score map back to source coordinates."""
    t = transform.to_dict() if isinstance(transform, LetterboxTransform) else transform
    pt, pl = int(t["pad_top"]), int(t["pad_left"])
    ch, cw = int(t["content_h"]), int(t["content_w"])
    cropped = score_map[pt : pt + ch, pl : pl + cw]
    out_h = source_h or t.get("source_h") or max(1, int(round(t["vb_h"])))
    out_w = source_w or t.get("source_w") or max(1, int(round(t["vb_w"])))
    if (ch, cw) == (out_h, out_w):
        return cropped.copy()
    im = Image.fromarray(cropped.astype(np.float32), mode="F")
    im_resized = im.resize((out_w, out_h), resample=Image.BILINEAR)
    return np.asarray(im_resized, dtype=np.float32)


def resize_owner_id_nearest(
    owner_id: np.ndarray,
    valid_mask_or_new_h: np.ndarray | int,
    target_hw: Optional[Tuple[int, int] | int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resizes integer `owner_id` map using nearest-neighbor interpolation ONLY (never bilinear),
    and masks out ambiguous 1-px boundary transitions where neighboring pixels disagree.

    Supports both:
      - `resize_owner_id_nearest(owner_id, valid_mask, (new_h, new_w))` -> `(resized_id, resized_valid_mask)`
      - `resize_owner_id_nearest(owner_id, new_h, new_w)` -> `(resized_id, clean_non_boundary_mask)`
    """
    H, W = owner_id.shape
    if isinstance(valid_mask_or_new_h, np.ndarray):
        in_valid = valid_mask_or_new_h.astype(bool)
        assert isinstance(target_hw, tuple)
        new_h, new_w = int(target_hw[0]), int(target_hw[1])
    else:
        in_valid = np.ones((H, W), dtype=bool)
        new_h = int(valid_mask_or_new_h)
        new_w = int(target_hw)  # type: ignore[arg-type]

    if (H, W) == (new_h, new_w):
        resized = owner_id.copy().astype(np.int32)
        res_valid = in_valid.copy()
    else:
        ys = np.clip((np.arange(new_h) * H / new_h).astype(np.int64), 0, H - 1)
        xs = np.clip((np.arange(new_w) * W / new_w).astype(np.int64), 0, W - 1)
        resized = owner_id[ys[:, None], xs[None, :]].astype(np.int32)
        res_valid = in_valid[ys[:, None], xs[None, :]].astype(bool)

    pad = np.pad(resized, ((1, 1), (1, 1)), mode="edge")
    ambig = (
        (resized != pad[:-2, 1:-1])
        | (resized != pad[2:, 1:-1])
        | (resized != pad[1:-1, :-2])
        | (resized != pad[1:-1, 2:])
    )
    clean_valid = res_valid & (~ambig)
    return resized, clean_valid


def _parse_svg_length(val: Optional[str], default: float = 256.0) -> float:
    if not val:
        return default
    m = NUM_RE.search(str(val))
    return float(m.group(0)) if m else default


def get_svg_viewbox(root: etree._Element, default_size: int = 256) -> Tuple[float, float, float, float]:
    vb = root.get("viewBox") or root.get("viewbox")
    if vb:
        nums = [float(x) for x in NUM_RE.findall(vb)]
        if len(nums) >= 4 and nums[2] > 1e-4 and nums[3] > 1e-4:
            return nums[0], nums[1], nums[2], nums[3]
    w = _parse_svg_length(root.get("width"), float(default_size))
    h = _parse_svg_length(root.get("height"), float(default_size))
    if w <= 1e-4:
        w = float(default_size)
    if h <= 1e-4:
        h = float(default_size)
    return 0.0, 0.0, w, h


def compute_letterbox_transform(root: etree._Element, target_size: int = 384) -> LetterboxTransform:
    vb_x, vb_y, vb_w, vb_h = get_svg_viewbox(root, default_size=target_size)
    scale = min(target_size / max(vb_w, 1e-4), target_size / max(vb_h, 1e-4))
    content_w = max(1, min(target_size, int(round(vb_w * scale))))
    content_h = max(1, min(target_size, int(round(vb_h * scale))))
    pad_left = (target_size - content_w) // 2
    pad_top = (target_size - content_h) // 2
    return LetterboxTransform(
        target_h=target_size,
        target_w=target_size,
        vb_x=vb_x,
        vb_y=vb_y,
        vb_w=vb_w,
        vb_h=vb_h,
        scale=scale,
        content_h=content_h,
        content_w=content_w,
        pad_top=pad_top,
        pad_left=pad_left,
    )


def _ancestor_transform_chain(root: etree._Element, elem: etree._Element) -> str:
    node = elem.getparent()
    chain: List[str] = []
    while node is not None and node is not root:
        xf = node.get("transform")
        if xf:
            chain.append(xf)
        node = node.getparent()
    chain.reverse()
    return " ".join(chain)


def _ancestor_clip_and_fill_attrs(root: etree._Element, elem: etree._Element) -> Dict[str, str]:
    inherited: Dict[str, str] = {}
    for key in (
        "fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin",
        "stroke-miterlimit", "stroke-dasharray", "stroke-dashoffset",
        "fill-rule", "clip-rule", "clip-path",
    ):
        val = get_effective_attr(elem, key)
        if val is not None:
            inherited[key] = val
    return inherited


def _resolve_use_element(root: etree._Element, elem: etree._Element) -> Optional[etree._Element]:
    href = elem.get(XLINK_HREF) or elem.get("href")
    if not href or not href.startswith("#"):
        return None
    target_id = href[1:]
    for cand in root.iter():
        if cand.get("id") == target_id and cand is not elem:
            return copy.deepcopy(cand)
    return None


def _recolor_element_flat(elem: etree._Element, flat_color: str, inherited: Dict[str, str], crisp: bool = True):
    for node in elem.iter():
        tag = local_tag(node.tag)
        if not tag:
            continue
        style_map = parse_style_dict(node.get("style"))
        if "style" in node.attrib:
            del node.attrib["style"]

        fr = node.get("fill-rule") or style_map.get("fill-rule") or inherited.get("fill-rule")
        if fr:
            node.set("fill-rule", fr)

        for k in ("opacity", "fill-opacity", "stroke-opacity", "filter"):
            if k in node.attrib:
                del node.attrib[k]

        if crisp:
            node.set("shape-rendering", "crispEdges")

        if tag in DRAWABLE_TAGS and tag != "use":
            eff_fill = node.get("fill") or style_map.get("fill") or inherited.get("fill", "#000000")
            eff_stroke = node.get("stroke") or style_map.get("stroke") or inherited.get("stroke", "none")

            has_fill = eff_fill is not None and eff_fill.strip().lower() != "none"
            has_stroke = eff_stroke is not None and eff_stroke.strip().lower() != "none"

            if not has_fill and not has_stroke:
                has_fill = True

            node.set("fill", flat_color if has_fill else "none")
            if has_stroke:
                node.set("stroke", flat_color)
                for sk in ("stroke-width", "stroke-linecap", "stroke-linejoin", "stroke-miterlimit", "stroke-dasharray"):
                    sv = node.get(sk) or style_map.get(sk) or inherited.get(sk)
                    if sv:
                        node.set(sk, sv)
            else:
                node.set("stroke", "none")


def _id_to_rgb(idx: int) -> Tuple[int, int, int]:
    return (idx >> 8) & 0xFF, idx & 0xFF, 0


_SVG_ENGINE_OVERRIDE: Optional[str] = None
_VELLO_DEVICE_OVERRIDE: Optional[str] = None


def set_svg_engine(engine: Optional[str] = "vello", device: Optional[str] = "gpu") -> None:
    """Configure the SVG engine (`'vello'` default or `'legacy'`) and device (`'gpu'` default or `'cpu'`)."""
    global _SVG_ENGINE_OVERRIDE, _VELLO_DEVICE_OVERRIDE
    _SVG_ENGINE_OVERRIDE = engine
    _VELLO_DEVICE_OVERRIDE = device


def _get_native_inkvec():
    try:
        from inkvec import _inkvec  # type: ignore
        if hasattr(_inkvec, "_render_svg_rgba"):
            return _inkvec
    except Exception:
        pass
    return None


def _resolve_engine_and_device(
    engine: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[str, str]:
    import os
    eng = (
        engine
        or _SVG_ENGINE_OVERRIDE
        or os.environ.get("INKVEC_SVG_ENGINE", "vello")
    ).strip().lower()
    if eng == "resvg":
        eng = "legacy"
    if eng not in ("vello", "legacy"):
        eng = "vello"

    dev = (
        device
        or _VELLO_DEVICE_OVERRIDE
        or os.environ.get("INKVEC_VELLO_DEVICE", "gpu")
    ).strip().lower()
    if dev in ("auto", "default"):
        dev = "gpu"
    if dev not in ("gpu", "cpu"):
        dev = "gpu"
    return eng, dev


def _render_svg_bytes_rgba(
    svg_bytes: bytes,
    width: int,
    height: int,
    crisp: bool = False,
    engine: Optional[str] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    eng, dev = _resolve_engine_and_device(engine, device)
    native = _get_native_inkvec()
    if native is not None:
        try:
            svg_str = svg_bytes.decode("utf-8", errors="ignore")
            raw = native._render_svg_rgba(
                svg_str, int(width), int(height), eng, dev, bool(crisp), None
            )
            return np.frombuffer(raw, dtype=np.uint8).reshape((int(height), int(width), 4)).copy()
        except Exception:
            pass
    try:
        import resvg_py
        sr = "crisp_edges" if crisp else "geometric_precision"
        png = resvg_py.svg_to_bytes(
            svg_string=svg_bytes.decode("utf-8", errors="ignore"),
            width=width,
            height=height,
            skip_system_fonts=True,
            shape_rendering=sr,
        )
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), dtype=np.uint8)
    except Exception:
        pass
    import cairosvg
    png = cairosvg.svg2png(bytestring=svg_bytes, output_width=width, output_height=height)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), dtype=np.uint8)


def _render_svg_bytes_rgb(
    svg_bytes: bytes,
    width: int,
    height: int,
    bg_rgb: Tuple[int, int, int] = (255, 255, 255),
    crisp: bool = False,
    engine: Optional[str] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    eng, dev = _resolve_engine_and_device(engine, device)
    native = _get_native_inkvec()
    if native is not None:
        try:
            svg_str = svg_bytes.decode("utf-8", errors="ignore")
            bg = (int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]), 255)
            raw = native._render_svg_rgba(
                svg_str, int(width), int(height), eng, dev, bool(crisp), bg
            )
            rgba = np.frombuffer(raw, dtype=np.uint8).reshape((int(height), int(width), 4))
            return rgba[..., :3].copy()
        except Exception:
            pass
    bg_str = f"rgb({bg_rgb[0]},{bg_rgb[1]},{bg_rgb[2]})"
    try:
        import resvg_py
        sr = "crisp_edges" if crisp else "geometric_precision"
        png = resvg_py.svg_to_bytes(
            svg_string=svg_bytes.decode("utf-8", errors="ignore"),
            background=bg_str,
            width=width,
            height=height,
            skip_system_fonts=True,
            shape_rendering=sr,
        )
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.uint8)
    except Exception:
        pass
    import cairosvg
    png = cairosvg.svg2png(bytestring=svg_bytes, output_width=width, output_height=height, background_color=bg_str)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.uint8)


def downsample_rgba_premultiplied(rgba_u8: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return rgba_u8.astype(np.float32) / 255.0
    H, W = rgba_u8.shape[:2]
    h, w = H // factor, W // factor
    f = rgba_u8[: h * factor, : w * factor].astype(np.float32) / 255.0
    a = f[..., 3:4]
    premult = np.concatenate([f[..., :3] * a, a], axis=2)
    pooled = premult.reshape(h, factor, w, factor, 4).mean(axis=(1, 3))
    a_out = pooled[..., 3:4]
    rgb_out = np.where(a_out > 1e-5, pooled[..., :3] / np.maximum(a_out, 1e-5), 0.0)
    return np.concatenate([np.clip(rgb_out, 0.0, 1.0), np.clip(a_out, 0.0, 1.0)], axis=2).astype(np.float32)


def _build_wrapped_operation_node(root: etree._Element, elem: etree._Element,
                                  flat_color: Optional[str] = None,
                                  crisp: bool = True) -> Optional[etree._Element]:
    inherited = _ancestor_clip_and_fill_attrs(root, elem)
    xform_parts: List[str] = []
    anc_xf = _ancestor_transform_chain(root, elem)
    if anc_xf:
        xform_parts.append(anc_xf)

    if local_tag(elem.tag) == "use":
        own_xf = elem.get("transform")
        if own_xf:
            xform_parts.append(own_xf)
        ux, uy = elem.get("x"), elem.get("y")
        if ux or uy:
            xform_parts.append(f"translate({ux or 0},{uy or 0})")
        payload = _resolve_use_element(root, elem)
        if payload is None:
            return None
    else:
        payload = copy.deepcopy(elem)

    if flat_color is not None:
        _recolor_element_flat(payload, flat_color=flat_color, inherited=inherited, crisp=crisp)

    g = etree.Element(f"{{{SVG_NS}}}g")
    if xform_parts:
        g.set("transform", " ".join(xform_parts))
    if inherited.get("clip-path"):
        g.set("clip-path", inherited["clip-path"])
    g.append(payload)
    return g


def build_id_colored_svg_bytes(root: etree._Element, ops: List[etree._Element],
                               vb: Tuple[float, float, float, float]) -> bytes:
    new_root = etree.Element(f"{{{SVG_NS}}}svg", nsmap=root.nsmap)
    new_root.set("viewBox", f"{vb[0]} {vb[1]} {vb[2]} {vb[3]}")
    new_root.set("shape-rendering", "crispEdges")

    for child in root:
        if local_tag(child.tag) == "defs":
            new_root.append(copy.deepcopy(child))

    for idx, elem in enumerate(ops):
        r, g_col, b = _id_to_rgb(idx)
        node = _build_wrapped_operation_node(root, elem, flat_color=f"rgb({r},{g_col},{b})", crisp=True)
        if node is not None:
            new_root.append(node)

    return etree.tostring(new_root)


def render_full_masks_atlas(
    root: etree._Element,
    ops: List[etree._Element],
    lbox: LetterboxTransform,
) -> np.ndarray:
    K = len(ops)
    H, W = lbox.target_h, lbox.target_w
    if K == 0:
        return np.zeros((0, H, W), dtype=bool)

    cols = max(1, int(math.ceil(math.sqrt(K))))
    rows = int(math.ceil(K / cols))
    tw, th = lbox.content_w, lbox.content_h
    atlas_w, atlas_h = cols * tw, rows * th

    atlas_root = etree.Element(f"{{{SVG_NS}}}svg", nsmap=root.nsmap)
    atlas_root.set("width", str(atlas_w))
    atlas_root.set("height", str(atlas_h))
    atlas_root.set("viewBox", f"0 0 {atlas_w} {atlas_h}")
    atlas_root.set("shape-rendering", "crispEdges")

    for child in root:
        if local_tag(child.tag) == "defs":
            atlas_root.append(copy.deepcopy(child))

    vb_str = f"{lbox.vb_x} {lbox.vb_y} {lbox.vb_w} {lbox.vb_h}"
    for k, elem in enumerate(ops):
        r_idx, c_idx = divmod(k, cols)
        sub_svg = etree.SubElement(atlas_root, f"{{{SVG_NS}}}svg")
        sub_svg.set("x", str(c_idx * tw))
        sub_svg.set("y", str(r_idx * th))
        sub_svg.set("width", str(tw))
        sub_svg.set("height", str(th))
        sub_svg.set("viewBox", vb_str)
        sub_svg.set("shape-rendering", "crispEdges")
        wrapped = _build_wrapped_operation_node(root, elem, flat_color="#ffffff", crisp=True)
        if wrapped is not None:
            sub_svg.append(wrapped)

    atlas_bytes = etree.tostring(atlas_root)
    atlas_rgb = _render_svg_bytes_rgb(
        atlas_bytes, width=atlas_w, height=atlas_h, bg_rgb=(0, 0, 0), crisp=True
    )
    atlas_gray = atlas_rgb[..., 0] > 127

    full_masks = np.zeros((K, H, W), dtype=bool)
    pt, pl = lbox.pad_top, lbox.pad_left
    for k in range(K):
        r_idx, c_idx = divmod(k, cols)
        tile = atlas_gray[r_idx * th : (r_idx + 1) * th, c_idx * tw : (c_idx + 1) * tw]
        full_masks[k, pt : pt + th, pl : pl + tw] = tile

    return full_masks


def mode_pool_with_agreement(
    label_super: np.ndarray,
    factor: int = 4,
    n_labels: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downsamples an `(H*factor, W*factor)` integer ID map to `(H, W)` by exact mode
    (majority vote) and returns `(modal_id, agreement_or_pure_mask)`.
    Never invents intermediate integer IDs.
    """
    Hs, Ws = label_super.shape
    H, W = Hs // factor, Ws // factor
    n_sub = factor * factor
    blocks = (
        label_super[: H * factor, : W * factor]
        .reshape(H, factor, W, factor)
        .transpose(0, 2, 1, 3)
        .reshape(H * W, n_sub)
    )

    if n_labels is None:
        # Remap arbitrary integers (including -1) via np.unique
        uniq, inv = np.unique(blocks, return_inverse=True)
        inv_blocks = inv.reshape(H * W, n_sub)
        num_u = len(uniq)
        counts = np.zeros((H * W, num_u), dtype=np.int32)
        rows = np.arange(H * W)
        for k in range(n_sub):
            counts[rows, inv_blocks[:, k]] += 1
        best_u = counts.argmax(axis=1)
        best_ct = counts[rows, best_u]
        out_id = uniq[best_u].astype(np.int32).reshape(H, W)
        out_agree = (best_ct == n_sub).reshape(H, W)
        return out_id, out_agree

    out_id = np.empty(H * W, dtype=np.int32)
    out_agree = np.empty(H * W, dtype=np.float32)

    chunk = max(1, 500_000 // max(n_labels, 1))
    for s in range(0, H * W, chunk):
        e = min(s + chunk, H * W)
        counts = np.zeros((e - s, n_labels), dtype=np.int32)
        rows = np.arange(e - s)
        for k in range(n_sub):
            counts[rows, blocks[s:e, k]] += 1
        best_id = counts.argmax(axis=1)
        best_ct = counts[rows, best_id]
        out_id[s:e] = best_id
        out_agree[s:e] = best_ct.astype(np.float32) / float(n_sub)

    return out_id.reshape(H, W), out_agree.reshape(H, W)


def select_background_rgb(
    rgba_content: np.ndarray,
    render_seed: int = 0,
    bg_mode: str = "contrast",
) -> Tuple[int, int, int]:
    if bg_mode == "white":
        return (255, 255, 255)
    rng = random.Random(render_seed)
    fg_mask = rgba_content[..., 3] > 0.5
    if not fg_mask.any():
        return (255, 255, 255)

    fg_rgb = rgba_content[..., :3][fg_mask] * 255.0
    mean_fg = fg_rgb.mean(axis=0)

    candidates = list(VARIED_BACKGROUNDS)
    if bg_mode == "random" or render_seed > 0:
        ordered = candidates[:]
        rng.shuffle(ordered)
    else:
        ordered = candidates

    best_bg = ordered[0]
    best_dist = -1.0
    for bg in ordered:
        dist = float(np.linalg.norm(np.array(bg, dtype=np.float32) - mean_fg))
        if dist >= 45.0:
            return bg
        if dist > best_dist:
            best_dist = dist
            best_bg = bg
    return best_bg


def render_svg_labels(
    svg_text: str,
    source_id: str = "svg_0",
    family_id: str = "fam_0",
    split: str = "train",
    render_seed: int = 0,
    config: Optional[RenderConfig] = None,
    target_size: int = 384,
    supersample: int = 4,
    background_rgb: Optional[Tuple[int, int, int]] = None,
    min_interior_agreement: float = 0.875,
    max_operations: int = 64,
    peel_depth: int = 0,
    peeled_op_indices: Optional[List[int]] = None,
) -> Optional[RenderedRecord]:
    """
    Renders an SVG into a `RenderedRecord` (supporting both attribute and dict access).
    """
    if config is not None:
        target_size = config.target_size
        supersample = config.supersample
        max_operations = config.max_ops
        min_interior_agreement = config.min_interior_agreement
        bg_mode = config.bg_mode
    else:
        bg_mode = "contrast"

    try:
        parser = etree.XMLParser(remove_comments=True, recover=True, huge_tree=True)
        root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    except Exception:
        return None
    if root is None or local_tag(root.tag) != "svg":
        return None

    ops = extract_paint_operations(root)
    K = len(ops)
    if K < 1 or K > max_operations:
        return None

    lbox = compute_letterbox_transform(root, target_size=target_size)
    H, W = lbox.target_h, lbox.target_w
    cw, ch = lbox.content_w, lbox.content_h
    pt, pl = lbox.pad_top, lbox.pad_left

    root_copy = copy.deepcopy(root)
    root_copy.set("viewBox", f"{lbox.vb_x} {lbox.vb_y} {lbox.vb_w} {lbox.vb_h}")
    clean_svg_bytes = etree.tostring(root_copy)

    try:
        # 1. 4x supersampled RGBA render -> premultiplied box downsample
        ss = max(1, int(supersample))
        rgba_hi = _render_svg_bytes_rgba(clean_svg_bytes, width=cw * ss, height=ch * ss)
        rgba_content = downsample_rgba_premultiplied(rgba_hi, ss)

        if background_rgb is None:
            background_rgb = select_background_rgb(rgba_content, render_seed=render_seed, bg_mode=bg_mode)

        bg_f = np.asarray(background_rgb, dtype=np.float32).reshape(1, 1, 3) / 255.0
        rgb_canvas = np.broadcast_to(bg_f, (H, W, 3)).copy()
        alpha_canvas = np.zeros((H, W), dtype=np.float32)
        padding_valid_mask = np.zeros((H, W), dtype=bool)

        a_c = rgba_content[..., 3:4]
        comp_c = rgba_content[..., :3] * a_c + bg_f * (1.0 - a_c)
        rgb_canvas[pt : pt + ch, pl : pl + cw] = comp_c
        alpha_canvas[pt : pt + ch, pl : pl + cw] = rgba_content[..., 3]
        padding_valid_mask[pt : pt + ch, pl : pl + cw] = True

        rgb_u8 = np.clip(rgb_canvas * 255.0 + 0.5, 0, 255).astype(np.uint8)

        # 2. 4x supersampled ID-colored render -> exact mode pooling
        id_svg_bytes = build_id_colored_svg_bytes(root, ops, (lbox.vb_x, lbox.vb_y, lbox.vb_w, lbox.vb_h))
        bg_r, bg_g, bg_b = _id_to_rgb(BG_SENTINEL)
        id_rgb_hi = _render_svg_bytes_rgb(
            id_svg_bytes, width=cw * ss, height=ch * ss, bg_rgb=(bg_r, bg_g, bg_b), crisp=True
        )
        raw_id_hi = id_rgb_hi[..., 0].astype(np.int32) * 256 + id_rgb_hi[..., 1].astype(np.int32)
        compact_hi = np.where(raw_id_hi < K, raw_id_hi, K)

        pooled_id_c, agreement_c = mode_pool_with_agreement(compact_hi, ss, n_labels=K + 1)
        owner_id_c = np.where(pooled_id_c == K, -1, pooled_id_c).astype(np.int32)

        owner_id = np.full((H, W), -1, dtype=np.int32)
        agreement = np.zeros((H, W), dtype=np.float32)
        owner_id[pt : pt + ch, pl : pl + cw] = owner_id_c
        agreement[pt : pt + ch, pl : pl + cw] = agreement_c

        # 3. Single-pass nested-<svg> atlas for exact un-occluded full_masks
        full_masks = render_full_masks_atlas(root, ops, lbox)
    except (Exception, MemoryError):
        return None

    visible_masks = np.zeros((K, H, W), dtype=bool)
    for k in range(K):
        vm = owner_id == k
        visible_masks[k] = vm
        full_masks[k] |= vm

    # 4. Reliable interior foreground valid_mask
    pad_own = np.pad(owner_id, ((1, 1), (1, 1)), mode="edge")
    is_interior_3x3 = (
        (owner_id == pad_own[:-2, 1:-1])
        & (owner_id == pad_own[2:, 1:-1])
        & (owner_id == pad_own[1:-1, :-2])
        & (owner_id == pad_own[1:-1, 2:])
    )
    valid_mask = (
        padding_valid_mask
        & (owner_id >= 0)
        & (agreement >= min_interior_agreement)
        & (alpha_canvas >= 0.80)
        & is_interior_3x3
    )

    # Thin-shape preservation rule
    for k in range(K):
        vis_k = visible_masks[k]
        n_vis = int(vis_k.sum())
        if n_vis > 0:
            n_val = int((valid_mask & vis_k).sum())
            if n_val < min(8, n_vis):
                thin_support = vis_k & padding_valid_mask & (agreement >= 0.50) & (alpha_canvas >= 0.50)
                if not thin_support.any():
                    thin_support = vis_k & padding_valid_mask
                valid_mask |= thin_support

    source_hash = hashlib.sha256(svg_text.encode("utf-8")).hexdigest()[:16]
    return RenderedRecord(
        source_id=source_id,
        family_id=family_id,
        split=split,
        source_hash=source_hash,
        renderer_version=RENDERER_VERSION,
        render_seed=render_seed,
        num_ops=K,
        rgb=rgb_u8,
        alpha=alpha_canvas,
        padding_valid_mask=padding_valid_mask,
        full_masks=full_masks,
        visible_masks=visible_masks,
        owner_id=owner_id,
        valid_mask=valid_mask,
        source_order=list(range(K)),
        letterbox_transform=lbox.to_dict(),
        peel_depth=peel_depth,
        peeled_op_indices=peeled_op_indices,
    )
