"""Zero-shot & 2-step agentic VLM probe for amodal SVG shape completion.

Evaluates Qwen3.8-27B-FP8 / Qwen3.8-Flash-Next-FP8 on:
  1. 60 stratified real-logo shapes from rasterlogo2_queries.npz (15 per occlusion bucket)
  2. 20 capital-letter scenes (built via --build-letters)

Every prediction is scored with the exact Inkvec safety rule:
    completed = visible | (predicted & cover)
    IoU = |completed & truth| / |completed | truth|

Usage:
  # Local: build 20-letter benchmark npz (needs matplotlib + shapely)
  python vlm_amodal_probe.py build-letters vlm_letters20.npz

  # Local: run unit tests on SVG parser, cropper, panel renderer, scorer
  python vlm_amodal_probe.py selftest

  # Arrhenius (compute node, inside venv/hpc + vllm_env):
  python vlm_amodal_probe.py run \\
      --model /path/to/Qwen3.8-27B-FP8 \\
      --queries-dir /path/to/amodal-queries \\
      --letters vlm_letters20.npz \\
      --out results_qwen27b \\
      --tp 1 --thinking both --agentic-steps 2
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = 384
BUCKETS = (
    (0.05, 0.10, "5% to 10%"),
    (0.10, 0.25, "10% to 25%"),
    (0.25, 0.50, "25% to 50%"),
    (0.50, 0.71, "50% to 70%"),
)

# ---------------------------------------------------------------------------
# Pure-Python SVG path + primitive parser & even-odd rasterizer
# ---------------------------------------------------------------------------

_CMD_RE = re.compile(r"([MmZzLlHhVvCcSsQqTtAa])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def _arc_to_points(x1, y1, rx, ry, phi_deg, fa, fs, x2, y2, n_steps=48):
    """W3C SVG elliptical arc parameterization -> polyline points."""
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-6 or ry < 1e-6 or (abs(x1 - x2) < 1e-6 and abs(y1 - y2) < 1e-6):
        return [(x2, y2)]
    phi = math.radians(phi_deg % 360.0)
    c, s = math.cos(phi), math.sin(phi)
    dx2, dy2 = (x1 - x2) * 0.5, (y1 - y2) * 0.5
    x1p = c * dx2 + s * dy2
    y1p = -s * dx2 + c * dy2
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        scale = math.sqrt(lam)
        rx *= scale
        ry *= scale
    num = max(0.0, rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(num / max(den, 1e-12))
    if bool(fa) == bool(fs):
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = c * cxp - s * cyp + (x1 + x2) * 0.5
    cy = s * cxp + c * cyp + (y1 + y2) * 0.5

    def vec_angle(ux, uy, vx, vy):
        dot = ux * vx + uy * vy
        mag = math.hypot(ux, uy) * math.hypot(vx, vy)
        ang = math.acos(max(-1.0, min(1.0, dot / max(mag, 1e-12))))
        if ux * vy - uy * vx < 0:
            ang = -ang
        return ang

    vx1, vy1 = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx2, vy2 = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    theta1 = vec_angle(1.0, 0.0, vx1, vy1)
    dtheta = vec_angle(vx1, vy1, vx2, vy2)
    if not fs and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif fs and dtheta < 0:
        dtheta += 2.0 * math.pi
    steps = max(8, int(math.ceil(abs(dtheta) / (math.pi / 24))))
    steps = min(steps, max(n_steps, 64))
    pts = []
    for i in range(1, steps + 1):
        th = theta1 + dtheta * (i / steps)
        ct, st = math.cos(th), math.sin(th)
        px = c * rx * ct - s * ry * st + cx
        py = s * rx * ct + c * ry * st + cy
        pts.append((px, py))
    return pts


def parse_svg_d(d: str) -> list[np.ndarray]:
    """Parse an SVG path `d` string into closed subpaths (list of [N, 2] float32 arrays)."""
    tokens = []
    for m in _CMD_RE.finditer(d):
        if m.group(1) is not None:
            tokens.append(m.group(1))
        else:
            tokens.append(float(m.group(2)))

    subpaths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    cx = cy = 0.0
    sx = sy = 0.0
    last_ctrl = None
    last_cmd = ""
    i = 0
    n = len(tokens)

    def need(k):
        return i + k <= n and all(isinstance(tokens[i + j], float) for j in range(k))

    cmd = ""
    while i < n:
        if isinstance(tokens[i], str):
            cmd = tokens[i]
            i += 1
        elif not cmd:
            i += 1
            continue
        elif cmd == "M":
            cmd = "L"
        elif cmd == "m":
            cmd = "l"

        if cmd in ("M", "m"):
            if not need(2):
                break
            if cur:
                subpaths.append(cur)
            x, y = tokens[i], tokens[i + 1]
            i += 2
            if cmd == "m":
                x, y = cx + x, cy + y
            cx = sx = x
            cy = sy = y
            cur = [(cx, cy)]
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("L", "l"):
            if not need(2):
                break
            x, y = tokens[i], tokens[i + 1]
            i += 2
            if cmd == "l":
                x, y = cx + x, cy + y
            cx, cy = x, y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            if not need(1):
                break
            x = tokens[i]
            i += 1
            cx = cx + x if cmd == "h" else x
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            if not need(1):
                break
            y = tokens[i]
            i += 1
            cy = cy + y if cmd == "v" else y
            cur.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("C", "c"):
            if not need(6):
                break
            x1, y1, x2, y2, x, y = tokens[i:i + 6]
            i += 6
            if cmd == "c":
                x1, y1, x2, y2, x, y = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
            for k in range(1, 25):
                t = k / 24.0
                mt = 1.0 - t
                px = mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                cur.append((px, py))
            last_ctrl = (x2, y2)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("S", "s"):
            if not need(4):
                break
            x2, y2, x, y = tokens[i:i + 4]
            i += 4
            if cmd == "s":
                x2, y2, x, y = cx + x2, cy + y2, cx + x, cy + y
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, 25):
                t = k / 24.0
                mt = 1.0 - t
                px = mt**3 * cx + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x
                py = mt**3 * cy + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y
                cur.append((px, py))
            last_ctrl = (x2, y2)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            if not need(4):
                break
            x1, y1, x, y = tokens[i:i + 4]
            i += 4
            if cmd == "q":
                x1, y1, x, y = cx + x1, cy + y1, cx + x, cy + y
            for k in range(1, 21):
                t = k / 20.0
                mt = 1.0 - t
                px = mt**2 * cx + 2 * mt * t * x1 + t**2 * x
                py = mt**2 * cy + 2 * mt * t * y1 + t**2 * y
                cur.append((px, py))
            last_ctrl = (x1, y1)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("T", "t"):
            if not need(2):
                break
            x, y = tokens[i:i + 2]
            i += 2
            if cmd == "t":
                x, y = cx + x, cy + y
            if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            for k in range(1, 21):
                t = k / 20.0
                mt = 1.0 - t
                px = mt**2 * cx + 2 * mt * t * x1 + t**2 * x
                py = mt**2 * cy + 2 * mt * t * y1 + t**2 * y
                cur.append((px, py))
            last_ctrl = (x1, y1)
            cx, cy = x, y
            last_cmd = cmd
        elif cmd in ("A", "a"):
            if not need(7):
                break
            rx, ry, phi, fa, fs, x, y = tokens[i:i + 7]
            i += 7
            if cmd == "a":
                x, y = cx + x, cy + y
            cur.extend(_arc_to_points(cx, cy, rx, ry, phi, fa, fs, x, y))
            cx, cy = x, y
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Z", "z"):
            if cur:
                cur.append((sx, sy))
                subpaths.append(cur)
                cur = []
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = cmd
            cmd = ""
        else:
            break

    if cur:
        subpaths.append(cur)
    return [np.asarray(p, dtype=np.float32) for p in subpaths if len(p) >= 3]


def extract_svg_polys(text: str) -> list[np.ndarray]:
    """Extract polygons from either a JSON response, raw SVG markup, or raw `d` string."""
    s = text.strip()
    # Strip <think>...</think> if present
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    # Strip markdown code fences
    fence = re.search(r"```(?:json|svg|xml)?\s*(.*?)```", s, flags=re.DOTALL)
    if fence:
        s = fence.group(1).strip()

    svg_str = s
    # Try JSON extraction
    jstart, jend = s.find("{"), s.rfind("}")
    if jstart != -1 and jend > jstart:
        try:
            obj = json.loads(s[jstart:jend + 1])
            for key in ("svg", "d", "path", "completed_svg", "completed_path"):
                if isinstance(obj.get(key), str) and obj[key].strip():
                    svg_str = obj[key].strip()
                    break
        except Exception:
            pass

    polys: list[np.ndarray] = []

    # Check for SVG elements (<path d=...>, <circle>, <ellipse>, <rect>, <polygon>)
    has_tag = bool(re.search(r"<(path|circle|ellipse|rect|polygon)\b", svg_str, flags=re.I))
    if has_tag:
        for m in re.finditer(r"""<path\b[^>]*\bd\s*=\s*(["'])(.*?)\1""", svg_str, flags=re.I | re.S):
            polys.extend(parse_svg_d(m.group(2)))
        for m in re.finditer(r"<circle\b([^>]*)>", svg_str, flags=re.I):
            attrs = dict(re.findall(r"""(\w+)\s*=\s*["']([^"']+)["']""", m.group(1)))
            try:
                cx, cy, r = float(attrs["cx"]), float(attrs["cy"]), float(attrs["r"])
                th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
                polys.append(np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1).astype(np.float32))
            except Exception:
                pass
        for m in re.finditer(r"<ellipse\b([^>]*)>", svg_str, flags=re.I):
            attrs = dict(re.findall(r"""(\w+)\s*=\s*["']([^"']+)["']""", m.group(1)))
            try:
                cx, cy, rx, ry = float(attrs["cx"]), float(attrs["cy"]), float(attrs["rx"]), float(attrs["ry"])
                th = np.linspace(0, 2 * np.pi, 96, endpoint=False)
                polys.append(np.stack([cx + rx * np.cos(th), cy + ry * np.sin(th)], 1).astype(np.float32))
            except Exception:
                pass
        for m in re.finditer(r"<rect\b([^>]*)>", svg_str, flags=re.I):
            attrs = dict(re.findall(r"""(\w+)\s*=\s*["']([^"']+)["']""", m.group(1)))
            try:
                x, y = float(attrs.get("x", 0)), float(attrs.get("y", 0))
                w, h = float(attrs["width"]), float(attrs["height"])
                polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32))
            except Exception:
                pass
        for m in re.finditer(r"""<polygon\b[^>]*\bpoints\s*=\s*(["'])(.*?)\1""", svg_str, flags=re.I | re.S):
            nums = [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)", m.group(2))]
            if len(nums) >= 6:
                pts = np.array(nums[: len(nums) - len(nums) % 2], dtype=np.float32).reshape(-1, 2)
                polys.append(pts)
    else:
        # Treat as raw `d` string (or extract d="...")
        dm = re.search(r"""\bd\s*=\s*(["'])(.*?)\1""", svg_str, flags=re.S)
        d_raw = dm.group(2) if dm else svg_str
        polys.extend(parse_svg_d(d_raw))

    return [p for p in polys if len(p) >= 3 and np.isfinite(p).all()]


def rasterize_polys_evenodd(polys_px: list[np.ndarray], size: int = SIZE, ss: int = 2) -> np.ndarray:
    """Rasterize subpaths using even-odd fill rule (handles counters/holes cleanly)."""
    if not polys_px:
        return np.zeros((size, size), dtype=bool)
    hi = size * ss
    acc = np.zeros((hi, hi), dtype=np.uint8)
    for poly in polys_px:
        pts = np.round(poly * ss).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 3:
            continue
        layer = np.zeros((hi, hi), dtype=np.uint8)
        cv2.fillPoly(layer, [pts], 1)
        acc ^= layer
    if ss > 1:
        # Downsample by majority vote
        acc = acc.reshape(size, ss, size, ss).mean(axis=(1, 3)) >= 0.5
        return acc
    return acc.astype(bool)


# ---------------------------------------------------------------------------
# Leak-free local crop + contour/junction extraction + 2-panel renderer
# ---------------------------------------------------------------------------

def compute_crop(visible: np.ndarray, cover: np.ndarray, size: int = SIZE) -> tuple[float, float, float]:
    """Compute a leak-free square crop (x0, y0, side) from ONLY visible + cover."""
    ys, xs = np.where(visible)
    if len(xs) == 0:
        return 0.0, 0.0, float(size)
    vx0, vx1 = float(xs.min()), float(xs.max())
    vy0, vy1 = float(ys.min()), float(ys.max())
    vw, vh = max(vx1 - vx0, 1.0), max(vy1 - vy0, 1.0)
    span = max(vw, vh)

    # Include nearby touching cover pixels to center the crop toward the occlusion
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dil = cv2.dilate(visible.astype(np.uint8), kernel) > 0
    touch = dil & cover
    if touch.any():
        ty, tx = np.where(touch)
        cx = 0.7 * (0.5 * (vx0 + vx1)) + 0.3 * float(tx.mean())
        cy = 0.7 * (0.5 * (vy0 + vy1)) + 0.3 * float(ty.mean())
    else:
        cx, cy = 0.5 * (vx0 + vx1), 0.5 * (vy0 + vy1)

    side = min(float(size), max(128.0, span * 2.25))
    if side >= size * 0.88:
        return 0.0, 0.0, float(size)
    x0 = max(0.0, min(float(size) - side, cx - side * 0.5))
    y0 = max(0.0, min(float(size) - side, cy - side * 0.5))
    return round(x0), round(y0), round(side)


def px_to_norm(pts: np.ndarray, crop: tuple[float, float, float]) -> np.ndarray:
    x0, y0, side = crop
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = (pts[..., 0] - x0) / side * 1000.0
    out[..., 1] = (pts[..., 1] - y0) / side * 1000.0
    return out


def norm_to_px(pts: np.ndarray, crop: tuple[float, float, float]) -> np.ndarray:
    x0, y0, side = crop
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = x0 + (pts[..., 0] / 1000.0) * side
    out[..., 1] = y0 + (pts[..., 1] / 1000.0) * side
    return out


def visible_contours_and_junctions(
    visible: np.ndarray,
    cover: np.ndarray,
    crop: tuple[float, float, float],
    xy: np.ndarray | None = None,
    flag: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Return simplified visible polygons (in 0..1000) and hidden-stretch junction pairs (in 0..1000)."""
    cnts, _ = cv2.findContours(visible.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys_norm = []
    for c in cnts:
        if cv2.contourArea(c) < 16:
            continue
        eps = max(1.0, 0.006 * cv2.arcLength(c, True))
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float32)
        if len(approx) >= 3:
            polys_norm.append(px_to_norm(approx, crop))

    junction_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    if xy is not None and flag is not None:
        h = flag > 0.5
        n = len(h)
        if h.any() and (~h).any():
            # Find transitions 0->1 (entry into cover) and 1->0 (exit from cover)
            starts = np.where((~np.roll(h, 1)) & h)[0]
            ends = np.where(h & (~np.roll(h, -1)))[0]
            # Align starts and ends circularly
            if len(starts) == len(ends) and len(starts) > 0:
                if ends[0] < starts[0]:
                    ends = np.roll(ends, -1)
                for s_idx, e_idx in zip(starts, ends):
                    p1 = px_to_norm(xy[(s_idx - 1) % n], crop)
                    p2 = px_to_norm(xy[(e_idx + 1) % n], crop)
                    junction_pairs.append((p1, p2))
    return polys_norm, junction_pairs


def render_panel(
    rgb: np.ndarray,
    visible: np.ndarray,
    cover: np.ndarray,
    crop: tuple[float, float, float],
    junction_pairs: list[tuple[np.ndarray, np.ndarray]],
    pred_infill: np.ndarray | None = None,
) -> Image.Image:
    """Create a 1024x512 2-panel image:
    Left (512x512): full logo with cyan crop box + subtle blue outline of visible shape.
    Right (512x512): zoomed crop on 0..1000 grid with blue visible, red hatched cover,
                     green junctions, and (optionally) bright green Step-1 predicted infill.
    """
    panel_sz = 512
    # --- Left panel: full logo context ---
    left_arr = rgb.copy()
    # Outline visible shape on full logo so target is unmistakable
    cnts, _ = cv2.findContours(visible.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(left_arr, cnts, -1, (0, 210, 255), 2)
    left_im = Image.fromarray(left_arr).resize((panel_sz, panel_sz), Image.BILINEAR)
    ldraw = ImageDraw.Draw(left_im)
    x0, y0, side = crop
    if side < SIZE * 0.98:
        sc = panel_sz / float(SIZE)
        ldraw.rectangle(
            [x0 * sc, y0 * sc, (x0 + side) * sc, (y0 + side) * sc],
            outline=(0, 180, 220),
            width=2,
        )
    ldraw.rectangle([4, 4, 210, 24], fill=(0, 0, 0))
    ldraw.text((10, 8), "FULL LOGO (target outlined)", fill=(255, 255, 255))

    # --- Right panel: zoomed crop with 0..1000 grid ---
    ix0, iy0, iside = int(round(x0)), int(round(y0)), int(round(side))
    vis_c = visible[iy0:iy0 + iside, ix0:ix0 + iside]
    cov_c = cover[iy0:iy0 + iside, ix0:ix0 + iside]
    vis_r = cv2.resize(vis_c.astype(np.uint8), (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST) > 0
    cov_r = cv2.resize(cov_c.astype(np.uint8), (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST) > 0

    canvas = np.full((panel_sz, panel_sz, 3), 245, dtype=np.uint8)
    # Red diagonal-hatched translucent cover
    yy, xx = np.mgrid[0:panel_sz, 0:panel_sz]
    hatch = ((xx + yy) % 10) < 3
    cov_bg = np.array([250, 195, 195], dtype=np.uint8)
    cov_fg = np.array([235, 120, 120], dtype=np.uint8)
    canvas[cov_r] = cov_bg
    canvas[cov_r & hatch] = cov_fg

    # Optional Step-1 predicted infill inside cover
    if pred_infill is not None:
        inf_c = pred_infill[iy0:iy0 + iside, ix0:ix0 + iside]
        inf_r = cv2.resize(inf_c.astype(np.uint8), (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST) > 0
        canvas[inf_r] = np.array([34, 197, 94], dtype=np.uint8)  # bright emerald green
        icnts, _ = cv2.findContours(inf_r.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, icnts, -1, (6, 95, 70), 2)

    # Solid cobalt blue visible shape on top
    canvas[vis_r] = np.array([29, 78, 216], dtype=np.uint8)
    vcnts, _ = cv2.findContours(vis_r.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(canvas, vcnts, -1, (15, 35, 120), 2)

    right_im = Image.fromarray(canvas)
    rdraw = ImageDraw.Draw(right_im)

    # Draw 0..1000 coordinate grid (minor every 100, major every 200)
    for v in range(100, 1000, 100):
        p = int(round(v / 1000.0 * panel_sz))
        col = (170, 170, 170) if v % 200 == 0 else (215, 215, 215)
        rdraw.line([(p, 0), (p, panel_sz)], fill=col, width=1)
        rdraw.line([(0, p), (panel_sz, p)], fill=col, width=1)
        if v % 200 == 0:
            rdraw.rectangle([p + 2, 2, p + 30, 15], fill=(255, 255, 255))
            rdraw.text((p + 3, 3), str(v), fill=(30, 30, 30))
            rdraw.rectangle([2, p + 2, 30, p + 15], fill=(255, 255, 255))
            rdraw.text((3, p + 3), str(v), fill=(30, 30, 30))

    # Draw junction markers
    j_idx = 0
    for p1, p2 in junction_pairs:
        for p in (p1, p2):
            jx = int(round(float(p[0]) / 1000.0 * panel_sz))
            jy = int(round(float(p[1]) / 1000.0 * panel_sz))
            rdraw.ellipse([jx - 5, jy - 5, jx + 5, jy + 5], fill=(250, 204, 21), outline=(0, 0, 0), width=2)
            rdraw.text((jx + 7, jy - 6), f"J{j_idx}", fill=(0, 0, 0))
            j_idx += 1

    # Stitch side-by-side
    out = Image.new("RGB", (panel_sz * 2 + 4, panel_sz), (40, 40, 40))
    out.paste(left_im, (0, 0))
    out.paste(right_im, (panel_sz + 4, 0))
    return out


def _data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _fmt_polys(polys: list[np.ndarray]) -> str:
    lines = []
    for k, p in enumerate(polys[:6]):
        # Cap vertices so prompt stays concise
        if len(p) > 40:
            idx = np.linspace(0, len(p) - 1, 40, dtype=int)
            p = p[idx]
        coords = " ".join(f"{int(round(x))},{int(round(y))}" for x, y in p)
        lines.append(f"  contour_{k}: M {coords} Z")
    return "\n".join(lines) if lines else "  (see blue region in image)"


def _fmt_junctions(jpairs: list[tuple[np.ndarray, np.ndarray]]) -> str:
    if not jpairs:
        return "  (none explicit; see where blue meets red cover)"
    lines = []
    j = 0
    for p1, p2 in jpairs[:6]:
        lines.append(
            f"  stretch: J{j}=({int(round(p1[0]))},{int(round(p1[1]))}) <-> "
            f"J{j+1}=({int(round(p2[0]))},{int(round(p2[1]))})"
        )
        j += 2
    return "\n".join(lines)


def build_step1_messages(im: Image.Image, polys: list[np.ndarray], jpairs: list[tuple[np.ndarray, np.ndarray]], is_letter: bool = False):
    domain = "a bold uppercase letter" if is_letter else "a graphic logo shape"
    prompt = (
        f"You are an expert vector designer performing amodal shape completion on {domain}.\n"
        "Look at the two panels:\n"
        "- LEFT: the full graphic for context (target shape outlined in cyan).\n"
        "- RIGHT: a 0..1000 coordinate grid showing the VISIBLE part of the target shape in SOLID BLUE, "
        "and the OCCLUDING COVER zone (regions lying on top of it) in RED HATCHED. "
        "Yellow dots J0, J1, ... mark junctions where the visible outline disappears under the cover.\n\n"
        "Exact visible contour(s) in 0..1000 coordinates:\n"
        f"{_fmt_polys(polys)}\n"
        "Occluded stretches between junctions:\n"
        f"{_fmt_junctions(jpairs)}\n\n"
        "Task: Predict the COMPLETE underlying shape (both visible and hidden parts) as a single clean SVG path `d` "
        "in the 0..1000 coordinate system (supporting M, L, C, Q, A, Z; multiple subpaths allowed for holes/counters).\n"
        "Rules:\n"
        "1. Your hidden continuation must connect cleanly at the junctions with natural tangents, symmetry, or letter anatomy.\n"
        "2. At evaluation, ONLY the part of your prediction inside the red cover is unioned with the blue visible shape.\n"
        "3. If the shape appears to end at the cover edge with nothing hidden behind it, just trace the blue visible shape.\n"
        'Return ONLY valid JSON: {"shape_guess": "short description", "d": "M ... Z"}'
    )
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": _data_uri(im)}},
            {"type": "text", "text": prompt},
        ],
    }]


def build_step2_messages(
    im_step2: Image.Image,
    prev_d: str,
    prev_guess: str,
    polys: list[np.ndarray],
    jpairs: list[tuple[np.ndarray, np.ndarray]],
):
    prompt = (
        "You are refining your own amodal vector completion.\n"
        "Look at the RIGHT panel (0..1000 grid):\n"
        "- SOLID BLUE = known visible part of the shape\n"
        "- BRIGHT GREEN = your Step-1 predicted infill inside the red cover\n"
        "- RED HATCHED = remaining cover zone\n"
        "- YELLOW DOTS = junction points\n\n"
        f"Your Step-1 guess was: {prev_guess!r}\n"
        f"Your Step-1 path `d` was:\n{prev_d[:1200]}\n\n"
        "Visible contour(s):\n"
        f"{_fmt_polys(polys)}\n"
        "Junctions:\n"
        f"{_fmt_junctions(jpairs)}\n\n"
        "Critically inspect the BRIGHT GREEN infill:\n"
        "- Does it align seamlessly with the blue edges at every yellow junction?\n"
        "- Is the thickness, curvature, symmetry, or letter anatomy accurate without gaps, kinks, or blobs?\n"
        "- Should anything be trimmed or extended inside the red cover?\n"
        "Output the IMPROVED complete SVG path `d` in 0..1000 coordinates (or keep it if already optimal).\n"
        'Return ONLY valid JSON: {"critique": "brief visual critique", "d": "M ... Z"}'
    )
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": _data_uri(im_step2)}},
            {"type": "text", "text": prompt},
        ],
    }]


# ---------------------------------------------------------------------------
# Dataset selection & scoring helpers
# ---------------------------------------------------------------------------

def unpack_mask(packed: np.ndarray, size: int = SIZE) -> np.ndarray:
    return np.unpackbits(packed)[: size * size].reshape(size, size).astype(bool)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return inter / max(union, 1)


def select_stratified_logos(hidden: np.ndarray, keys: np.ndarray, per_bucket: int = 15, seed: int = 42) -> list[int]:
    """Deterministically select `per_bucket` shapes per occlusion bucket, maximizing logo diversity."""
    rng = np.random.default_rng(seed)
    chosen = []
    used_logos = set()
    for lo, hi, _ in BUCKETS:
        idx = np.where((hidden >= lo) & (hidden < hi))[0]
        order = rng.permutation(idx)
        picked = []
        # First pass: distinct logos
        for i in order:
            logo = str(keys[i]).rsplit("|", 1)[0]
            if logo not in used_logos:
                picked.append(int(i))
                used_logos.add(logo)
                if len(picked) == per_bucket:
                    break
        # Fallback if needed
        if len(picked) < per_bucket:
            for i in order:
                if int(i) not in picked:
                    picked.append(int(i))
                    if len(picked) == per_bucket:
                        break
        chosen.extend(sorted(picked))
    return chosen


def build_letters_npz(out_path: Path, n_letters: int = 20, seed: int = 42):
    """Build a 20-scene capital-letter benchmark with exact 384x384 visible/cover/truth/rgb masks."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import outline1d_queries as Q
    import outline_suite as S
    from raster_logo_test import mask_of

    all_letters = S.letters()
    all_covers = S.covers()
    candidates = []
    for lname, shape in all_letters.items():
        for cname, cover in all_covers.items():
            vis = shape.difference(cover)
            share = 1.0 - vis.area / shape.area
            if not 0.05 <= share <= 0.70 or vis.is_empty:
                continue
            parts = [p for p in getattr(vis, "geoms", [vis]) if p.geom_type == "Polygon" and p.area >= 20]
            if not parts:
                continue
            q = Q.outline_query(parts[0], cover) if len(parts) == 1 else Q.chained_query(parts, cover)
            if q is None:
                continue
            candidates.append((f"{lname}|{cname}", shape, cover, vis, share, q))

    # Pick 20 diverse letters (always include T|bar across the top, then fill across occlusion buckets)
    rng = np.random.default_rng(seed)
    chosen = []
    used_letters = set()
    for c in candidates:
        if c[0] == "T|bar across the top":
            chosen.append(c)
            used_letters.add("T")
            break
    for lo, hi, _ in BUCKETS:
        pool = [c for c in candidates if lo <= c[4] < hi]
        order = rng.permutation(len(pool))
        k = 0
        for idx in order:
            c = pool[idx]
            lt = c[0].split("|")[0]
            if lt not in used_letters:
                chosen.append(c)
                used_letters.add(lt)
                k += 1
                if k == 5:
                    break
    # Top up to n_letters from the harder (>=20% hidden) distinct letters
    if len(chosen) < n_letters:
        hard_pool = [c for c in candidates if c[4] >= 0.20 and c[0].split("|")[0] not in used_letters]
        for idx in rng.permutation(len(hard_pool)):
            c = hard_pool[idx]
            lt = c[0].split("|")[0]
            if lt not in used_letters:
                chosen.append(c)
                used_letters.add(lt)
                if len(chosen) >= n_letters:
                    break
    chosen = chosen[:n_letters]

    keys, vis_l, cov_l, tru_l, hid_l, xy_l, flg_l, chd_l, rgbs = [], [], [], [], [], [], [], [], []
    for key, shape, cover, vis, share, q in chosen:
        vm = mask_of(vis)
        cm = mask_of(cover)
        tm = mask_of(shape)
        # Render clean graphic: white bg, dark navy letter visible, orange-coral cover on top
        rgb = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
        rgb[vm] = (30, 41, 59)
        rgb[cm] = (234, 88, 12)
        keys.append(key)
        vis_l.append(np.packbits(vm.reshape(-1)))
        cov_l.append(np.packbits(cm.reshape(-1)))
        tru_l.append(np.packbits(tm.reshape(-1)))
        hid_l.append(share)
        xy_l.append(q[0])
        flg_l.append(q[1])
        chd_l.append(q[3])
        rgbs.append(rgb)

    np.savez_compressed(
        out_path,
        key=np.array(keys),
        visible=np.stack(vis_l),
        cover=np.stack(cov_l),
        truth=np.stack(tru_l),
        hidden=np.array(hid_l, dtype=np.float32),
        xy=np.stack(xy_l),
        flag=np.stack(flg_l),
        chord=np.stack(chd_l),
        rgb=np.stack(rgbs),
    )
    print(f"[LETTERS] Built {len(keys)} scenes -> {out_path}")
    for k, h in zip(keys, hid_l):
        print(f"  {k:34s} hidden={h:.1%}")


def print_summary(title: str, hidden: np.ndarray, scores: dict[str, np.ndarray]):
    names = list(scores.keys())
    header = f"  {'share hidden':14s}  {'n':>3s}  " + "  ".join(f"{nm:>12s}" for nm in names)
    print(f"\n=== {title} ===")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for lo, hi, label in (*BUCKETS, (0.0, 1.01, "ALL")):
        m = (hidden >= lo) & (hidden < hi)
        if not m.any():
            continue
        vals = "  ".join(f"{scores[nm][m].mean():12.3f}" for nm in names)
        print(f"  {label:14s}  {int(m.sum()):3d}  {vals}")
    # Also report worse-than-nothing rate for each non-baseline method
    if "nothing" in scores:
        base = scores["nothing"]
        parts = []
        for nm in names:
            if nm == "nothing":
                continue
            w = float(np.mean(scores[nm] < base - 0.02))
            g = float(np.mean(scores[nm] >= 0.97))
            parts.append(f"{nm}: >=0.97={g:.0%}, worse={w:.0%}")
        print("  Summary: " + " | ".join(parts))


def compute_baselines_on_logos(queries_dir: Path, indices: list[int]) -> dict[str, np.ndarray]:
    """Compute exact baseline IoUs on the exact same 60 logo indices."""
    rq = np.load(queries_dir / "rasterlogo2_queries.npz")
    lq = np.load(queries_dir / "logo_queries.npz")
    out: dict[str, np.ndarray] = {}

    nothing, straight = [], []
    for idx in indices:
        vis = unpack_mask(rq["visible"][idx])
        cov = unpack_mask(rq["cover"][idx])
        tru = unpack_mask(rq["truth"][idx])
        nothing.append(mask_iou(vis, tru))
        xy = lq["xy"][idx]
        flg = lq["flag"][idx]
        chd = lq["chord"][idx]
        line = np.where(flg[:, None] > 0.5, chd, xy)
        pm = rasterize_polys_evenodd([line], SIZE, ss=1)
        straight.append(mask_iou(vis | (pm & cov), tru))
    out["nothing"] = np.array(nothing)
    out["straight"] = np.array(straight)

    # 1D outline completer baseline (answers-many18/a0_logo_queries_all.npz)
    p_1d = queries_dir.parent / "answers-many18" / "a0_logo_queries_all.npz"
    if p_1d.exists():
        a1 = np.load(p_1d)
        arr = a1["one"] if "one" in a1 else a1["completed"]
        s1d = []
        for idx in indices:
            vis = unpack_mask(rq["visible"][idx])
            cov = unpack_mask(rq["cover"][idx])
            tru = unpack_mask(rq["truth"][idx])
            pm = rasterize_polys_evenodd([arr[idx]], SIZE, ss=1)
            s1d.append(mask_iou(vis | (pm & cov), tru))
        out["outline1d"] = np.array(s1d)

    # Raster U-Net completer baseline (answers-rasterlogo2/completer-5366719.npz)
    p_ras = queries_dir.parent / "answers-rasterlogo2" / "completer-5366719.npz"
    if p_ras.exists():
        ar = np.load(p_ras)
        prob = ar["prob"]
        sras = []
        for idx in indices:
            vis = unpack_mask(rq["visible"][idx])
            cov = unpack_mask(rq["cover"][idx])
            tru = unpack_mask(rq["truth"][idx])
            pm = prob[idx].reshape(SIZE, SIZE) >= 128
            sras.append(mask_iou(vis | (pm & cov), tru))
        out["raster_unet"] = np.array(sras)

    return out


# ---------------------------------------------------------------------------
# Main vLLM evaluation runner
# ---------------------------------------------------------------------------

def run_probe(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    queries_dir = Path(args.queries_dir)

    # Load 60 stratified real logos
    rq = np.load(queries_dir / "rasterlogo2_queries.npz")
    rexp = np.load(queries_dir / "rasterlogo2_export.npz")
    lq = np.load(queries_dir / "logo_queries.npz")
    logo_indices = select_stratified_logos(rq["hidden"], rq["key"], per_bucket=args.per_bucket, seed=args.seed)

    items = []
    for idx in logo_indices:
        vis = unpack_mask(rq["visible"][idx])
        cov = unpack_mask(rq["cover"][idx])
        tru = unpack_mask(rq["truth"][idx])
        rgb = rexp[f"rgb_{int(rq['drawing'][idx])}"]
        crop = compute_crop(vis, cov)
        polys, jpairs = visible_contours_and_junctions(vis, cov, crop, lq["xy"][idx], lq["flag"][idx])
        items.append({
            "kind": "logo",
            "idx": int(idx),
            "key": str(rq["key"][idx]),
            "hidden": float(rq["hidden"][idx]),
            "rgb": rgb,
            "visible": vis,
            "cover": cov,
            "truth": tru,
            "crop": crop,
            "polys": polys,
            "jpairs": jpairs,
        })

    # Load 20 capital letters if provided
    if args.letters and Path(args.letters).exists():
        lt = np.load(args.letters)
        for i in range(len(lt["key"])):
            vis = unpack_mask(lt["visible"][i])
            cov = unpack_mask(lt["cover"][i])
            tru = unpack_mask(lt["truth"][i])
            rgb = lt["rgb"][i]
            crop = compute_crop(vis, cov)
            polys, jpairs = visible_contours_and_junctions(vis, cov, crop, lt["xy"][i], lt["flag"][i])
            items.append({
                "kind": "letter",
                "idx": int(i),
                "key": str(lt["key"][i]),
                "hidden": float(lt["hidden"][i]),
                "rgb": rgb,
                "visible": vis,
                "cover": cov,
                "truth": tru,
                "crop": crop,
                "polys": polys,
                "jpairs": jpairs,
            })

    print(f"[PROBE] Loaded {sum(x['kind']=='logo' for x in items)} logos + "
          f"{sum(x['kind']=='letter' for x in items)} letters = {len(items)} items", flush=True)

    # Pre-render Step-1 panel images
    t0 = time.time()
    step1_convs = []
    for it in items:
        im = render_panel(it["rgb"], it["visible"], it["cover"], it["crop"], it["jpairs"])
        step1_convs.append(build_step1_messages(im, it["polys"], it["jpairs"], is_letter=(it["kind"] == "letter")))
    print(f"[PROBE] Rendered {len(step1_convs)} Step-1 panels in {time.time() - t0:.1f}s", flush=True)

    # Start vLLM engine (using Arrhenius vllm_paths conventions)
    jobs_dir = Path("/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/jobs")
    if jobs_dir.exists():
        sys.path.insert(0, str(jobs_dir))
    import vllm_paths as VP
    from vllm import LLM, SamplingParams

    engine_kw = VP.engine_kwargs(max_num_batched_tokens=8192)
    t_load = time.time()
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        limit_mm_per_prompt={"image": 1},
        trust_remote_code=True,
        enforce_eager=args.eager,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        max_num_seqs=args.max_num_seqs,
        **engine_kw,
    )
    VP.report_kernel_path()
    print(f"[PROBE] Loaded {args.model} (tp={args.tp}, eager={args.eager}) in {time.time() - t_load:.1f}s", flush=True)

    modes = ["off", "on"] if args.thinking == "both" else [args.thinking]
    logo_baselines = compute_baselines_on_logos(queries_dir, logo_indices)
    letter_nothing = np.array([mask_iou(it["visible"], it["truth"]) for it in items if it["kind"] == "letter"])

    logo_scores = dict(logo_baselines)
    letter_scores = {"nothing": letter_nothing}
    summary_json = {"model": args.model, "n_logos": len(logo_indices), "n_letters": len(letter_nothing), "modes": {}}

    for think_mode in modes:
        enable_think = think_mode == "on"
        max_tok = args.max_tokens_think if enable_think else args.max_tokens_nothink
        sp = SamplingParams(temperature=0.0 if not enable_think else 0.2, top_p=0.95, max_tokens=max_tok, seed=42)

        # --- Step 1 (1-shot) ---
        t1 = time.time()
        outs1 = llm.chat(step1_convs, sp, chat_template_kwargs={"enable_thinking": enable_think})
        dt1 = time.time() - t1
        print(f"[PROBE] think={think_mode} Step-1: {len(items)} items in {dt1:.1f}s ({dt1/len(items):.2f}s/item)", flush=True)

        step1_recs = []
        step2_convs = []
        parse_ok1 = 0
        for it, res in zip(items, outs1):
            raw = res.outputs[0].text
            polys_norm = extract_svg_polys(raw)
            if polys_norm:
                parse_ok1 += 1
                polys_px = [norm_to_px(p, it["crop"]) for p in polys_norm]
                pred_m = rasterize_polys_evenodd(polys_px, SIZE, ss=2)
            else:
                pred_m = np.zeros((SIZE, SIZE), dtype=bool)
            infill1 = pred_m & it["cover"]
            done1 = it["visible"] | infill1
            iou1 = mask_iou(done1, it["truth"])

            # Extract d and guess for Step-2 feedback
            guess, prev_d = "", ""
            clean_raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            js, je = clean_raw.find("{"), clean_raw.rfind("}")
            if js != -1 and je > js:
                try:
                    obj = json.loads(clean_raw[js:je + 1])
                    guess = str(obj.get("shape_guess", ""))
                    prev_d = str(obj.get("d", obj.get("svg", "")))
                except Exception:
                    pass
            if not prev_d:
                prev_d = clean_raw[:600]

            step1_recs.append({
                "kind": it["kind"],
                "key": it["key"],
                "hidden": it["hidden"],
                "iou_nothing": mask_iou(it["visible"], it["truth"]),
                "iou_step1": iou1,
                "parsed1": bool(polys_norm),
                "guess": guess,
                "d1": prev_d,
                "tokens1": len(res.outputs[0].token_ids),
            })

            if args.agentic_steps >= 2:
                im2 = render_panel(it["rgb"], it["visible"], it["cover"], it["crop"], it["jpairs"], pred_infill=infill1)
                step2_convs.append(build_step2_messages(im2, prev_d, guess, it["polys"], it["jpairs"]))

        # --- Step 2 (Agentic render & self-correct) ---
        parse_ok2 = 0
        dt2 = 0.0
        if args.agentic_steps >= 2:
            t2 = time.time()
            outs2 = llm.chat(step2_convs, sp, chat_template_kwargs={"enable_thinking": enable_think})
            dt2 = time.time() - t2
            print(f"[PROBE] think={think_mode} Step-2: {len(items)} items in {dt2:.1f}s ({dt2/len(items):.2f}s/item)", flush=True)

            for it, rec, res in zip(items, step1_recs, outs2):
                raw2 = res.outputs[0].text
                polys_norm2 = extract_svg_polys(raw2)
                if polys_norm2:
                    parse_ok2 += 1
                    polys_px2 = [norm_to_px(p, it["crop"]) for p in polys_norm2]
                    pred_m2 = rasterize_polys_evenodd(polys_px2, SIZE, ss=2)
                    done2 = it["visible"] | (pred_m2 & it["cover"])
                    rec["iou_step2"] = mask_iou(done2, it["truth"])
                    rec["parsed2"] = True
                else:
                    # Fallback to step 1 if step 2 fails to parse
                    rec["iou_step2"] = rec["iou_step1"]
                    rec["parsed2"] = False
                rec["tokens2"] = len(res.outputs[0].token_ids)
                rec["raw2_tail"] = re.sub(r"<think>.*?</think>", "", raw2, flags=re.DOTALL).strip()[:500]

        # Save detailed per-item records
        rec_path = out_dir / f"records_think_{think_mode}.jsonl"
        with open(rec_path, "w", encoding="utf-8") as f:
            for r in step1_recs:
                f.write(json.dumps(r) + "\n")

        # Collect scores
        tag = f"thk_{think_mode}"
        logo_recs = [r for r in step1_recs if r["kind"] == "logo"]
        let_recs = [r for r in step1_recs if r["kind"] == "letter"]
        logo_scores[f"{tag}_s1"] = np.array([r["iou_step1"] for r in logo_recs])
        if args.agentic_steps >= 2:
            logo_scores[f"{tag}_s2"] = np.array([r["iou_step2"] for r in logo_recs])
        if let_recs:
            letter_scores[f"{tag}_s1"] = np.array([r["iou_step1"] for r in let_recs])
            if args.agentic_steps >= 2:
                letter_scores[f"{tag}_s2"] = np.array([r["iou_step2"] for r in let_recs])

        summary_json["modes"][think_mode] = {
            "step1_s": round(dt1, 1),
            "step2_s": round(dt2, 1),
            "parse_ok_s1": f"{parse_ok1}/{len(items)}",
            "parse_ok_s2": f"{parse_ok2}/{len(items)}" if args.agentic_steps >= 2 else "n/a",
            "logo_iou_s1": float(np.mean([r["iou_step1"] for r in logo_recs])),
            "logo_iou_s2": float(np.mean([r["iou_step2"] for r in logo_recs])) if args.agentic_steps >= 2 else None,
            "letter_iou_s1": float(np.mean([r["iou_step1"] for r in let_recs])) if let_recs else None,
            "letter_iou_s2": float(np.mean([r["iou_step2"] for r in let_recs])) if (let_recs and args.agentic_steps >= 2) else None,
        }

    logo_hidden = np.array([it["hidden"] for it in items if it["kind"] == "logo"])
    print_summary(f"REAL LOGOS ({len(logo_hidden)} stratified shapes) — {Path(args.model).name}", logo_hidden, logo_scores)
    if len(letter_nothing) > 0:
        let_hidden = np.array([it["hidden"] for it in items if it["kind"] == "letter"])
        print_summary(f"CAPITAL LETTERS ({len(let_hidden)} shapes) — {Path(args.model).name}", let_hidden, letter_scores)

    summary_json["logo_baselines"] = {k: float(v.mean()) for k, v in logo_baselines.items()}
    (out_dir / "summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\n[PROBE] Saved summary -> {out_dir / 'summary.json'}", flush=True)


def selftest():
    """Fast local sanity tests on SVG parser (M/L/C/Q/A/Z, holes, primitives), cropper, renderer."""
    # 1. Circle via two SVG arcs (A)
    d_circle = "M 300 500 A 200 200 0 1 0 700 500 A 200 200 0 1 0 300 500 Z"
    polys = extract_svg_polys(json.dumps({"shape_guess": "circle", "d": d_circle}))
    assert len(polys) == 1 and len(polys[0]) > 40
    crop = (0.0, 0.0, float(SIZE))
    m_circle = rasterize_polys_evenodd([norm_to_px(p, crop) for p in polys], SIZE, ss=2)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    gt_circle = ((xx - SIZE * 0.5) ** 2 + (yy - SIZE * 0.5) ** 2) <= (SIZE * 0.2) ** 2
    iou_c = mask_iou(m_circle, gt_circle)
    assert iou_c > 0.985, f"Circle arc IoU too low: {iou_c}"

    # 2. Donut (even-odd hole)
    d_donut = (
        "M 200 200 L 800 200 L 800 800 L 200 800 Z "
        "M 400 400 L 600 400 L 600 600 L 400 600 Z"
    )
    polys_d = extract_svg_polys(f"<think>checking</think>```json\n{{\"d\": \"{d_donut}\"}}\n```")
    assert len(polys_d) == 2
    m_donut = rasterize_polys_evenodd([norm_to_px(p, crop) for p in polys_d], SIZE, ss=2)
    assert not m_donut[SIZE // 2, SIZE // 2], "Donut center should be hollow!"
    assert m_donut[int(SIZE * 0.3), int(SIZE * 0.3)], "Donut ring should be filled!"

    # 3. Cubic Bezier + primitive <circle>
    p_cub = extract_svg_polys("M 100 100 C 100 500 900 500 900 100 Z")
    assert len(p_cub) == 1 and len(p_cub[0]) >= 24
    p_prim = extract_svg_polys('<svg><circle cx="500" cy="500" r="200"/></svg>')
    assert len(p_prim) == 1

    # 4. Crop + panel render
    cover = (yy > 170) & (yy < 214)
    vis = gt_circle & (~cover)
    crop2 = compute_crop(vis, cover)
    polys_v, jpairs = visible_contours_and_junctions(vis, cover, crop2)
    rgb = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    rgb[vis] = (30, 50, 120)
    rgb[cover] = (220, 60, 40)
    im = render_panel(rgb, vis, cover, crop2, jpairs, pred_infill=(gt_circle & cover))
    assert im.size == (1028, 512)
    msgs = build_step1_messages(im, polys_v, jpairs)
    assert msgs[0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
    print(f"[SELFTEST] ALL PASSED (circle_arc_iou={iou_c:.4f}, crop={crop2}, vis_contours={len(polys_v)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")

    bl = sub.add_parser("build-letters")
    bl.add_argument("out", type=Path)
    bl.add_argument("--n", type=int, default=20)
    bl.add_argument("--seed", type=int, default=42)

    rn = sub.add_parser("run")
    rn.add_argument("--model", required=True)
    rn.add_argument("--queries-dir", required=True)
    rn.add_argument("--letters", default="")
    rn.add_argument("--out", required=True)
    rn.add_argument("--tp", type=int, default=1)
    rn.add_argument("--eager", action="store_true")
    rn.add_argument("--thinking", choices=("off", "on", "both"), default="both")
    rn.add_argument("--agentic-steps", type=int, default=2)
    rn.add_argument("--per-bucket", type=int, default=15)
    rn.add_argument("--seed", type=int, default=42)
    rn.add_argument("--max-model-len", type=int, default=8192)
    rn.add_argument("--max-num-seqs", type=int, default=64)
    rn.add_argument("--gpu-mem-util", type=float, default=0.85)
    rn.add_argument("--max-tokens-nothink", type=int, default=700)
    rn.add_argument("--max-tokens-think", type=int, default=3500)

    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
    elif args.cmd == "build-letters":
        build_letters_npz(args.out, n_letters=args.n, seed=args.seed)
    elif args.cmd == "run":
        run_probe(args)


if __name__ == "__main__":
    main()
