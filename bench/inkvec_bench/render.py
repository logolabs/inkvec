"""SVG rasterization.

Backed by resvg (via ``resvg-py``), deliberately: it is the same renderer family the
Rust core will use, so harness measurements and engine self-checks agree. Anti-aliasing
quality matters here — a renderer that snaps edges to pixels would hide exactly the
differences this benchmark exists to measure.
"""
from __future__ import annotations

import io
import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

SVG_NS = "http://www.w3.org/2000/svg"


class RenderError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _backend():
    try:
        import resvg_py  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RenderError(
            "No SVG renderer available. Install with: pip install resvg-py\n"
            "(cairosvg is not used: it needs a native cairo DLL that is absent on "
            "typical Windows installs.)"
        ) from e
    return resvg_py


#: Where `cargo build --release --manifest-path bench/raster/Cargo.toml` leaves its library.
NATIVE_DIR = Path(__file__).resolve().parents[1] / "raster" / "target" / "release"
NATIVE_NAMES = ("libinkvec_raster.so", "libinkvec_raster.dylib", "inkvec_raster.dll")


@lru_cache(maxsize=1)
def _native():
    """The gate's own renderer (`bench/raster`), or None if it has not been built: the pixels
    of `resvg_py`, sooner. `INKVEC_RASTER=0` in the environment leaves it out."""
    found = [NATIVE_DIR / name for name in NATIVE_NAMES if (NATIVE_DIR / name).exists()]
    if not found or os.environ.get("INKVEC_RASTER") == "0":
        return None
    import ctypes
    draw = ctypes.CDLL(str(found[0])).inkvec_raster
    draw.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
                     ctypes.c_void_p]
    draw.restype = ctypes.c_int32
    return draw


_LEN_RE = re.compile(r"^\s*([0-9.eE+-]+)\s*(px)?\s*$")


def _parse_len(value: str | None) -> float | None:
    if not value:
        return None
    m = _LEN_RE.match(value)
    return float(m.group(1)) if m else None


def normalize_svg(svg: str) -> tuple[str, tuple[float, float]]:
    """Ensure the SVG has a viewBox, so requesting a render size scales rather than pads.

    Tracer output frequently carries ``width``/``height`` but no ``viewBox`` (VTracer
    does this). Without a viewBox the meaning of a requested output size is
    renderer-dependent. We inject one and return the intrinsic user-unit size.
    """
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        raise RenderError(f"unparseable SVG: {e}") from e

    vb = root.get("viewBox")
    if vb:
        parts = [float(p) for p in re.split(r"[,\s]+", vb.strip()) if p]
        if len(parts) == 4:
            return svg, (parts[2], parts[3])

    w = _parse_len(root.get("width"))
    h = _parse_len(root.get("height"))
    if w and h:
        root.set("viewBox", f"0 0 {w} {h}")
        return ET.tostring(root, encoding="unicode"), (w, h)

    raise RenderError("SVG has neither viewBox nor usable width/height")


def _root_size(svg: str, width: int, height: int) -> str:
    """Give the root the requested aspect when its own ``width``/``height`` disagree.

    The backend draws the viewBox into the root's own viewport and then scales that
    viewport to the requested size, independently in x and y. Widening the viewBox (see
    `fit_viewbox`) therefore does nothing for a file that also says ``width="98.829"
    height="57.306"``: the square viewBox is fitted into a 98.8 x 57.3 viewport and the
    512 x 512 request squeezes it 1.72x. That is how the gallery's SCM logo arrived with
    its round halftone dots drawn as tall ellipses and dark resampling caps (2026-09-26).
    A root whose size already has the requested aspect is left alone, so the curated
    corpus (square files, square requests) renders byte for byte as before.
    """
    m = re.search(r"<svg\b[^>]*>", svg)
    if not m or width <= 0 or height <= 0:
        return svg
    tag = m.group(0)
    mw = re.search(r'\swidth="([^"]*)"', tag)
    mh = re.search(r'\sheight="([^"]*)"', tag)
    w, h = _parse_len(mw.group(1)) if mw else None, _parse_len(mh.group(1)) if mh else None
    if not w or not h or abs(w / h - width / height) < 1e-6:
        return svg
    new = re.sub(r'\swidth="[^"]*"', f' width="{width}"', tag, count=1)
    new = re.sub(r'\sheight="[^"]*"', f' height="{height}"', new, count=1)
    return svg[: m.start()] + new + svg[m.end():]


def fit_viewbox(svg: str, width: int, height: int, margin: float = 0.0) -> str:
    """Expand the viewBox (centred) to the requested aspect so the backend renders exactly
    ``width x height`` at a uniform scale.

    Without this a 1984x400 logo asked for at 512x512 came back 512x104 and was then
    stretched 4.9x vertically with Lanczos: horizontal edges six pixels soft, ringing
    beside them, letters five times too tall. The tracer then found a phantom ink in the
    soft ramps and the lettering came out wrong (2026-09-05). A square viewBox at a
    square request is untouched, so the curated corpus is unchanged.
    """
    svg = _root_size(svg, width, height)
    m0 = re.search(r'viewBox="([^"]+)"', svg)
    if not m0:
        return svg
    try:
        x, y, w, h = [float(v) for v in re.split(r"[ ,]+", m0.group(1).strip())]
    except ValueError:
        return svg
    if w <= 0 or h <= 0 or width <= 0 or height <= 0:
        return svg
    if margin > 0:
        # Breathing room on every side, as a fraction of the larger extent, so no
        # artwork is flush with the raster edge.
        m = margin * max(w, h)
        x, y, w, h = x - m, y - m, w + 2 * m, h + 2 * m
    want, have = width / height, w / h
    if abs(want - have) < 1e-6:
        return svg[: m0.start(1)] + f"{x:g} {y:g} {w:g} {h:g}" + svg[m0.end(1):] if margin > 0 else svg
    if want > have:
        nw = h * want
        x -= (nw - w) / 2
        w = nw
    else:
        nh = w / want
        y -= (nh - h) / 2
        h = nh
    return svg[: m0.start(1)] + f"{x:g} {y:g} {w:g} {h:g}" + svg[m0.end(1):]


def pixels(svg: str, width: int, height: int, margin: float = 0.0,
           resample: int = Image.LANCZOS) -> np.ndarray:
    """Rasterize to an ``(H, W, 4)`` uint8 RGBA array, straight (unpremultiplied).
    `resample` is how a picture that came back at another size is brought to this one."""
    svg, _ = normalize_svg(svg)
    width, height = int(width), int(height)
    svg = fit_viewbox(svg, width, height, margin)
    # The gate's own renderer holds no fonts and reads no pictures.
    if (draw := _native()) and "<text" not in svg and "<image" not in svg:
        raw = svg.encode("utf-8")
        out = np.empty((height, width, 4), dtype=np.uint8)
        if draw(raw, len(raw), width, height, out.ctypes.data):
            return out
    png = _backend().svg_to_bytes(svg_string=svg, width=width, height=height)
    img = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
    if img.size != (width, height):
        img = img.resize((width, height), resample)
    return np.asarray(img, dtype=np.uint8)


def render(svg: str, width: int, height: int, margin: float = 0.0) -> np.ndarray:
    """Rasterize to an ``(H, W, 4)`` float32 RGBA array in [0, 1], straight (unpremultiplied)."""
    return pixels(svg, width, height, margin).astype(np.float32) / 255.0


def render_to_png(svg: str, width: int, height: int) -> bytes:
    svg, _ = normalize_svg(svg)
    svg = fit_viewbox(svg, int(width), int(height))
    out = _backend().svg_to_bytes(svg_string=svg, width=int(width), height=int(height))
    return bytes(out) if isinstance(out, list) else out


def load_rgba(path) -> np.ndarray:
    """Load a PNG as ``(H, W, 4)`` float32 RGBA in [0, 1]."""
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0


def save_rgba(arr: np.ndarray, path) -> None:
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="RGBA").save(path)


def composite(rgba: np.ndarray, bg: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Composite straight RGBA over a solid background, returning ``(H, W, 3)`` float32."""
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + np.asarray(bg, dtype=np.float32) * (1.0 - a)


def over_white(rgba8: np.ndarray) -> np.ndarray:
    """8-bit straight RGBA over a white page as 8-bit RGB: `composite` rounded half up. Only
    the partly covered pixels need the arithmetic."""
    px = rgba8.reshape(-1, 4)
    out = px[:, :3].copy()
    out[px[:, 3] == 0] = 255
    part = partly_covered(px)
    over = composite(px[part].astype(np.float32) / 255.0)
    out[part] = (np.clip(over, 0, 1) * 255 + 0.5).astype(np.uint8)
    return out.reshape(*rgba8.shape[:-1], 3)


def partly_covered(px: np.ndarray) -> np.ndarray:
    """Indices of the pixels among the RGBA rows `px` that are neither solid nor empty."""
    return np.flatnonzero(px[:, 3] - 1 < 254)        # 0 wraps round to 255


def show_through(rgba: np.ndarray) -> np.ndarray:
    """Per-pixel background visibility in [0, 1] — i.e. ``1 - alpha``.

    Rendering the same SVG over two different backgrounds and differencing is the
    robust way to detect seams and gaps; this is the cheap equivalent when the
    renderer gives us a real alpha channel.
    """
    return 1.0 - rgba[..., 3]
