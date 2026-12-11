"""SVG rasterization.

Backed by Vello (GPU via ``wgpu`` by default, with automatic fallback to ``vello_cpu``)
through ``inkvec._inkvec``, matching the Rust core in ``crates/inkvec-sr``. The previous
``resvg`` renderer remains available as the ``"legacy"`` engine (via ``set_engine("legacy")``
or ``INKVEC_SVG_ENGINE=legacy``).
"""
from __future__ import annotations

import io
import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from PIL import Image

SVG_NS = "http://www.w3.org/2000/svg"

_DEFAULT_ENGINE: str | None = None
_DEFAULT_DEVICE: str | None = None


class RenderError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _native_inkvec():
    try:
        from inkvec import _inkvec  # type: ignore
        if hasattr(_inkvec, "_render_svg_rgba"):
            return _inkvec
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def _resvg_backend():
    try:
        import resvg_py  # type: ignore
    except ImportError as e:  # pragma: no cover
        raise RenderError(
            "No SVG renderer available. Build inkvec-py (`maturin develop --release`) "
            "or install resvg-py (`pip install resvg-py`)."
        ) from e
    return resvg_py


def set_engine(engine: str | None = "vello", device: str | None = "gpu") -> None:
    """Configure the active SVG engine (``"vello"`` or ``"legacy"``) and device (``"gpu"`` or ``"cpu"``).

    Pass ``None`` to defer to ``INKVEC_SVG_ENGINE`` / ``INKVEC_VELLO_DEVICE`` environment
    variables (which default to ``"vello"`` and ``"gpu"``).
    """
    global _DEFAULT_ENGINE, _DEFAULT_DEVICE
    if engine is not None:
        eng = engine.strip().lower()
        if eng in ("resvg",):
            eng = "legacy"
        if eng not in ("vello", "legacy"):
            raise ValueError(f"Unknown SVG engine {engine!r}; expected 'vello' or 'legacy'")
        _DEFAULT_ENGINE = eng
    else:
        _DEFAULT_ENGINE = None

    if device is not None:
        dev = device.strip().lower()
        if dev in ("auto", "default"):
            dev = "gpu"
        if dev not in ("gpu", "cpu"):
            raise ValueError(f"Unknown Vello device {device!r}; expected 'gpu' or 'cpu'")
        _DEFAULT_DEVICE = dev
    else:
        _DEFAULT_DEVICE = None

    native = _native_inkvec()
    if native is not None:
        native._set_svg_engine(_DEFAULT_ENGINE, _DEFAULT_DEVICE)


def get_engine() -> tuple[str, str]:
    """Return ``(engine, device)`` currently configured (e.g. ``('vello', 'gpu')``)."""
    eng = _DEFAULT_ENGINE or os.environ.get("INKVEC_SVG_ENGINE", "vello").strip().lower()
    if eng in ("resvg",):
        eng = "legacy"
    if eng not in ("vello", "legacy"):
        eng = "vello"

    dev = _DEFAULT_DEVICE or os.environ.get("INKVEC_VELLO_DEVICE", "gpu").strip().lower()
    if dev in ("auto", "default"):
        dev = "gpu"
    if dev not in ("gpu", "cpu"):
        dev = "gpu"
    return eng, dev


def engine_info() -> str:
    """Return a human-readable identifier of the active backend:
    ``'vello-gpu'``, ``'vello-cpu'``, ``'legacy-resvg'``, or ``'legacy-resvg-py'``.
    """
    eng, dev = get_engine()
    native = _native_inkvec()
    if native is not None:
        native._set_svg_engine(eng, dev)
        return str(native._svg_engine_info())
    return "legacy-resvg-py"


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


def _resolve_engine(engine: str | None, device: str | None) -> tuple[str, str]:
    eng, dev = get_engine()
    if engine is not None:
        eng = "legacy" if engine.strip().lower() == "resvg" else engine.strip().lower()
    if device is not None:
        dev = device.strip().lower()
    return eng, dev


def _prepare_svg(svg: str, width: int, height: int, margin: float) -> str:
    svg, _ = normalize_svg(svg)
    return fit_viewbox(svg, width, height, margin)


def _render_rgba_u8_prepared(
    svg: str,
    w: int,
    h: int,
    *,
    crisp: bool = False,
    bg: tuple[int, int, int, int] | None = None,
    eng: str,
    dev: str,
) -> np.ndarray:
    native = _native_inkvec()
    if native is not None:
        try:
            raw = native._render_svg_rgba(svg, w, h, eng, dev, bool(crisp), bg)
            return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
        except Exception as e:
            raise RenderError(str(e)) from e

    sr = "crisp_edges" if crisp else "geometric_precision"
    out = _resvg_backend().svg_to_bytes(svg_string=svg, width=w, height=h, shape_rendering=sr)
    if isinstance(out, list):
        out = bytes(out)
    img = Image.open(io.BytesIO(out)).convert("RGBA")
    if img.size != (w, h):
        img = img.resize((w, h), Image.NEAREST if crisp else Image.LANCZOS)
    arr = np.asarray(img, dtype=np.uint8).copy()
    if bg is not None:
        a = arr[..., 3:4].astype(np.float32) * (1.0 / 255.0)
        ba = bg[3] / 255.0
        bg_rgb = np.asarray(bg[:3], dtype=np.float32) * ba
        out_a = a[..., 0] + ba * (1.0 - a[..., 0])
        rgb_pre = arr[..., :3].astype(np.float32) * a + bg_rgb * (1.0 - a)
        safe = out_a > 1e-6
        rgb = np.zeros_like(rgb_pre)
        rgb[safe] = np.clip(rgb_pre[safe] / out_a[safe, None], 0.0, 255.0)
        arr[..., :3] = np.rint(rgb).astype(np.uint8)
        arr[..., 3] = np.rint(np.clip(out_a * 255.0, 0.0, 255.0)).astype(np.uint8)
    return arr


def _box_downsample_rgba_u8(
    hi: np.ndarray,
    w: int,
    h: int,
    ss: int,
    opaque_bg: bool,
) -> np.ndarray:
    f = hi.astype(np.float32) * (1.0 / 255.0)
    if opaque_bg:
        avg = f.reshape(h, ss, w, ss, 4).mean(axis=(1, 3))
        avg[..., 3] = 1.0
        return np.rint(np.clip(avg, 0.0, 1.0) * 255.0).astype(np.uint8)

    area = float(ss * ss)
    a = f[..., 3:4]
    sum_rgb = (f[..., :3] * a).reshape(h, ss, w, ss, 3).sum(axis=(1, 3))
    sum_a = a[..., 0].reshape(h, ss, w, ss).sum(axis=(1, 3))
    avg_a = sum_a / area
    out = np.zeros((h, w, 4), dtype=np.float32)
    mask = avg_a > 1e-7
    out[mask, :3] = np.clip(sum_rgb[mask] / sum_a[mask, None], 0.0, 1.0)
    out[..., 3] = np.clip(avg_a, 0.0, 1.0)
    return np.rint(out * 255.0).astype(np.uint8)


def render_rgba_u8(
    svg: str,
    width: int,
    height: int,
    margin: float = 0.0,
    *,
    crisp: bool = False,
    engine: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Rasterize to an ``(H, W, 4)`` uint8 RGBA array, straight (unpremultiplied)."""
    w, h = int(width), int(height)
    prepped = _prepare_svg(svg, w, h, margin)
    eng, dev = _resolve_engine(engine, device)
    return _render_rgba_u8_prepared(prepped, w, h, crisp=crisp, bg=None, eng=eng, dev=dev)


def render_aa_rgba_u8(
    svg: str,
    width: int,
    height: int,
    ss: int = 8,
    margin: float = 0.0,
    *,
    crisp: bool = False,
    bg: tuple[int, int, int, int] | None = None,
    on_white: bool = False,
    engine: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Rasterize at ``ss``x supersampling and box-downsample to ``(H, W, 4)`` uint8 RGBA.

    When using the native ``vello-gpu`` backend, both the supersampled render and the
    ``ss x ss`` box-average execute on the GPU so only ``(H, W)`` pixels are read back.
    """
    w, h, ss_i = int(width), int(height), int(ss)
    if w <= 0 or h <= 0 or ss_i <= 0:
        raise RenderError(f"invalid render dimensions {w}x{h} ss={ss_i}")
    eff_bg = (255, 255, 255, 255) if (on_white and bg is None) else bg
    prepped = _prepare_svg(svg, w, h, margin)
    eng, dev = _resolve_engine(engine, device)

    native = _native_inkvec()
    if native is not None and hasattr(native, "_render_svg_aa"):
        try:
            raw = native._render_svg_aa(prepped, w, h, ss_i, eng, dev, bool(crisp), eff_bg)
            return np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)).copy()
        except Exception as e:
            raise RenderError(str(e)) from e

    hi = _render_rgba_u8_prepared(
        prepped, w * ss_i, h * ss_i, crisp=crisp, bg=eff_bg, eng=eng, dev=dev
    )
    if ss_i == 1:
        return hi
    opaque_bg = eff_bg is not None and eff_bg[3] == 255
    return _box_downsample_rgba_u8(hi, w, h, ss_i, opaque_bg)


def render(
    svg: str,
    width: int,
    height: int,
    margin: float = 0.0,
    *,
    engine: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Rasterize to an ``(H, W, 4)`` float32 RGBA array in [0, 1], straight (unpremultiplied)."""
    u8 = render_rgba_u8(svg, width, height, margin, crisp=False, engine=engine, device=device)
    return u8.astype(np.float32) * (1.0 / 255.0)


def render_aa(
    svg: str,
    width: int,
    height: int,
    ss: int = 8,
    margin: float = 0.0,
    *,
    crisp: bool = False,
    on_white: bool = False,
    engine: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Rasterize with ``ss``x supersampling and box-downsampling to float32 in [0, 1].

    Returns ``(H, W, 3)`` RGB when ``on_white=True``, or ``(H, W, 4)`` straight RGBA
    otherwise.
    """
    u8 = render_aa_rgba_u8(
        svg,
        width,
        height,
        ss=ss,
        margin=margin,
        crisp=crisp,
        on_white=on_white,
        engine=engine,
        device=device,
    )
    arr = u8.astype(np.float32) * (1.0 / 255.0)
    return arr[..., :3] if on_white else arr


def render_to_png(
    svg: str,
    width: int,
    height: int,
    *,
    crisp: bool = False,
    engine: str | None = None,
    device: str | None = None,
) -> bytes:
    w, h = int(width), int(height)
    svg, _ = normalize_svg(svg)
    svg = fit_viewbox(svg, w, h)
    eng, dev = get_engine()
    if engine is not None:
        eng = "legacy" if engine.strip().lower() == "resvg" else engine.strip().lower()
    if device is not None:
        dev = device.strip().lower()

    native = _native_inkvec()
    if native is not None:
        try:
            return bytes(native._render_svg_png(svg, w, h, eng, dev, bool(crisp), None))
        except Exception as e:
            raise RenderError(str(e)) from e

    sr = "crisp_edges" if crisp else "geometric_precision"
    out = _resvg_backend().svg_to_bytes(svg_string=svg, width=w, height=h, shape_rendering=sr)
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


def show_through(rgba: np.ndarray) -> np.ndarray:
    """Per-pixel background visibility in [0, 1] — i.e. ``1 - alpha``.

    Rendering the same SVG over two different backgrounds and differencing is the
    robust way to detect seams and gaps; this is the cheap equivalent when the
    renderer gives us a real alpha channel.
    """
    return 1.0 - rgba[..., 3]
