#!/usr/bin/env python3
"""Generate Inkvec Studio's binary assets from the shapes that define them.

Everything this writes is derived, not drawn by hand, so that the app icon, the installer
bitmaps and the five bundled samples can be regenerated after any change to the marks
below rather than being opaque blobs in the tree.

    python3 studio/tools/make_assets.py            # writes into studio/
    python3 studio/tools/make_assets.py --check    # fails if anything is stale

The app icon is the Inkvec droplet from `web/logo.svg`, in copper on a transparent
ground, rasterised here from the same path the app draws in its bar. Nothing is copied by
hand: change the mark and every icon follows.

Dependencies: Pillow, the version named in PILLOW below for `--check` to pass. ICNS is assembled here rather than left to Pillow, whose writer is
platform-dependent; the container is a magic word, a length and a run of tagged PNGs.
"""

from __future__ import annotations

import argparse
import functools
import io
import math
import re
import struct
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ICONS = ROOT / "src-tauri" / "icons"
INSTALLER = ROOT / "src-tauri" / "installer"
SAMPLES = ROOT / "src-tauri" / "samples"
ASSETS = ROOT / "src" / "assets"
FONTS = ROOT / "public" / "fonts"
# The Inkvec mark, as the site serves it. Copied rather than re-drawn so the app cannot
# show a mark the rest of the project has moved on from; `--check` fails if it has.
SITE_LOGO = ROOT.parent / "web" / "logo.svg"

# The palette, from the design system. Named here so the mark and the installer art
# cannot drift apart.
COPPER = (201, 117, 74)
CREAM = (250, 248, 245)
PIXEL_DIM = (154, 147, 140)
PIXEL_LIT = (207, 199, 191)
CARD = (42, 39, 36)
STAGE = (20, 18, 16)
VOID = (12, 10, 9)

# Supersampling factor. Everything is drawn large and reduced, which is where the
# anti-aliasing comes from — and anti-aliasing is the whole subject of this app, so the
# samples in particular have to have real coverage at their edges.
SS = 8


# --------------------------------------------------------------------------- drawing ---


def cubic(p0, p1, p2, p3, steps=96):
    """Points along one cubic Bezier."""
    out = []
    for i in range(steps + 1):
        t = i / steps
        u = 1 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        out.append((x, y))
    return out


class _Scan:
    """Just enough of an SVG path reader for the mark: numbers, and arc flags.

    Arc flags are single characters that may be run together with the number after them
    (`0 00-67.1`), which is why a generic split on whitespace and signs is not enough.
    """

    _NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

    def __init__(self, d: str):
        self.d = d
        self.i = 0

    def _skip(self) -> None:
        while self.i < len(self.d) and self.d[self.i] in " \t\r\n,":
            self.i += 1

    def command(self) -> str | None:
        self._skip()
        if self.i < len(self.d) and self.d[self.i].isalpha():
            c = self.d[self.i]
            self.i += 1
            return c
        return None

    def more(self) -> bool:
        self._skip()
        return self.i < len(self.d) and not self.d[self.i].isalpha()

    def num(self) -> float:
        self._skip()
        m = self._NUM.match(self.d, self.i)
        if not m:
            raise ValueError(f"expected a number at {self.i} in the mark's path")
        self.i = m.end()
        return float(m.group())

    def flag(self) -> bool:
        self._skip()
        c = self.d[self.i]
        self.i += 1
        return c == "1"


def _arc(p0, rx, ry, phi_deg, large, sweep, p1, steps_per_turn=64):
    """Points along an SVG elliptical arc, endpoint form (SVG 1.1, F.6.5)."""
    (x1, y1), (x2, y2) = p0, p1
    if rx == 0 or ry == 0 or p0 == p1:
        return [p1]
    phi = math.radians(phi_deg)
    cp, sp = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    rx, ry = abs(rx), abs(ry)
    lam = x1p**2 / rx**2 + y1p**2 / ry**2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx**2 * ry**2 - rx**2 * y1p**2 - ry**2 * x1p**2
    den = rx**2 * y1p**2 + ry**2 * x1p**2
    co = math.sqrt(max(0.0, num / den)) * (-1 if large == sweep else 1)
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx = cp * cxp - sp * cyp + (x1 + x2) / 2
    cy = sp * cxp + cp * cyp + (y1 + y2) / 2

    def angle(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    t1 = angle(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = angle((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dt > 0:
        dt -= 2 * math.pi
    elif sweep and dt < 0:
        dt += 2 * math.pi
    n = max(4, math.ceil(abs(dt) / (2 * math.pi) * steps_per_turn))
    out = []
    for k in range(1, n + 1):
        t = t1 + dt * k / n
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        out.append((cp * ex - sp * ey + cx, sp * ex + cp * ey + cy))
    out[-1] = p1
    return out


def _path_polygons(d: str) -> list[list[tuple[float, float]]]:
    """Every subpath of `d` as a polygon. Lines, cubics and arcs; that is all the mark uses."""
    sc = _Scan(d)
    polys: list[list[tuple[float, float]]] = []
    cur = start = (0.0, 0.0)
    poly: list[tuple[float, float]] = []
    cmd = None
    while True:
        c = sc.command()
        if c is None:
            if not sc.more():
                break
            c = cmd  # implicit repeat; after a moveto that means lineto
            if c in ("M", "m"):
                c = "L" if c == "M" else "l"
        cmd = c
        rel = c.islower()
        u = c.upper()
        if u == "Z":
            if poly:
                polys.append(poly)
            poly, cur = [], start
            continue
        if u == "M":
            if poly:
                polys.append(poly)
            x, y = sc.num(), sc.num()
            cur = (cur[0] + x, cur[1] + y) if rel else (x, y)
            start = cur
            poly = [cur]
        elif u == "L":
            x, y = sc.num(), sc.num()
            cur = (cur[0] + x, cur[1] + y) if rel else (x, y)
            poly.append(cur)
        elif u == "H":
            x = sc.num()
            cur = (cur[0] + x if rel else x, cur[1])
            poly.append(cur)
        elif u == "V":
            y = sc.num()
            cur = (cur[0], cur[1] + y if rel else y)
            poly.append(cur)
        elif u == "C":
            v = [sc.num() for _ in range(6)]
            if rel:
                v = [v[i] + cur[i % 2] for i in range(6)]
            poly += cubic(cur, (v[0], v[1]), (v[2], v[3]), (v[4], v[5]), steps=24)[1:]
            cur = (v[4], v[5])
        elif u == "A":
            rx, ry, rot = sc.num(), sc.num(), sc.num()
            large, sweep = sc.flag(), sc.flag()
            x, y = sc.num(), sc.num()
            end = (cur[0] + x, cur[1] + y) if rel else (x, y)
            poly += _arc(cur, rx, ry, rot, large, sweep, end)
            cur = end
        else:
            raise ValueError(f"the mark's path uses '{c}', which this reader does not implement")
    if poly:
        polys.append(poly)
    return polys


@functools.lru_cache(maxsize=None)
def _mark_geometry():
    """The mark's polygons and its viewBox, from the same SVG the app draws in its bar."""
    svg = mono_mark().decode("utf-8")
    vb = re.search(r'viewBox="([^"]+)"', svg)
    box = tuple(float(v) for v in vb.group(1).split())
    polys = [p for d in re.findall(r'<path[^>]*\sd="([^"]+)"', svg) for p in _path_polygons(d)]
    return polys, box


def mark_image(height: int, ss: int | None = None) -> Image.Image:
    """The mark in copper on a transparent ground, exactly `height` px tall and as wide as it is.

    Filled even-odd, like the SVG: each subpath is drawn into its own bitmap and the
    bitmaps are XORed, which is what turns the head and the chevron into holes.
    """
    polys, (vx, vy, vw, vh) = _mark_geometry()
    ss = ss or (SS if height <= 256 else 4)
    width = max(1, round(height * vw / vh))
    k = height * ss / vh
    acc = None
    for poly in polys:
        m = Image.new("1", (width * ss, height * ss), 0)
        ImageDraw.Draw(m).polygon([((x - vx) * k, (y - vy) * k) for x, y in poly], fill=1)
        acc = m if acc is None else ImageChops.logical_xor(acc, m)
    alpha = acc.convert("L").resize((width, height), Image.LANCZOS)
    img = Image.new("RGBA", (width, height), COPPER + (0,))
    img.putalpha(alpha)
    return img


def icon(size: int) -> Image.Image:
    """The app icon at `size` px: the Inkvec droplet, copper, on a transparent ground.

    No tile. Windows and Linux draw an icon straight onto the taskbar, and a copper mark
    with nothing behind it reads on both a light one and a dark one. The mark is taller
    than it is wide, so its *height* sets the size, with a small margin so the tip and the
    base are not clipped by whatever draws the icon.
    """
    margin = 0.04 if size <= 20 else 0.06
    mark = mark_image(max(1, round(size * (1 - 2 * margin))))
    img = Image.new("RGBA", (size, size), COPPER + (0,))
    img.alpha_composite(mark, ((size - mark.width) // 2, (size - mark.height) // 2))
    return img


def icns(images: dict[str, Image.Image]) -> bytes:
    """Assemble an ICNS from tagged PNGs."""
    chunks = b""
    for tag, img in images.items():
        buf = _png_bytes(img)
        chunks += tag.encode("ascii") + struct.pack(">I", len(buf) + 8) + buf
    return b"icns" + struct.pack(">I", len(chunks) + 8) + chunks


def _png_bytes(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


# ------------------------------------------------------------------------- installer ---


def installer_sidebar() -> Image.Image:
    """NSIS sidebar. 164 x 314, and that size is not negotiable."""
    w, h = 164, 314
    img = Image.new("RGB", (w * SS, h * SS), VOID)
    d = ImageDraw.Draw(img)
    for y in range(h * SS):
        t = (y / (h * SS)) ** 0.8
        c = tuple(round(CARD[i] + (VOID[i] - CARD[i]) * t) for i in range(3))
        d.line([(0, y), (w * SS, y)], fill=c)

    # A copper spotlight bleeding from the top right, as in the design.
    glow = Image.new("L", (w * SS, h * SS), 0)
    gd = ImageDraw.Draw(glow)
    cx, cy, rad = int(w * SS * 0.8), int(h * SS * 0.1), int(w * SS * 0.95)
    for i in range(48, 0, -1):
        r = rad * i / 48
        gd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(56 * (1 - i / 48) ** 2))
    img = Image.composite(Image.new("RGB", img.size, COPPER), img, glow)

    mark = mark_image(64 * SS, ss=2)
    img.paste(mark, (16 * SS, 22 * SS), mark)

    img = img.resize((w, h), Image.LANCZOS)
    _text_block(img, 16, h - 60, ["Inkvec", "Studio"], CREAM, 15, serif=True)
    _text_block(img, 16, h - 24, ["Raster to SVG, exactly"], PIXEL_DIM, 9)
    return img


def installer_header() -> Image.Image:
    """NSIS header. 150 x 57, also fixed."""
    w, h = 150, 57
    img = Image.new("RGB", (w, h), STAGE)
    mark = mark_image(30)
    img.paste(mark, (14, (h - mark.height) // 2), mark)
    _text_block(img, 46, 18, ["Inkvec", "Studio"], CREAM, 10)
    return img


def _font(size: int, serif: bool):
    """The design system's typeface at `size` px.

    Playfair and Inter are the fonts the app itself ships (`studio/public/fonts/`), so
    the installer art is set in the same type as the app and, more to the point, in the
    same type on every machine: with a system font, a bitmap drawn on Windows (Georgia)
    and one drawn on Linux (DejaVu) could never agree, and `--check` could never pass on
    both. A system font is only a fallback for a FreeType that cannot read WOFF2, and
    `--check` then reports the bitmaps as stale rather than passing on the wrong type.
    """
    from PIL import ImageFont

    own = FONTS / ("playfair-latin.woff2" if serif else "inter-latin.woff2")
    system = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "C:/Windows/Fonts/georgia.ttf",
        ]
        if serif
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for path in [own] + [Path(p) for p in system]:
        if not path.exists():
            continue
        try:
            # BASIC layout: Raqm (HarfBuzz) is present in some Pillow builds and not
            # others, and it kerns, so the two would place the same glyphs differently.
            return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)
        except OSError:
            # A FreeType built without Brotli cannot open WOFF2; try the next one.
            continue
    return ImageFont.load_default()


def _text_block(img: Image.Image, x, y, lines, colour, size, serif=False) -> None:
    """Draw a run of lines onto `img`, `size` px type with its top-left at (x, y)."""
    font = _font(size, serif)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((x, y + i * (size + 3)), line, fill=colour, font=font)


# --------------------------------------------------------------------------- samples ---


def sample_flat_logo() -> Image.Image:
    """A flat mark: a few large faces, hard edges. The default case."""
    s = 512 * SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = s / 200.0

    def p(*xy):
        return [(x * u, y * u) for x, y in xy]

    d.ellipse([18 * u, 18 * u, 182 * u, 182 * u], fill=(20, 69, 63, 255))
    d.ellipse([78 * u, 42 * u, 130 * u, 94 * u], fill=(236, 168, 66, 255))
    # The far peak, the near one in front of it, and the snow on each.
    d.polygon(p((88, 146), (132, 84), (174, 146)), fill=(122, 158, 140, 255))
    d.polygon(p((116.4, 106), (132, 84), (146.9, 106), (138, 101), (130, 109), (123, 101)), fill=(245, 242, 234, 255))
    d.polygon(p((26, 146), (80, 66), (134, 146)), fill=(190, 212, 196, 255))
    d.polygon(p((61.1, 94), (80, 66), (98.9, 94), (88, 88), (79, 98), (70, 88)), fill=(245, 242, 234, 255))
    d.rectangle([0, 146 * u, s, s], fill=(201, 117, 74, 255))
    # The disc is the frame: whatever reaches past it is cut.
    disc = Image.new("L", (s, s), 0)
    ImageDraw.Draw(disc).ellipse([18 * u, 18 * u, 182 * u, 182 * u], fill=255)
    img.putalpha(disc)
    return img.resize((512, 512), Image.LANCZOS)


def _fox(px: int) -> Image.Image:
    """A fox's face on a dark tile, drawn at `px` pixels."""
    s = px * SS * 2
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = s / 200.0

    def shape(fill, *curves):
        pts = []
        for c in curves:
            q = [(x * u, y * u) for x, y in c]
            pts += cubic(*q) if len(q) == 4 else q
        d.polygon(pts, fill=fill)
        d.polygon([(s - x, y) for x, y in pts], fill=fill)

    d.rounded_rectangle([6 * u, 6 * u, 194 * u, 194 * u], radius=44 * u, fill=(24, 46, 58, 255))
    orange, cream, dark = (233, 112, 52, 255), (250, 241, 226, 255), (36, 30, 32, 255)
    # Each shape is the left half; the right is its mirror image.
    shape(orange, [(100, 62), (78, 60), (62, 56), (40, 30)], [(40, 30), (26, 62), (26, 92), (32, 108)],
          [(32, 108), (52, 130), (82, 150), (100, 168)])
    shape(dark, [(46, 48), (38, 62), (37, 74), (40, 84)], [(40, 84), (46, 76), (54, 68), (62, 63)])
    shape(cream, [(32, 108), (52, 104), (76, 114), (86, 140)], [(86, 140), (92, 146), (96, 146), (100, 146)],
          [(100, 168), (82, 150), (52, 130), (32, 108)])
    d.ellipse([60 * u, 92 * u, 74 * u, 108 * u], fill=dark)
    d.ellipse([126 * u, 92 * u, 140 * u, 108 * u], fill=dark)
    shape(dark, [(100, 142), (92, 142), (86, 146), (86, 150)], [(86, 150), (88, 160), (96, 166), (100, 168)])
    return img.resize((px, px), Image.LANCZOS)


def sample_icon_64() -> Image.Image:
    """A small flat mark at the size icons are actually drawn: 64 px.

    Not a downscale of something larger — at 64 px the anti-aliasing *is* the drawing,
    which is exactly the case the speckle floor and the Icon preset exist for. The welcome
    screen enlarges this one beside its trace (`src/assets/demo.svg`).
    """
    return _fox(64)


def sample_crest() -> Image.Image:
    """Filigree: thin concentric strokes and a fine curve. The Fine-detail case."""
    s = 512 * SS
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    u = s / 200.0
    gold = (176, 138, 74, 255)
    d.ellipse([28 * u, 28 * u, 172 * u, 172 * u], outline=gold, width=round(4 * u))
    d.ellipse([42 * u, 42 * u, 158 * u, 158 * u], outline=gold, width=round(2 * u))
    # A compass rose: four long points and four short ones, each split along its length.
    for k in range(8):
        a = k / 8 * math.tau
        reach = 46 if k % 2 == 0 else 27
        tip = (100 * u + reach * u * math.sin(a), 100 * u - reach * u * math.cos(a))
        for side in (-1, 1):
            b = a + side * math.tau / 16
            hip = (100 * u + 11 * u * math.sin(b), 100 * u - 11 * u * math.cos(b))
            if side > 0:
                d.polygon([(100 * u, 100 * u), hip, tip], fill=gold)
            d.line([(100 * u, 100 * u), hip, tip, (100 * u, 100 * u)], fill=gold, width=round(1.1 * u), joint="curve")
    for i in range(12):
        a = i / 12 * math.tau
        cx, cy = 100 * u + 64 * u * math.cos(a), 100 * u + 64 * u * math.sin(a)
        r = 3 * u
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=gold)
    return img.resize((512, 512), Image.LANCZOS)


def sample_signature() -> Image.Image:
    """A signature in one ink, from a pen that presses harder on the way down."""
    s = 512 * SS
    img = Image.new("RGBA", (s, s), (255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    u = s / 200.0
    strokes = [
        [(30, 118), (44, 60), (66, 44), (64, 78), (58, 112), (48, 138), (58, 134), (76, 118), (84, 96), (80, 92),
         (74, 108), (82, 118), (96, 104), (104, 92), (100, 108), (102, 118), (114, 108), (124, 74), (128, 52),
         (120, 62), (116, 100), (124, 116), (138, 108), (150, 94), (146, 92), (140, 106), (148, 118), (174, 100)],
        [(38, 146), (80, 138), (124, 138), (168, 144), (150, 150), (118, 152)],
    ]
    for pts in strokes:
        # A Catmull-Rom curve through the points, as a run of discs as wide as the pen.
        q = [pts[0], *pts, pts[-1]]
        for a, b, c, e in zip(q, q[1:], q[2:], q[3:]):
            p1 = (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6)
            p2 = (c[0] - (e[0] - b[0]) / 6, c[1] - (e[1] - b[1]) / 6)
            run = cubic(b, p1, p2, c, steps=160)
            for (x0, y0), (x1, y1) in zip(run, run[1:]):
                down = (y1 - y0) / (math.hypot(x1 - x0, y1 - y0) or 1)
                r = (1.5 + 0.8 * down) * u
                d.ellipse([x1 * u - r, y1 * u - r, x1 * u + r, y1 * u + r], fill=(26, 24, 46, 255))
    return img.resize((512, 512), Image.LANCZOS)


def sample_worn_logo() -> bytes:
    """The fox as logos usually arrive: on white, and saved hard as a JPEG, twice."""
    img = Image.new("RGB", (320, 320), (255, 255, 255))
    fox = _fox(288)
    img.paste(fox, (16, 16), fox)
    data = b""
    for quality in (42, 30):
        b = io.BytesIO()
        img.save(b, format="JPEG", quality=quality, subsampling=2)
        data = b.getvalue()
        img = Image.open(io.BytesIO(data)).convert("RGB")
    return data


SAMPLE_SET = {
    "flat-logo.png": lambda: _png_bytes(sample_flat_logo()),
    "icon-64.png": lambda: _png_bytes(sample_icon_64()),
    "crest-filigree.png": lambda: _png_bytes(sample_crest()),
    "signature-bw.png": lambda: _png_bytes(sample_signature()),
    "worn-logo.jpg": sample_worn_logo,
}


# ----------------------------------------------------------------------------- main ---


def mono_mark() -> bytes:
    """`web/logo.svg` as one flat colour, for the app and for a README.

    Mono is already this project's treatment for the mark: the documentation site
    recolours every fill to the copper accent. This does the same, except that the ink
    becomes `currentColor` with the copper set as the root's `color`. Both readings are
    then true of one file. Rendered on its own — a README image, a file preview — it is
    the copper mono mark the site shows. Inside the app, `appMark` drops the `color` and
    the mark takes whatever the text around it is using, so eighteen pixels in the
    chrome and seventy-two on About are each the right colour and the light theme needs
    no second file.
    """
    svg = SITE_LOGO.read_text(encoding="utf-8").strip()
    inks = re.findall(r'fill="#[0-9a-fA-F]{3,8}"', svg)
    if not inks:
        raise SystemExit(f"{SITE_LOGO} has no solid fill to make mono")
    for ink in set(inks):
        svg = svg.replace(ink, 'fill="currentColor"')
    # The width and height are the app's to choose; the viewBox is the drawing's.
    svg = re.sub(r'\s(width|height)="[^"]*"', "", svg)
    copper = "#%02x%02x%02x" % COPPER
    svg = svg.replace("<svg ", f'<svg color="{copper}" ', 1)
    header = (
        "<!-- Generated by studio/tools/make_assets.py from web/logo.svg."
        " Do not edit. -->\n"
    )
    return (header + svg + "\n").encode("utf-8")


def _pictures(data: bytes, suffix: str) -> list[Image.Image] | None:
    """The images a binary asset holds, decoded to RGBA, or None for a non-image file.

    An ICO or ICNS holds one picture per size; a PNG or BMP holds one.
    """
    if suffix == ".icns":
        # The container `icns` writes: after the 8-byte header, tag + length + PNG.
        out, at = [], 8
        while at + 8 <= len(data):
            n = struct.unpack(">I", data[at + 4 : at + 8])[0]
            out.append(Image.open(io.BytesIO(data[at + 8 : at + n])).convert("RGBA"))
            at += n
        return out
    if suffix == ".ico":
        from PIL import IcoImagePlugin

        ico = IcoImagePlugin.IcoFile(io.BytesIO(data))
        return [ico.getimage(s).convert("RGBA") for s in sorted(ico.sizes())]
    if suffix in (".png", ".bmp"):
        return [Image.open(io.BytesIO(data)).convert("RGBA")]
    return None


# The Pillow the committed assets were drawn with, and the one studio.yml installs for
# `--check`. Pillow bundles its own FreeType, and FreeType releases hint small type
# differently: Pillow 10.4 (FreeType 2.13) and 12.3 (2.14) disagree on 4% of the
# installer header's pixels. Within one Pillow version the drawing is the same on
# Windows, macOS and Linux, so the check pins the version rather than loosening the
# comparison until a real change could slip through it.
PILLOW = "12.3.0"


def _equivalent(old: bytes, new: bytes, suffix: str) -> bool:
    """True when `old` and `new` are the same asset: identical bytes, or the same pictures.

    Bytes alone are not a fair test of an image: the same pixels come out of Pillow's PNG
    writer as different bytes depending on the zlib it was built with (zlib-ng in recent
    wheels). So an image counts as unchanged when every picture in it decodes to exactly
    the same RGBA pixels, at the same sizes. Anything else is compared byte for byte.
    """
    if old == new:
        return True
    try:
        a, b = _pictures(old, suffix), _pictures(new, suffix)
    except Exception:
        return False
    if a is None or b is None or len(a) != len(b):
        return False
    return all(x.size == y.size and x.tobytes() == y.tobytes() for x, y in zip(a, b))


def write(path: Path, data: bytes, check: bool, stale: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # An equivalent file is left alone, so a run on another machine does not rewrite
    # every binary for its encoder's sake.
    if path.exists() and _equivalent(path.read_bytes(), data, path.suffix.lower()):
        return
    if check:
        stale.append(str(path.relative_to(ROOT.parent)))
        return
    path.write_bytes(data)
    print(f"  wrote {path.relative_to(ROOT.parent)} ({len(data)} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit non-zero if any asset would change",
    )
    args = ap.parse_args()
    stale: list[str] = []

    # Icons. Tauri reads these five by name; the ICO and ICNS carry the whole set.
    for size, name in ((32, "32x32.png"), (128, "128x128.png"), (256, "128x128@2x.png")):
        write(ICONS / name, _png_bytes(icon(size)), args.check, stale)

    ico = io.BytesIO()
    icon(256).save(
        ico, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (256, 256)]
    )
    write(ICONS / "icon.ico", ico.getvalue(), args.check, stale)

    write(
        ICONS / "icon.icns",
        icns(
            {
                "icp4": icon(16),
                "icp5": icon(32),
                "icp6": icon(64),
                "ic07": icon(128),
                "ic08": icon(256),
                "ic09": icon(512),
                "ic10": icon(1024),
                "ic11": icon(32),
                "ic12": icon(64),
                "ic13": icon(256),
                "ic14": icon(512),
            }
        ),
        args.check,
        stale,
    )

    # A square PNG for the Linux desktop entry and the About screen.
    write(ICONS / "icon.png", _png_bytes(icon(512)), args.check, stale)

    # Installer bitmaps, at NSIS's exact sizes.
    for name, img in (
        ("sidebar.bmp", installer_sidebar()),
        ("header.bmp", installer_header()),
    ):
        b = io.BytesIO()
        img.convert("RGB").save(b, format="BMP")
        write(INSTALLER / name, b.getvalue(), args.check, stale)

    # The mark the app draws in its bar and on About, mono.
    write(ASSETS / "mark.svg", mono_mark(), args.check, stale)

    # The five bundled samples.
    for name, make in SAMPLE_SET.items():
        write(SAMPLES / name, make(), args.check, stale)

    if stale:
        print("These assets are stale; re-run without --check:", file=sys.stderr)
        for s in stale:
            print(f"  {s}", file=sys.stderr)
        import PIL

        if PIL.__version__ != PILLOW:
            print(
                f"(this is Pillow {PIL.__version__}; the assets are drawn with Pillow {PILLOW},"
                f" whose FreeType the installer text depends on: pip install pillow=={PILLOW})",
                file=sys.stderr,
            )
        return 1
    print("assets up to date" if args.check else "assets written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
