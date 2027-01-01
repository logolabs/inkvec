"""Build wide, GitHub-readable README visuals from the repository's own files.

    python tools/make_github_readme_assets.py

The numbers are those of the front page's 21 comparison pictures, read from `web/showcase.json`
(`tools/showcase_data.py` measures them), and the fonts are the website's, so the pictures come
out the same on any machine. The hero's drawing is `docs/assets/github-hero-example.svg`, which is
`inkvec docs/assets/example.png -o docs/assets/github-hero-example.svg`.
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import resvg_py

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
FONTS = ROOT / "studio" / "web" / "public" / "fonts"
SHOWCASE = ROOT / "web" / "showcase.json"
W, H = 1600, 720
BG = (23, 20, 17)
CREAM = (250, 248, 245)
MUTED = (179, 168, 157)
COPPER = (201, 117, 74)
GOLD = (184, 151, 108)
MINT = (52, 211, 153)


def font(size: int, semibold: bool = False) -> ImageFont.FreeTypeFont:
    return typeface("playfair-latin.woff2", size, 600 if semibold else 400)


def sans(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return typeface("inter-latin.woff2", size, 700 if bold else 400)


def typeface(name: str, size: int, weight: int) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / name), size)
    # Inter has an axis for the optical size before the weight's.
    f.set_variation_by_axes([weight if b"eight" in axis["name"] else min(max(size, axis["minimum"]), axis["maximum"])
                             for axis in f.get_variation_axes()])
    return f


def engines() -> dict[str, dict]:
    """The engines' means over the 21 comparison pictures, by id."""
    return {e["id"]: e for e in json.loads(SHOWCASE.read_text(encoding="utf-8"))["engines"]}


def canvas(width: int, height: int) -> Image.Image:
    yy, xx = np.mgrid[:height, :width]
    # Warm spotlight behind the headline; deliberately restrained so README text stays legible.
    glow = np.exp(-(((xx - width * 0.62) / (width * 0.55)) ** 2 + ((yy - height * 0.1) / (height * 0.46)) ** 2) * 2.2)
    image = np.empty((height, width, 4), dtype=np.uint8)
    image[:, :, 0] = np.clip(BG[0] + glow * 19, 0, 255)
    image[:, :, 1] = np.clip(BG[1] + glow * 10, 0, 255)
    image[:, :, 2] = np.clip(BG[2] + glow * 5, 0, 255)
    image[:, :, 3] = 255
    return Image.fromarray(image, "RGBA")


def white_brand(width: int) -> Image.Image:
    logo = Image.open(ASSETS / "logolabs-brand-lockup.png").convert("RGBA")
    h = round(logo.height * width / logo.width)
    logo = logo.resize((width, h), Image.Resampling.LANCZOS)
    data = np.asarray(logo).copy()
    data[:, :, :3] = 250
    return Image.fromarray(data, "RGBA")


def centered_brand(image: Image.Image, y: int, width: int = 250) -> None:
    logo = white_brand(width)
    image.alpha_composite(logo, ((image.width - logo.width) // 2, y))


def rounded(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill, outline=None) -> None:
    draw.rounded_rectangle(box, radius=22, fill=fill, outline=outline, width=2)


def arrow(draw: ImageDraw.ImageDraw, x: int, y: int, length: int, fill) -> None:
    """Drawn, as the website's fonts hold no arrows."""
    draw.line([(x, y), (x + length, y)], fill=fill, width=3)
    draw.line([(x + length - 9, y - 9), (x + length, y), (x + length - 9, y + 9)], fill=fill, width=3, joint="curve")


def fit_cover(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    ratio = max(size[0] / image.width, size[1] / image.height)
    scaled = image.resize((round(image.width * ratio), round(image.height * ratio)), Image.Resampling.LANCZOS)
    left = (scaled.width - size[0]) // 2
    top = (scaled.height - size[1]) // 2
    return scaled.crop((left, top, left + size[0], top + size[1]))


def render_svg(path: Path, size: int) -> Image.Image:
    raw = resvg_py.svg_to_bytes(svg_path=str(path), width=size, height=size)
    return Image.open(io.BytesIO(raw)).convert("RGBA")


def hero() -> None:
    image = canvas(W, H)
    draw = ImageDraw.Draw(image)
    centered_brand(image, 30)
    draw.rounded_rectangle((560, 103, 1040, 137), radius=17, fill=(*COPPER, 255))
    label = "OPEN-SOURCE RASTER TO VECTOR"
    box = draw.textbbox((0, 0), label, font=sans(15, True))
    draw.text(((W - (box[2] - box[0])) // 2, 111), label, font=sans(15, True), fill=CREAM)
    draw.text((84, 188), "Inkvec", font=font(102, True), fill=CREAM)
    draw.text((89, 306), "Pixels in. Precise, editable SVG out.", font=sans(29), fill=CREAM)
    detail = "Trace logos, icons, and flat artwork with shared boundaries,\nnative primitives, and a compact curve model."
    draw.multiline_text((89, 354), detail, font=sans(20), fill=MUTED, spacing=8)

    # A genuine source/trace pair, not a mockup.
    source = fit_cover(Image.open(ASSETS / "example.png").convert("RGBA"), (250, 250))
    traced = fit_cover(render_svg(ASSETS / "github-hero-example.svg", 512), (250, 250))
    for x, title, card in [(906, "RASTER INPUT", source), (1208, "INKVEC SVG", traced)]:
        rounded(draw, (x - 10, 208, x + 260, 528), (31, 28, 24, 255), (74, 66, 57, 255))
        draw.text((x, 224), title, font=sans(13, True), fill=GOLD if title == "RASTER INPUT" else MINT)
        image.alpha_composite(card, (x, 262))
    arrow(draw, 1172, 387, 30, COPPER)

    ours, other = engines()["inkvec"], engines()["vtracer-default"]
    stats = [(f"{ours['de_mean']:.3f}", "MEAN COLOUR ERROR, dE00", COPPER),
             (f"{other['de_mean'] / ours['de_mean']:.0f}×", "LOWER ERROR THAN VTRACER", MINT),
             (f"{ours['geometry_median']:.1f}×", "THE ARTIST'S COORDINATES (MEDIAN)", GOLD),
             (f"{other['coordinates'] / ours['coordinates']:.1f}×", "FEWER COORDINATES THAN VTRACER", CREAM)]
    x = 86
    for value, caption, colour in stats:
        rounded(draw, (x, 558, x + 332, 670), (31, 28, 24, 255), (66, 59, 51, 255))
        draw.text((x + 24, 575), value, font=font(42, True), fill=colour)
        draw.text((x + 24, 630), caption, font=sans(13, True), fill=MUTED)
        x += 358
    image.convert("RGB").save(ASSETS / "github-hero.png", "PNG", optimize=True)


def benchmarks() -> None:
    image = canvas(1600, 540)
    draw = ImageDraw.Draw(image)
    centered_brand(image, 26, 210)
    draw.text((74, 108), "Quality without coordinate sprawl.", font=font(58, True), fill=CREAM)
    draw.text((78, 187), "21 pictures: 14 icons, 4 probes, 3 logos. Lower is better, in both.", font=sans(19), fill=MUTED)
    names = [("inkvec", "Inkvec"), ("trazor-auto", "Trazor"), ("vtracer-default", "VTracer"),
             ("vtracer-1.0-simplify", "VTracer, simplified")]
    grey, all_engines = (181, 168, 157), engines()
    headers = [(name, f"{all_engines[key]['de_mean']:.3f}", "MEAN dE00", f"{all_engines[key]['coordinates']:,.0f}",
                "COORDINATES", COPPER if key == "inkvec" else grey) for key, name in names]
    x = 74
    for name, error, e_label, coords, c_label, colour in headers:
        rounded(draw, (x, 244, x + 350, 457), (46, 34, 27, 255) if name == "Inkvec" else (31, 28, 24, 255), colour if name == "Inkvec" else (66, 59, 51, 255))
        draw.text((x + 24, 266), name, font=font(27, True), fill=CREAM)
        draw.text((x + 24, 320), error, font=font(42, True), fill=colour)
        draw.text((x + 24, 386), e_label, font=sans(12, True), fill=MUTED)
        draw.text((x + 204, 324), coords, font=sans(27, True), fill=CREAM)
        draw.text((x + 204, 386), c_label, font=sans(12, True), fill=MUTED)
        x += 378
    draw.text((76, 488), "Data: web/showcase.json. Every engine was given the same 1024 px raster.", font=sans(16), fill=MUTED)
    image.convert("RGB").save(ASSETS / "github-benchmarks.png", "PNG", optimize=True)


def pipeline() -> None:
    image = canvas(1600, 470)
    draw = ImageDraw.Draw(image)
    centered_brand(image, 23, 190)
    draw.text((78, 96), "A trace is a geometric explanation of the pixels.", font=font(47, True), fill=CREAM)
    steps = [("01", "Read", "pixels + alpha"), ("02", "Map", "regions + edges"),
             ("03", "Solve", "sub-pixel boundaries"), ("04", "Fit", "lines, curves, arcs"),
             ("05", "Emit", "compact SVG")]
    x = 72
    for i, (number, name, detail) in enumerate(steps):
        rounded(draw, (x, 205, x + 272, 373), (31, 28, 24, 255), (66, 59, 51, 255))
        draw.text((x + 24, 225), number, font=sans(14, True), fill=COPPER)
        draw.text((x + 24, 259), name, font=font(32, True), fill=CREAM)
        draw.text((x + 24, 318), detail, font=sans(16), fill=MUTED)
        if i < len(steps) - 1:
            arrow(draw, x + 281, 289, 20, GOLD)
        x += 310
    draw.text((80, 414), "Minimum description length keeps detail that explains the image and rejects coordinates that only explain noise.", font=sans(17), fill=MUTED)
    image.convert("RGB").save(ASSETS / "github-pipeline.png", "PNG", optimize=True)


if __name__ == "__main__":
    hero(); benchmarks(); pipeline()
    for name in ("github-hero.png", "github-benchmarks.png", "github-pipeline.png"):
        p = ASSETS / name
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
