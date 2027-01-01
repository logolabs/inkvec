"""The before-and-after pictures of the front page's "What's new" section.

    python tools/release_pictures.py --before path/to/old/inkvec --now target/release/inkvec

Each picture is traced by both builds with their defaults, both drawings are rendered, and
the same part of the input, the old drawing and the new one is written to `web/news/` as
`<name>-input.webp`, `<name>-before.webp` and `<name>-now.webp`. The pictures come from the
Studio's samples and from the gate's own rasters, which `bench/ci_gate.py` makes on first use.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tempfile
from pathlib import Path

import resvg_py
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "bench" / "data"

#: name -> (the picture, the square shown as left, top and side, in parts of the picture's width)
PICTURES = {
    "worn": ("studio/src-tauri/samples/worn-logo.jpg", (0.04, 0.04, 0.92)),
    "noise": ("bench/data/_noisy/512ssn8/twemoji/1f4e6-*.png", (0.10, 0.02, 0.80)),
    "shading": ("bench/data/_cache/raster/512ssop/noto-emoji/emoji_u1f3cb_200d_2642-*.png", (0.0, 0.03, 0.34)),
    "edges": ("bench/data/corpus_raster/noto-emoji/web/emoji_u1f9ed.jpg", (0.18, 0.20, 0.64)),
}
#: Pixels a side: twice what the page shows them at.
SIDE = 1040


def on_white(im: Image.Image) -> Image.Image:
    im = im.convert("RGBA")
    page = Image.new("RGBA", im.size, "white")
    page.alpha_composite(im)
    return page.convert("RGB")


def drawing(exe: Path, picture: Path, width: int) -> Image.Image:
    """What `exe` draws for `picture`, rendered `width` pixels wide."""
    with tempfile.TemporaryDirectory() as d:
        svg = Path(d) / "out.svg"
        subprocess.run([str(exe.resolve()), str(picture), "-o", str(svg), "--quiet"], check=True)
        png = bytes(resvg_py.svg_to_bytes(svg_string=svg.read_text(encoding="utf-8"), width=width))
    return on_white(Image.open(io.BytesIO(png)))


def part(im: Image.Image, box: tuple[float, float, float], how: Image.Resampling) -> Image.Image:
    x, y, side = (v * im.width for v in box)
    return im.resize((SIDE, SIDE), how, box=(x, y, x + side, y + side))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", type=Path, required=True, help="the release before's inkvec")
    ap.add_argument("--now", type=Path, required=True, help="this build's inkvec")
    a = ap.parse_args()
    out = ROOT / "web" / "news"
    out.mkdir(exist_ok=True)
    for name, (pattern, box) in PICTURES.items():
        found = sorted(ROOT.glob(pattern))
        if not found:
            raise SystemExit(f"{name}: no picture at {pattern}")
        width = round(SIDE / box[2])
        shown = {
            "input": part(on_white(Image.open(found[0])), box, Image.Resampling.NEAREST).resize((208, 208), Image.Resampling.BOX),
            "before": part(drawing(a.before, found[0], width), box, Image.Resampling.LANCZOS),
            "now": part(drawing(a.now, found[0], width), box, Image.Resampling.LANCZOS),
        }
        for which, im in shown.items():
            im.save(out / f"{name}-{which}.webp", quality=90, method=6)
    print(f"{len(PICTURES)} pictures, {sum(p.stat().st_size for p in out.glob('*.webp')) / 1024:.0f} KB in web/news")
    return 0


if __name__ == "__main__":
    sys.exit(main())
