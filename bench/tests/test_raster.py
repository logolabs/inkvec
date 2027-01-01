"""The gate's own renderer (`bench/raster`) draws what `resvg_py` draws, to the bit: every
baseline number was read from the pixels of `resvg_py`. Skipped where it has not been built."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import svgeval  # noqa: E402
from inkvec_bench import render  # noqa: E402

#: Paint the traces use: gradients, a gradient of a gradient, see-through sheets in a clipped
#: group, both fill rules, a stroke.
PAINTS = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="-0.5 -0.5 64 64">
<defs><radialGradient id="a" gradientUnits="userSpaceOnUse" cx="20" cy="20" r="18"
 gradientTransform="matrix(1 .3 -.2 1 0 0)"><stop offset="0" stop-color="#fff" stop-opacity=".8"/>
 <stop offset="1" stop-color="#f80" stop-opacity="0"/></radialGradient>
<linearGradient id="b" href="#a" gradientUnits="userSpaceOnUse" x1="0" y1="60" x2="60" y2="0"/>
<clipPath id="c"><path d="M4 4H40V50Q20 40 4 50Z"/></clipPath></defs>
<path d="M2 2H60V60H2Z M10 10V30H30V10Z" fill="#17a" fill-rule="evenodd"/>
<g clip-path="url(#c)"><rect x="-1" y="-1" width="66" height="66" fill="url(#a)"/>
<rect x="-1" y="-1" width="66" height="66" fill="url(#b)"/></g>
<path d="M30 50C40 30 50 60 60 40" stroke="#333" stroke-width="3.3" fill="none"/></svg>"""


@unittest.skipIf(render._native() is None, "bench/raster has not been built")
class RasterTests(unittest.TestCase):
    def same(self, svg: str, side: int) -> None:
        ours = render.pixels(svg, side, side)
        with patch.dict(os.environ, {"INKVEC_RASTER": "0"}):
            render._native.cache_clear()
            self.addCleanup(render._native.cache_clear)
            theirs = render.pixels(svg, side, side)
        render._native.cache_clear()
        self.assertEqual(ours.shape, (side, side, 4))
        np.testing.assert_array_equal(ours, theirs)

    def test_paints(self):
        for side in (64, 333, 1024):
            self.same(PAINTS, side)

    def test_the_artists_files(self):
        items = svgeval.load_sets()["screen"]
        for corpus in sorted({it["corpus"] for it in items}):
            it = next(it for it in items if it["corpus"] == corpus)
            svg = svgeval.item_paths(it)[1].read_text(encoding="utf-8")
            with self.subTest(corpus):
                self.same(svg, 512)

    def test_what_it_cannot_draw_is_left_to_the_other(self):
        self.assertFalse(render._native()(b"<svg", 4, 8, 8, np.empty((8, 8, 4), np.uint8).ctypes.data))


if __name__ == "__main__":
    unittest.main()
