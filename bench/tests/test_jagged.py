"""`inkvec_bench/jagged.py`: outlines in teeth, on small drawings."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench import looks, render  # noqa: E402
from inkvec_bench.jagged import PX, jagged, lines  # noqa: E402

BAR = "<path d='M20 40H100V80H20Z'/>"


def file(body: str) -> tuple[str, object]:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">{body}</svg>'
    return svg, render.over_white(render.pixels(svg, PX, PX))


def score(ours: str, artist: str) -> float:
    svg, picture = file(artist)
    return jagged(*file(ours), lines(svg), looks.edges(picture))


def saw(tooth: float, deep: float, fill: str = "#000", share: float = 1) -> str:
    """`BAR` with teeth along its top, or along that share of it."""
    n = round(80 * share / tooth)
    top = "".join(f"L{20 + (k + .5) * tooth} {40 - deep}L{20 + (k + 1) * tooth} 40" for k in range(n))
    return f"<path fill='{fill}' d='M20 40{top}H100V80H20Z'/>"


class Jagged(unittest.TestCase):
    def test_the_artists_own_file_is_not_jagged(self):
        for body in ("", BAR, saw(2, 1), "<circle cx='60' cy='60' r='5'/>"):
            self.assertEqual(score(body, body), 0.0)

    def test_teeth_count_by_the_length_of_the_outline_that_has_them(self):
        self.assertGreater(score(saw(2, 1), BAR), 0.5)          # 80 of 128 long, and the way up and down
        self.assertAlmostEqual(score(saw(2, 1, share=.5), BAR), score(saw(2, 1), BAR) / 2, delta=.03)

    def test_corners_and_curves_are_not_teeth(self):
        # None of these is the artist's, but each turns one way at a time.
        for body in (BAR, "<circle cx='60' cy='60' r='3'/>", "<path d='M20 20L100 60L20 100Z'/>",
                     "<path d='M20 60Q40 20 60 60T100 60V100H20Z'/>"):
            self.assertEqual(score(body, ""), 0.0)

    def test_teeth_that_cannot_be_seen_do_not_count(self):
        self.assertEqual(score(saw(.4, .1), BAR), 0.0)                      # too fine
        self.assertEqual(score(saw(2, 1, "#fefefe"), BAR), 0.0)             # of the page's colour
        cover = "<path d='M10 30H110V90H10Z'/>"
        self.assertEqual(score(saw(2, 1, "red") + cover, cover), 0.0)       # covered


if __name__ == "__main__":
    unittest.main()
