"""`inkvec_bench/looks.py`: the places a person would see, counted on small drawings."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench import render  # noqa: E402
from inkvec_bench.looks import edges, looks, places  # noqa: E402
from inkvec_bench.turning import turning  # noqa: E402

N = 1024


def outlines(body: str):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">{body}</svg>'
    return edges(render.over_white(render.pixels(svg, N, N)))


def counts(ours: str, artist: str) -> tuple[int, ...]:
    found = places(outlines(ours), outlines(artist))
    return tuple(len(found[k]) for k in ("missing", "wrong", "added"))


def polygon(n: int, r: float) -> str:
    at = (2 * math.pi * k / n for k in range(n))
    return "<path d='M" + "L".join(f"{64 + r * math.cos(t):.3f} {64 + r * math.sin(t):.3f}" for t in at) + "Z'/>"


#: A palm with four fingers a unit apart.
PALM = "<rect x='30' y='60' width='37' height='40'/>"
HAND = PALM + "".join(f"<rect x='{30 + 9.5 * k}' y='30' width='8.5' height='40'/>" for k in range(4))
MITTEN = PALM + "<rect x='30' y='30' width='37' height='40'/>"


class Looks(unittest.TestCase):
    def test_the_artists_own_file_has_no_flaw(self):
        a = outlines(HAND)
        self.assertEqual(looks(a, a), {"flaws": 0.0, "direction": 0.0})
        blank = outlines("")
        self.assertEqual(looks(blank, blank), {"flaws": 0.0, "direction": 0.0})

    def test_fingers_that_melt_together_are_a_flaw_each(self):
        self.assertEqual(counts(MITTEN, HAND), (3, 0, 0))
        self.assertEqual(counts(HAND, MITTEN), (0, 0, 3))

    def test_everything_gone_and_everything_made_up(self):
        self.assertEqual(counts("", PALM), (1, 0, 0))
        self.assertEqual(counts(PALM, ""), (0, 0, 1))

    def test_a_short_stroke_that_runs_the_wrong_way(self):
        bar = "<rect x='62' y='63.6' width='4' height='.8' transform='rotate({} 64 64)'/>"
        missing, wrong, added = counts(bar.format(40), bar.format(0))
        self.assertEqual((missing, added), (0, 0))
        self.assertGreaterEqual(wrong, 1)

    def test_outlines_are_found_where_they_are_and_as_long_as_they_are(self):
        at, angle, length = outlines("<circle cx='64' cy='64' r='40'/>")
        # A pixel's centre is half a pixel in, and the halved picture has four to a unit.
        x, y = (at + 0.5 / 4 - 64).T
        self.assertAlmostEqual(float(length.sum()), 2 * math.pi * 40, delta=4.0)
        self.assertLess(float(abs(np.hypot(x, y) - 40).max()), 0.1)
        turn = np.degrees(np.abs(angle - np.arctan2(y, x)) % np.pi)
        self.assertLess(float(np.minimum(turn, 180 - turn).max()), 1.0)

    def test_a_circle_cut_into_straight_pieces_runs_the_wrong_way(self):
        artist = outlines("<circle cx='64' cy='64' r='30'/>")
        smooth, cut = (looks(outlines(polygon(n, 30)), artist) for n in (180, 16))
        # A side of a 16-gon is off by up to 11.25 degrees, 5.6 on average; the kindest of the
        # edges near by takes a degree off that.
        self.assertAlmostEqual(cut["direction"], 4.6, delta=0.5)
        self.assertLess(smooth["direction"], 0.3)
        self.assertEqual((cut["flaws"], smooth["flaws"]), (0, 0))

    def test_a_wobble_shows_and_an_outline_under_another_shape_does_not(self):
        # Why `direction` and not the turning of the file is the gate's measure of smoothness.
        def ring(wobble: float) -> str:
            at = ((2 * math.pi * k / 360, 30 + wobble * math.sin(24 * math.pi * k / 180)) for k in range(360))
            return "<path d='M" + "L".join(f"{64 + r * math.cos(t):.3f} {64 + r * math.sin(t):.3f}"
                                           for t, r in at) + "Z'/>"

        def turns(body: str) -> float:
            return turning(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">{body}</svg>')

        plain, hidden = ring(0), "<rect x='50' y='50' width='28' height='28'/>" + ring(0)
        artist = outlines(plain)
        smooth, wobbly, under = (looks(outlines(b), artist) for b in (plain, ring(0.15), hidden))
        self.assertGreater(wobbly["direction"], 2.0)
        self.assertEqual(wobbly["flaws"], 0)
        self.assertEqual(under, smooth)
        self.assertGreater(turns(hidden), turns(plain))

    def test_a_faint_line_nobody_would_see_does_not_count(self):
        faint = PALM + "<rect x='90' y='20' width='8' height='80' fill='#fafafa'/>"
        self.assertEqual(counts(faint, PALM), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
