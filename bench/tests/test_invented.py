"""`inkvec_bench/invented.py`: outline that the artist did not draw, on small drawings."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench import render  # noqa: E402
from inkvec_bench.invented import PX, drawn, invented  # noqa: E402

BALL = ("<defs><radialGradient id='g'><stop offset='0' stop-color='#fff'/>"
        "<stop offset='1' stop-color='#4fc3f7'/></radialGradient></defs>"
        "<circle cx='64' cy='64' r='40' fill='url(#g)'/>")


def file(body: str) -> tuple[str, object]:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">{body}</svg>'
    return svg, render.over_white(render.pixels(svg, PX, PX))


def score(ours: str, artist: str) -> float:
    return invented(*file(ours), drawn(*file(artist)))


def rings(n: int) -> str:
    """`BALL` as `n` flat discs."""
    def mix(k: float) -> str:
        return "#" + "".join(f"{round(255 + (c - 255) * k):02x}" for c in (0x4F, 0xC3, 0xF7))
    return "".join(f"<circle cx='64' cy='64' r='{40 * (n - k) / n}' fill='{mix((n - k - .5) / n)}'/>"
                   for k in range(n))


class Invented(unittest.TestCase):
    def test_the_artists_own_file_has_none(self):
        clipped = "<clipPath id='c'><circle cx='64' cy='64' r='20'/></clipPath><g clip-path='url(#c)'><rect width='128' height='128' fill='red'/></g>"
        for body in ("", BALL, rings(5), clipped):
            self.assertEqual(score(body, body), 0.0)

    def test_shading_copied_with_rings_reads_the_length_of_the_rings(self):
        self.assertEqual(score(BALL, BALL), 0.0)
        for n in (3, 5):
            inner = sum(2 * math.pi * 40 * k / n / 128 for k in range(1, n))
            self.assertAlmostEqual(score(rings(n), BALL), inner, delta=0.03 * inner)
        # What the artist did draw in rings may come back so.
        self.assertEqual(score(rings(5), rings(5)), 0.0)

    def test_a_ramp_however_steep_is_no_outline(self):
        # 200 levels over four units: `looks` finds an edge in the middle of it.
        ramp = ("<defs><linearGradient id='g' x1='60' x2='68' gradientUnits='userSpaceOnUse'><stop offset='0'"
                " stop-color='#fff'/><stop offset='1' stop-color='#333'/></linearGradient></defs>"
                "<rect width='128' height='128' fill='url(#g)'/>")
        cut = "<rect width='128' height='128' fill='#fff'/><rect x='64' width='64' height='128' fill='#333'/>"
        self.assertAlmostEqual(score(cut, ramp), math.pi / 4, delta=0.05)

    def test_the_artists_outline_a_little_off_is_theirs(self):
        self.assertEqual(score("<circle cx='64.5' cy='64' r='30'/>", "<circle cx='64' cy='64' r='30'/>"), 0.0)

    def test_what_cannot_be_seen_does_not_count(self):
        bar = "<rect x='20' y='60' width='80' height='8'/>"
        two = "<rect x='20' y='60' width='40' height='8'/><rect x='50' y='60' width='50' height='8'/>"
        self.assertEqual(score(two, bar), 0.0)                              # one colour
        self.assertEqual(score("<circle cx='60' cy='64' r='3' fill='red'/>" + bar, bar), 0.0)  # covered
        glow = BALL.replace("#4fc3f7", "#fff")
        self.assertEqual(score(glow, ""), 0.0)                              # faded to nothing


if __name__ == "__main__":
    unittest.main()
