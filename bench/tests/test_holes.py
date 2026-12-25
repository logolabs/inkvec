"""The gate's measure of page showing through, on pictures whose answer is known. Needs numpy
and scipy."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench.holes import even, holes  # noqa: E402

N = 256


def square(side: int, cover: int = 255, at: int = 40) -> np.ndarray:
    """The 8-bit coverage of a square on an empty page."""
    out = np.zeros((N, N), dtype=np.uint8)
    out[at:at + side, at:at + side] = cover
    return out


SOLID = square(120)


def measure(ours: np.ndarray, artist: np.ndarray = SOLID, raster_px: int = 128) -> float:
    return holes(ours, artist, even(artist, raster_px))


class HolesTests(unittest.TestCase):
    def test_the_artists_own_coverage_reads_zero(self):
        self.assertEqual(measure(SOLID), 0.0)
        # And so does a shape the artist drew half see-through, traced the same.
        self.assertEqual(measure(square(120, 128), square(120, 128)), 0.0)

    def test_a_hole_and_a_stain_read_their_area(self):
        hole = SOLID.copy()
        hole[80:100, 80:100] = 0
        stain = SOLID.copy()
        stain[200:220, 200:220] = 255
        for ours in (hole, stain):
            self.assertAlmostEqual(measure(ours), 1e6 * 20 * 20 / N**2)

    def test_a_solid_shape_drawn_see_through_reads_what_it_lets_by(self):
        off = measure(square(120, 191))                    # 75 % opaque
        inside = 1e6 * (120 - 2 * 3) ** 2 / N**2           # but not beside the outline
        self.assertAlmostEqual(off, 0.25 * inside, delta=0.01 * inside)

    def test_an_outline_off_by_less_than_an_input_pixel_is_not_a_hole(self):
        self.assertEqual(measure(square(118, at=41)), 0.0)
        self.assertGreater(measure(square(104, at=48)), 0.0)


if __name__ == "__main__":
    unittest.main()
