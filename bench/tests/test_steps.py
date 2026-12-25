"""The gate's false-step axis on pictures whose answer is known. Needs numpy and scipy."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench.steps import EDGE, FREE, smooth  # noqa: E402
from inkvec_bench.steps import steps as measure  # noqa: E402

N = 256


def picture(f) -> np.ndarray:
    """The 8-bit grey picture of `f(x, y)`, in levels."""
    y, x = np.mgrid[0:N, 0:N].astype(float)
    return np.repeat(np.floor(f(x, y) + 0.5).astype(np.uint8)[..., None], 3, axis=2)


RAMP = picture(lambda x, y: 60 + 0.4 * x)


def steps(ours: np.ndarray, artist: np.ndarray, raster_px: int) -> float:
    return measure(ours, artist, smooth(artist, raster_px))


class StepsTests(unittest.TestCase):
    def test_the_artists_own_shading_reads_zero_however_it_is_rounded(self):
        self.assertEqual(steps(RAMP, RAMP, 128), 0.0)
        # The same ramp half a level up rounds elsewhere, all along it.
        self.assertEqual(steps(picture(lambda x, y: 60.5 + 0.4 * x), RAMP, 128), 0.0)

    def test_a_false_step_reads_its_height_times_its_length(self):
        for height in (6, 12):
            for span in (N, N // 2):
                ours = picture(lambda x, y: 60 + 0.4 * x + height * ((y > 99) & (x < span)))
                # The block's top, and its side where that is inside the picture.
                length = span + (N - 100) * (span < N)
                self.assertAlmostEqual(steps(ours, RAMP, 128) / ((height - FREE) * length / N),
                                       1.0, delta=0.1)

    def test_strips_cost_more_the_coarser_they_are(self):
        strips = [steps(picture(lambda x, y: 60 + 0.4 * w * np.floor(x / w)), RAMP, 128)
                  for w in (4, 16, 64)]
        self.assertEqual(strips[0], 0.0)      # steps of less than 2 levels: rounding
        self.assertLess(strips[1], strips[2])

    def test_a_real_edge_moved_by_less_than_an_input_pixel_is_not_a_false_step(self):
        def edge(at):
            return picture(lambda x, y: 60 + 0.2 * y + 90 * (x > at))
        self.assertEqual(steps(edge(101), edge(100), 128), 0.0)
        # A second edge far from it is, and so is a smooth place where the artist has a slope.
        self.assertGreater(steps(np.minimum(edge(100), edge(200)), edge(100), 128), 40.0)
        steep = picture(lambda x, y: 60 + (EDGE / 2 - 0.5) * np.minimum(x, 60))
        self.assertGreater(steps(picture(lambda x, y: 0 * x + 135), steep, 128), 0.0)


if __name__ == "__main__":
    unittest.main()
