"""Node placement against the artist's file (`inkvec_bench/nodes.py`): each node's description
on drawings whose answer is known by construction, the matching behind node F1, and the
two-sample critic on sets that are and are not distinguishable. numpy, scipy, scikit-learn;
no renders, no tracer."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench import nodes

HEAD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
K = 4 / 3 * (math.sqrt(2) - 1)       # the quarter circle's handle, as a share of the radius


def svg(body: str) -> str:
    return HEAD + body + "</svg>"


def circle_path(cx=12.0, cy=12.0, r=8.0) -> str:
    """A circle as four cubics with nodes at the extrema, as an editor draws one."""
    h = K * r
    pts = [(cx + r, cy), (cx, cy + r), (cx - r, cy), (cx, cy - r)]
    d = f"M{pts[0][0]},{pts[0][1]}"
    for i in range(4):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % 4]
        t0 = ((y0 - cy) / r * -1, (x0 - cx) / r)          # tangent at p0, counter-clockwise
        t1 = ((y1 - cy) / r * -1, (x1 - cx) / r)
        d += (f"C{x0 + h * t0[0]},{y0 + h * t0[1]} {x1 - h * t1[0]},{y1 - h * t1[1]} {x1},{y1}")
    return d + "Z"


def col(name: str) -> int:
    return nodes.FEATURE_NAMES.index(name)


class DescriptionTests(unittest.TestCase):
    def test_a_circle_drawn_at_its_extrema_has_smooth_symmetric_axis_nodes(self):
        ns = nodes.nodes(svg(f'<path d="{circle_path()}" fill="#000"/>'), 24.0)
        self.assertEqual(len(ns), 4)
        for x, y, f in ns:
            self.assertAlmostEqual(f[col("turn")], 0.0, places=6)
            self.assertAlmostEqual(f[col("h_ratio")], 0.0, places=6)
            self.assertAlmostEqual(f[col("tan_axisdev")], 0.0, places=6)
            self.assertAlmostEqual(f[col("sweep_out")], 90.0, places=6)
            self.assertEqual(f[col("sub_nodes")], 4.0)
            # Each node's mirror image across the circle's centre lines is another node.
            self.assertAlmostEqual(f[col("mirror_v")], -4.0, places=3)
            self.assertAlmostEqual(f[col("mirror_h")], -4.0, places=3)

    def test_a_square_has_four_right_angled_line_corners_sharing_coordinates(self):
        ns = nodes.nodes(svg('<path d="M4,4L20,4L20,20L4,20Z" fill="#000"/>'), 24.0)
        self.assertEqual(len(ns), 4)
        for x, y, f in ns:
            self.assertEqual((f[col("in_L")], f[col("out_L")]), (1.0, 1.0))
            self.assertAlmostEqual(f[col("turn")], 90.0, places=6)
            self.assertAlmostEqual(f[col("len_out_px")], 16.0, places=6)
            self.assertAlmostEqual(f[col("tie_x")], -4.0, places=3)   # a shared x
            self.assertAlmostEqual(f[col("tie_y")], -4.0, places=3)

    def test_a_stroked_element_and_the_white_page_are_not_read(self):
        page = '<rect x="0" y="0" width="24" height="24" fill="#ffffff"/>'
        stroke = '<path d="M2,2L22,22" fill="none" stroke="#000"/>'
        self.assertEqual(nodes.nodes(svg(page + stroke), 24.0), [])

    def test_every_node_has_every_feature(self):
        ns = nodes.nodes(svg(f'<path d="{circle_path()}M2,2L6,2L6,6Z" fill="#000"/>'), 24.0)
        self.assertTrue(all(len(f) == len(nodes.FEATURE_NAMES) for _, _, f in ns))


class MatchTests(unittest.TestCase):
    def test_matching_is_one_to_one_within_the_radius(self):
        a = np.array([[0.0, 0.0], [0.5, 0.0], [10.0, 0.0]])
        b = np.array([[0.2, 0.0]])
        self.assertEqual(nodes.matches(a, b, 1.0), 1)
        self.assertEqual(nodes.matches(b, a, 1.0), 1)
        self.assertEqual(nodes.matches(a, np.array([[3.0, 0.0]]), 1.0), 0)

    def test_f1_of_a_file_against_itself_is_one_and_extra_nodes_cost_precision(self):
        a = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
        self.assertEqual(nodes.f1({"x/a": (a, a)})["f1"], 1.0)
        extra = np.vstack([a, [[2.5, 0.0], [7.5, 0.0], [12.0, 0.0]]])
        r = nodes.f1({"x/a": (extra, a)})
        self.assertAlmostEqual(r["precision"], 0.5)
        self.assertAlmostEqual(r["recall"], 1.0)


class CriticTests(unittest.TestCase):
    def _sets(self, shift: float) -> dict:
        rng = np.random.default_rng(1)
        out = {}
        for i in range(20):
            t = rng.normal(0.0, 1.0, (40, 3))
            a = rng.normal(shift, 1.0, (40, 3))
            out[f"f{i % 2}/{i}"] = (t, a)
        return out

    def test_the_critic_separates_different_sets_and_not_identical_ones(self):
        self.assertGreater(nodes.critic_auc(self._sets(3.0)), 0.95)
        self.assertLess(abs(nodes.critic_auc(self._sets(0.0)) - 0.5), 0.1)

    def test_too_few_icons_for_the_folds_is_not_a_number(self):
        few = dict(list(self._sets(3.0).items())[:3])
        self.assertTrue(math.isnan(nodes.critic_auc(few)))


if __name__ == "__main__":
    unittest.main()
