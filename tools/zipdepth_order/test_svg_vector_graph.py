import unittest
from unittest.mock import patch

from svg_layer_graph import normalized_silhouette
from svg_vector_graph import vector_graph_from_svg


def graph(body):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{body}</svg>'
    return vector_graph_from_svg(svg.encode(), size=100)


class VectorGraphTests(unittest.TestCase):
    def test_silhouette_normalization_preserves_aspect_and_hole_position(self):
        outer = [(4, 8), (8, 8), (8, 10), (4, 10)]
        hole = [(5, 8.5), (6, 8.5), (6, 9), (5, 9)]
        polygon = {"outer": outer, "holes": [hole]}
        result = normalized_silhouette([polygon], 12)[0]
        self.assertEqual(len(result["outer"]), 12)
        self.assertEqual([max(axis) for axis in zip(*result["outer"])], [1.0, 0.5])
        self.assertEqual(result["holes"][0][0], [0.25, 0.125])

        def transform(ring):
            return [(2 * x + 10, 2 * y - 3) for x, y in ring]

        moved = {"outer": transform(outer), "holes": [transform(hole)]}
        self.assertEqual(normalized_silhouette([moved], 12)[0], result)

    def test_occluder_preserves_source_identity_without_rendering(self):
        with patch("svg_layer_graph._render_svg_bytes_rgba", side_effect=AssertionError):
            result = graph(
                '<circle cx="50" cy="50" r="35" fill="red"/>'
                '<rect x="43" y="8" width="14" height="84" fill="black"/>'
            )
        self.assertEqual(len(result["regions"]), 4)
        self.assertEqual(len(result["junctions"]), 4)
        supervision = result["supervision"]
        self.assertEqual(sum(set(ids) == {0} for ids in supervision["source_area_by_region"]), 2)
        self.assertEqual(
            sum("left_occludes_right" in labels for labels in supervision["relation_by_span_segment"]),
            2,
        )

    def test_equal_paint_joins_at_shared_span(self):
        result = graph(
            '<rect x="10" y="10" width="40" height="80" fill="red"/>'
            '<rect x="50" y="10" width="40" height="80" fill="#ff0000"/>'
        )
        self.assertEqual(len(result["regions"]), 2)
        self.assertEqual(result["junctions"], [])
        self.assertEqual(set(result["supervision"]["source_area_by_region"][1]), {0, 1})

    def test_equal_paint_stays_separate_at_point_contact(self):
        result = graph(
            '<rect x="10" y="10" width="40" height="40" fill="red"/>'
            '<rect x="50" y="50" width="40" height="40" fill="#ff0000"/>'
        )
        self.assertEqual(len(result["regions"]), 3)

    def test_different_paints_touch_without_occluding(self):
        result = graph(
            '<rect x="10" y="10" width="40" height="80" fill="red"/>'
            '<rect x="50" y="10" width="40" height="80" fill="blue"/>'
        )
        labels = result["supervision"]["relation_by_span_segment"]
        self.assertEqual({value for span in labels for value in span}, {None, "touching"})

    def test_evenodd_hole(self):
        result = graph('<path fill="red" fill-rule="evenodd" d="M10 10H90V90H10Z M25 25H75V75H25Z"/>')
        self.assertEqual(len(result["regions"]), 3)
        self.assertEqual(len(result["regions"][-1]["polygons"][0]["holes"]), 1)

    def test_transformed_use(self):
        result = graph(
            '<defs><rect id="shape" width="10" height="12"/></defs>'
            '<g fill="red" transform="translate(20 30)"><use href="#shape" x="10"/></g>'
        )
        self.assertEqual(result["regions"][-1]["bbox"], (30, 30, 40, 42))


if __name__ == "__main__":
    unittest.main()
