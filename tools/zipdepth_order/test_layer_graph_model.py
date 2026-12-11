import math
import unittest
from unittest.mock import patch

import torch

from layer_graph_model import (
    GRAPH_PRESETS, REGION_FEATURES, SPAN_FEATURES, ConvNeXtV2ContourBlock, LayerGraphTransformer,
    layer_graph_loss, span_reversal,
)
from train_layer_graph import BackendCompilerFailed, GraphExecution, grouping_average_precision


class LayerGraphModelTests(unittest.TestCase):
    def test_grouping_ap_counts_tied_scores_at_one_threshold(self):
        self.assertAlmostEqual(grouping_average_precision(
            torch.tensor([0., 0., 0., 30.]), torch.tensor([1, 0, 0, -1])
        ), 1 / 3)

    def test_refined_span_head_reverses_direction_consistently(self):
        model = LayerGraphTransformer(samples=48, width=16, contour_width=16,
                                      graph_layers=1, refined_heads=True).eval()
        batch = {
            "xy": torch.rand(1, 2, 48, 2), "hole": torch.zeros(1, 2, dtype=torch.long),
            "ring_region": torch.tensor([[0, 1]]), "ring_valid": torch.tensor([[True, True]]),
            "region": torch.rand(1, 2, REGION_FEATURES), "region_valid": torch.tensor([[True, True]]),
            "span": torch.rand(1, 1, SPAN_FEATURES), "span_left": torch.tensor([[0]]),
            "span_right": torch.tensor([[1]]), "span_valid": torch.tensor([[True]]),
        }
        reverse = {**batch, "span": batch["span"].index_select(-1, model.reverse_span),
                   "span_left": batch["span_right"], "span_right": batch["span_left"]}
        with torch.no_grad():
            grouping, relation, _ = model(batch)
            reverse_grouping, reverse_relation, _ = model(reverse)
        torch.testing.assert_close(grouping, reverse_grouping)
        torch.testing.assert_close(relation, reverse_relation[..., [1, 0, 2]])

    def test_reversed_span_features_follow_the_models_permutation(self):
        import numpy as np

        from prepare_layer_graphs import contour_pair_svg, span_features
        from svg_vector_graph import vector_graph_from_svg

        self.assertEqual(sorted(span_reversal()), list(range(SPAN_FEATURES)))
        graph = vector_graph_from_svg(contour_pair_svg(0).encode(), 384)
        junction_spans = {j["id"]: j["spans"] for j in graph["junctions"]}
        unit = max(graph["width"], graph["height"])
        checked = 0
        for index, span in enumerate(graph["spans"]):
            if span["start_junction"] is None:
                continue
            forward = np.asarray(span_features(span, graph, junction_spans, unit))
            graph["spans"][index] = {
                **span, "points": span["points"][::-1], "left": span["right"],
                "right": span["left"], "start_junction": span["end_junction"],
                "end_junction": span["start_junction"],
            }
            backward = np.asarray(span_features(graph["spans"][index], graph, junction_spans, unit))
            graph["spans"][index] = span
            np.testing.assert_allclose(backward, forward[span_reversal()], atol=1e-9)
            self.assertEqual(len(forward), SPAN_FEATURES)
            checked += 1
        self.assertGreater(checked, 0)

    def test_region_map_covers_the_page_and_ties_pixels_to_regions(self):
        import numpy as np

        from prepare_layer_graphs import contour_pair_svg, region_map
        from svg_vector_graph import vector_graph_from_svg

        graph = vector_graph_from_svg(contour_pair_svg(2).encode(), 384)
        ids, weights = region_map(graph, 64, 3)
        self.assertEqual(ids.shape, (64, 64, 3))
        total = weights.astype(int).sum(axis=-1)
        self.assertTrue((total <= 256).all() and (total[8:56, 8:56] >= 254).all())
        covered = np.zeros(len(graph["regions"]))
        np.add.at(covered, ids.ravel(), weights.ravel() / 255)
        unit = max(graph["width"], graph["height"])
        for region in graph["regions"]:
            expected = region["area"] * (64 / unit) ** 2
            self.assertAlmostEqual(covered[region["id"]], expected, delta=0.03 * expected + 2)

    def test_scene_map_starts_as_a_no_op_and_then_reaches_the_regions(self):
        model = LayerGraphTransformer(samples=48, width=16, contour_width=16, graph_layers=2,
                                      map_channels=8).eval()
        ids = torch.zeros(1, 8, 8, 2, dtype=torch.int16)
        ids[:, :, 4:, 0] = 1
        weights = torch.zeros(1, 8, 8, 2, dtype=torch.uint8)
        weights[..., 0] = 255
        batch = {
            "xy": torch.rand(1, 2, 48, 2), "hole": torch.zeros(1, 2, dtype=torch.long),
            "ring_region": torch.tensor([[0, 1]]), "ring_valid": torch.tensor([[True, True]]),
            "region": torch.rand(1, 2, REGION_FEATURES), "region_valid": torch.tensor([[True, True]]),
            "span": torch.rand(1, 1, SPAN_FEATURES), "span_left": torch.tensor([[0]]),
            "span_right": torch.tensor([[1]]), "span_valid": torch.tensor([[True]]),
        }
        mapped = {**batch, "map_ids": ids, "map_weights": weights}
        with torch.no_grad():
            plain = model(batch)[1]
            torch.testing.assert_close(model(mapped)[1], plain)
            for block in model.scene_map.values():
                torch.nn.init.normal_(block.pool.weight)
            changed = model(mapped)[1]
        self.assertTrue(torch.isfinite(changed).all())
        self.assertFalse(torch.allclose(changed, plain))

    def test_input_noise_keeps_shapes_and_the_straight_through_values(self):
        from layer_graph_noise import perturb

        torch.manual_seed(0)
        batch = {
            "xy": torch.rand(2, 3, 64, 2), "region": torch.rand(2, 4, REGION_FEATURES),
            "span": torch.rand(2, 5, SPAN_FEATURES), "same": torch.zeros(2, 4, 4),
        }
        batch["span"][..., 2 * 16 + 9 + 5] = 1.0     # the left face's outline is present
        self.assertIs(perturb(batch, 0), batch)
        noisy = perturb(batch, 1.0)
        for key in ("xy", "region", "span"):
            self.assertEqual(noisy[key].shape, batch[key].shape)
            self.assertTrue(torch.isfinite(noisy[key]).all())
            self.assertFalse(torch.equal(noisy[key], batch[key]))
        self.assertIs(noisy["same"], batch["same"])
        self.assertTrue(torch.equal(noisy["region"][..., 3], batch["region"][..., 3]))
        at = 2 * 16 + 9
        own, other = noisy["span"][..., at + 1:at + 3], noisy["span"][..., at + 3:at + 5]
        torch.testing.assert_close(noisy["span"][..., at + 6], (own * other).sum(dim=-1))
        # Small on the whole: half the outline samples move by under half a percent of the shape.
        self.assertLess((noisy["xy"] - batch["xy"]).abs().median().item(), 0.005)

    def flat_batch(self):
        import numpy as np

        from prepare_layer_graphs import contour_pair_svg, graph_inputs
        from svg_vector_graph import vector_graph_from_svg

        graph = vector_graph_from_svg(contour_pair_svg(0).encode(), 384)
        values, _, _ = graph_inputs(graph, 64, 0, 3)
        batch = {key: torch.from_numpy(np.ascontiguousarray(value))[None] for key, value in values.items()}
        # one padded region, span and piece, as in a bucketed batch
        for key, value in list(batch.items()):
            if key.startswith(("region", "span", "piece")):
                batch[key] = torch.cat((value, torch.zeros_like(value[:, :1])), dim=1)
        return batch

    def test_flat_model_gives_the_same_answer_whichever_way_spans_are_walked(self):
        from layer_flat_model import FlatLayerTransformer, reverse_spans

        torch.manual_seed(0)
        model = FlatLayerTransformer(width=32, heads=4, layers=2).eval()
        for parameter in model.parameters():      # leave the zero start, so every part matters
            if parameter.abs().sum() == 0:
                torch.nn.init.normal_(parameter, std=0.2)
        batch = self.flat_batch()
        turn = torch.zeros_like(batch["span_valid"])
        turn[:, ::2] = True
        turned = reverse_spans(batch, turn & batch["span_valid"])
        with torch.no_grad():
            group, relation, _ = model(batch)
            group_back, relation_back, _ = model(turned)
        swapped = torch.where(turn[..., None], relation_back[..., [1, 0, 2]], relation_back)
        valid = batch["span_valid"]
        torch.testing.assert_close(swapped[valid], relation[valid], atol=1e-5, rtol=1e-4)
        keep = batch["region_valid"][:, :, None] & batch["region_valid"][:, None, :]
        torch.testing.assert_close(group_back[keep], group[keep], atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.isfinite(group).all() and torch.isfinite(relation).all())
        # and the answer is not trivially the same for both sides
        self.assertFalse(torch.allclose(relation[valid][:, 0], relation[valid][:, 1], atol=1e-4))

    def test_radio_group_pair_only_reads_its_silhouette_patches(self):
        from layer_flat_model import MaskedSilhouettePairs

        torch.manual_seed(1)
        model = MaskedSilhouettePairs(16, 32, 16, 8).eval()
        patches = torch.randn(1, 9, 16)
        coverage = torch.zeros(1, 3, 9)
        coverage[0, 0, :2] = 1
        coverage[0, 1, 2:4] = 1
        coverage[0, 2, 4] = 1
        altered = patches.clone()
        altered[:, 4] = torch.randn(16) * 8
        with torch.no_grad():
            _, initial, _ = model(patches, coverage)
            _, changed, _ = model(altered, coverage)
        torch.testing.assert_close(initial[:, :2, :2], changed[:, :2, :2])
        torch.testing.assert_close(initial, initial.transpose(-1, -2))
        self.assertFalse(torch.allclose(initial[:, :2, 2], changed[:, :2, 2]))

    def test_radio_positions_distinguish_identical_patches_at_different_2d_cells(self):
        from layer_flat_model import MaskedSilhouettePairs
        from layer_radio import region_patch_coverage

        torch.manual_seed(3)
        model = MaskedSilhouettePairs(16, 32, 16, 8).eval()
        features = torch.ones(1, 2, 2, 16)
        ids = torch.tensor([[[[0], [1]], [[2], [3]]]])
        weights = torch.full_like(ids, 255)
        coverage = region_patch_coverage(features, ids, weights, 4)
        torch.testing.assert_close(coverage[0], torch.eye(4))
        with torch.no_grad():
            _, _, silhouette = model(features.flatten(1, 2), coverage)
        self.assertFalse(torch.allclose(silhouette[:, 0], silhouette[:, 1]))
        self.assertFalse(torch.allclose(silhouette[:, 0], silhouette[:, 2]))

    def test_radio_z_order_swaps_silhouette_inputs_with_span_direction(self):
        from layer_flat_model import FlatLayerTransformer, reverse_spans

        torch.manual_seed(2)
        model = FlatLayerTransformer(width=32, heads=4, layers=2, pieces=False, radio_dim=16).eval()
        batch = self.flat_batch()
        n_regions, n_spans = batch["region"].shape[1], batch["span"].shape[1]
        batch.update(radio_patches=torch.randn(1, 9, 16), radio_coverage=torch.rand(1, n_regions, 9),
                     radio_span=torch.randn(1, n_spans, 3, 16))
        turn = batch["span_valid"]
        with torch.no_grad():
            group, relation, _ = model(batch)
            other_group, other_relation, _ = model(reverse_spans(batch, turn))
        torch.testing.assert_close(group, other_group)
        torch.testing.assert_close(relation[turn], other_relation[..., [1, 0, 2]][turn],
                                   atol=1e-5, rtol=1e-4)

    def test_radio_scene_transformer_reads_context_and_respects_pair_symmetry(self):
        from layer_flat_model import reverse_spans
        from layer_radio_transformer import RadioSceneTransformer

        torch.manual_seed(5)
        model = RadioSceneTransformer(radio_dim=16, width=32, heads=4, layers=2,
                                      pair_width=16, context_side=3).eval()
        batch = self.flat_batch()
        n, s = batch["region"].shape[1], batch["span"].shape[1]
        patches = torch.randn(1, 9, 16)
        coverage = torch.ones(1, n, 9)
        coverage[..., -1] = 0
        batch.update(radio_patches=patches, radio_coverage=coverage,
                     radio_span=torch.randn(1, s, 3, 16))
        altered = patches.clone()
        altered[:, -1] = torch.randn(16) * 3
        with torch.no_grad():
            group, relation, _ = model(batch)
            changed, _, _ = model({**batch, "radio_patches": altered})
            reverse_group, reverse_relation, _ = model(reverse_spans(batch, batch["span_valid"]))
        torch.testing.assert_close(group, group.transpose(-1, -2))
        torch.testing.assert_close(group, reverse_group, atol=1e-6, rtol=1e-4)
        valid = batch["span_valid"]
        torch.testing.assert_close(relation[valid], reverse_relation[..., [1, 0, 2]][valid],
                                   atol=1e-6, rtol=1e-4)
        self.assertFalse(torch.allclose(group[:, 0, 1], changed[:, 0, 1]))

    def test_common_cover_reads_a_shape_in_front_of_two_regions(self):
        from layer_flat_model import common_cover

        # Region 0 is in front of 1 (walked with 0 on the left) and of 2 (0 on the right);
        # regions 1 and 2 also touch region 3, which is behind both. One padded span.
        left = torch.tensor([[0, 2, 1, 2, 0]])
        right = torch.tensor([[1, 0, 3, 3, 0]])
        relation = torch.tensor([[[9., 0, 0], [0, 9., 0], [9., 0, 0], [9., 0, 0], [9., 0, 0]]])
        valid = torch.tensor([[True, True, True, True, False]])
        cover = common_cover(relation, left, right, valid, torch.ones(1, 5), 4)[0]
        self.assertGreater(cover[1, 2], 0.99)        # both lie behind region 0
        self.assertEqual(cover[1, 2], cover[2, 1])
        self.assertLess(cover[0, 3], 0.01)           # nothing is in front of region 0
        self.assertLess(cover[1, 3], 0.01)           # region 3 is behind 1, not beside it

    def test_flat_model_with_the_cover_fact_is_still_direction_proof(self):
        from layer_flat_model import FlatLayerTransformer, build_model, reverse_spans

        torch.manual_seed(0)
        model = build_model({"arch": "flat", "width": 32, "heads": 4, "layers": 2,
                             "cover_fact": True}).eval()
        self.assertIsInstance(model, FlatLayerTransformer)
        for parameter in model.parameters():
            if parameter.abs().sum() == 0:
                torch.nn.init.normal_(parameter, std=0.2)
        batch = self.flat_batch()
        turn = torch.zeros_like(batch["span_valid"])
        turn[:, 1::2] = True
        with torch.no_grad():
            group, _, _ = model(batch)
            group_back, _, _ = model(reverse_spans(batch, turn & batch["span_valid"]))
            model.cover_fact = False
            with self.assertRaises(RuntimeError):     # the head was sized for the two extra facts
                model(batch)
        keep = batch["region_valid"][:, :, None] & batch["region_valid"][:, None, :]
        torch.testing.assert_close(group_back[keep], group[keep], atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.isfinite(group).all())

    def test_flat_model_ignores_padding_and_trains(self):
        from layer_flat_model import FlatLayerTransformer
        from layer_graph_noise import perturb

        torch.manual_seed(0)
        model = FlatLayerTransformer(width=32, heads=4, layers=2)
        for parameter in model.parameters():
            if parameter.abs().sum() == 0:
                torch.nn.init.normal_(parameter, std=0.2)
        batch = self.flat_batch()
        model.eval()
        with torch.no_grad():
            group, relation, _ = model(batch)
            junk = dict(batch)
            for key in ("region", "span", "piece"):
                junk[key] = batch[key].clone()
                junk[key][:, -1] = 7.0                       # garbage in the padded slots
            group_junk, relation_junk, _ = model(junk)
        n, e = batch["region"].shape[1] - 1, batch["span"].shape[1] - 1
        torch.testing.assert_close(group_junk[:, :n, :n], group[:, :n, :n], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(relation_junk[:, :e], relation[:, :e], atol=1e-5, rtol=1e-4)
        model.train()
        noisy = perturb(batch, 1.0)
        self.assertFalse(torch.equal(noisy["piece"], batch["piece"]))
        group, relation, _ = model(noisy)
        (group.sum() + relation.sum()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_an_empty_batch_slot_and_the_fill_bias_stay_finite(self):
        model = LayerGraphTransformer(samples=48, width=16, contour_width=16, graph_layers=1,
                                      refined_heads=True).eval()
        torch.nn.init.constant_(model.fill_bias, 1.0)
        batch = {
            "xy": torch.rand(2, 2, 48, 2), "hole": torch.zeros(2, 2, dtype=torch.long),
            "ring_region": torch.tensor([[0, 1], [0, 0]]),
            "ring_valid": torch.tensor([[True, True], [False, False]]),
            "region": torch.rand(2, 2, REGION_FEATURES),
            "region_valid": torch.tensor([[True, True], [False, False]]),
            "span": torch.rand(2, 1, SPAN_FEATURES), "span_left": torch.tensor([[0], [0]]),
            "span_right": torch.tensor([[1], [0]]),
            "span_valid": torch.tensor([[True], [False]]),
        }
        with torch.no_grad():
            grouping, relation, _ = model(batch)
        self.assertTrue(torch.isfinite(grouping).all() and torch.isfinite(relation).all())

    def test_compiler_failure_retries_once_and_clears_partial_gradients(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.ones(1, 2)

        def failing_forward(batch):
            model(batch).sum().backward()
            raise BackendCompilerFailed(failing_forward, RuntimeError("test compile failure"))

        with patch("torch.compile", return_value=failing_forward):
            execution = GraphExecution(model, compile_model=True)

        def backward(forward):
            forward(x).sum().backward()

        execution.run(backward, lambda: optimizer.zero_grad(set_to_none=True))
        self.assertFalse(execution.compiled)
        torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))
        torch.testing.assert_close(model.bias.grad, torch.ones_like(model.bias))

    def test_loss_matches_manual_calculation_and_excludes_unknown_labels(self):
        group = torch.tensor([[[5.0, 0.0, 20.0], [8.0, 4.0, -2.0], [1.0, 6.0, 5.0]]],
                             requires_grad=True)
        relation = torch.tensor([[[math.log(2), 0.0, 0.0], [0.0, math.log(3), 0.0],
                                  [60.0, -60.0, 0.0]]], requires_grad=True)
        batch = {"same": torch.tensor([[[-1, 1, -1], [-1, -1, 0], [-1, -1, -1]]]),
                 "span_class": torch.tensor([[0, 2, -1]])}
        loss = layer_graph_loss(group, relation, batch)
        expected = math.log(2) + math.log1p(math.exp(-2)) + (math.log(2) + math.log(5)) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertTrue(torch.all(group.grad[batch["same"] == -1] == 0))
        self.assertTrue(torch.all(relation.grad[0, 2] == 0))
        self.assertLess(group.grad[0, 0, 1].item(), 0)
        self.assertGreater(group.grad[0, 1, 2].item(), 0)

    def test_loss_without_any_supervision_is_zero_and_finite(self):
        group = torch.randn(1, 2, 2, requires_grad=True)
        relation = torch.randn(1, 2, 3, requires_grad=True)
        batch = {"same": torch.full((1, 2, 2), -1), "span_class": torch.full((1, 2), -1)}
        loss = layer_graph_loss(group, relation, batch)
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.all(group.grad == 0))
        self.assertTrue(torch.all(relation.grad == 0))

    def test_convnext_preserves_circular_shift_equivariance(self):
        block = ConvNeXtV2ContourBlock(16, dilation=4)
        x = torch.randn(2, 32, 16)
        torch.testing.assert_close(block(x.roll(7, dims=1)), block(x).roll(7, dims=1))

    def test_presets_share_the_contour_encoder(self):
        configs = [GRAPH_PRESETS[name] for name in ("medium", "large")]
        models = [LayerGraphTransformer(**config) for config in configs]
        contour_modules = ("stem", "contour_conv", "contour")

        def contour_parameters(model):
            return sum(p.numel() for name, p in model.named_parameters()
                       if name.split(".")[0] in contour_modules)

        self.assertEqual(contour_parameters(models[0]), contour_parameters(models[1]))
        self.assertAlmostEqual(contour_parameters(models[0]) / 1e6, 5, delta=0.25)
        for model, expected in zip(models, (20, 48)):
            self.assertAlmostEqual(sum(p.numel() for p in model.parameters()) / 1e6,
                                   expected, delta=1.0)


if __name__ == "__main__":
    unittest.main()
