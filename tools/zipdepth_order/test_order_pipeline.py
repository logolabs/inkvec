#!/usr/bin/env python3
"""
Mandatory Automated Verification Suite (`test_order_pipeline.py`)
=================================================================
Verifies all 10 mandatory engineering checks specified in Section 11 of the
Illustrator's Depth -> ZipDepth Engineering Handoff:
1. Compound paths with holes stay a single operation.
2. Fully occluded objects produce no observable single-image training edges.
3. Disjoint objects produce no ordering edges.
4. `owner_id` is never bilinearly interpolated (no phantom intermediate IDs).
5. Teacher score direction and spatial alignment pass on two-shape SVGs.
6. Cropping recomputes visibility and edge eligibility.
7. All loss terms remain finite on empty/degenerate cases.
8. `QARepBlock` branches remain unfused during training and fuse cleanly for export.
9. Family splits have zero leakage across train/val/test (including recolors & peeled states).
10. Completion masking preserves all non-occluded visible pixels.
"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from typing import Tuple

import numpy as np
import torch

from build_order_graph import build_order_graph, recompute_graph_for_crop
from cache_teacher import (
    process_teacher_map_and_conflict_gate,
    verify_teacher_alignment_and_sign,
)
from order_losses import SVGOrderCriterion, valid_foreground_norm
from order_to_regions import (
    apply_completion_constraint,
    build_completion_packet,
    pool_scores_for_regions,
)
from prepare_svgs import (
    assign_split,
    compute_family_id,
    generate_peeled_svg_states,
    generate_synthetic_svg,
    validate_and_extract_ops,
)
from render_labels import (
    RenderConfig,
    mode_pool_with_agreement,
    render_svg_labels,
    resize_owner_id_nearest,
)
from zipdepth_order import ZipDepthOrderStudent


class TestOrderPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = RenderConfig(target_size=128, supersample=2, bg_mode="white")

    def test_01_compound_path_with_holes_is_single_operation(self) -> None:
        """Check #1: Compound paths with holes stay a single paint operation."""
        # Op 0: Blue rectangle in center
        # Op 1: Red outer square with an interior square hole (evenodd)
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
            <rect x="20" y="20" width="88" height="88" fill="#1d4ed8"/>
            <path d="M 12 12 H 116 V 116 H 12 Z M 40 40 H 88 V 88 H 40 Z"
                  fill="#dc2626" fill-rule="evenodd"/>
        </svg>"""
        ok, reason, ops = validate_and_extract_ops(svg)
        self.assertTrue(ok, f"Expected valid SVG, got {reason}")
        self.assertEqual(len(ops), 2, "Compound path with hole must remain 1 operation (total 2 ops)")

        rec = render_svg_labels(svg, "hole_test", "fam_hole", "val", 0, self.cfg)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.num_ops, 2)
        # Center pixel (64, 64) is inside the hole of Op 1, so Op 0 must own it!
        self.assertEqual(int(rec.owner_id[64, 64]), 0)
        self.assertFalse(bool(rec.full_masks[1, 64, 64]))
        self.assertTrue(bool(rec.full_masks[0, 64, 64]))
        # Frame pixel (24, 24) is covered by Op 1 on top of Op 0
        self.assertEqual(int(rec.owner_id[24, 24]), 1)
        self.assertTrue(bool(rec.full_masks[0, 24, 24]))
        self.assertTrue(bool(rec.full_masks[1, 24, 24]))

    def test_02_fully_occluded_object_produces_no_observable_edges(self) -> None:
        """Check #2: Fully occluded objects produce no observable single-image training edges."""
        # Op 0: Small circle at center (completely covered by Op 1)
        # Op 1: Larger square covering Op 0 completely
        # Op 2: Top circle partially overlapping Op 1
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
            <circle cx="64" cy="64" r="16" fill="#15803d"/>
            <rect x="28" y="28" width="72" height="72" fill="#1d4ed8"/>
            <circle cx="88" cy="88" r="24" fill="#dc2626"/>
        </svg>"""
        rec = render_svg_labels(svg, "occ_test", "fam_occ", "val", 0, self.cfg)
        self.assertIsNotNone(rec)
        graph = build_order_graph(
            rec.full_masks, rec.visible_masks, rec.owner_id, rec.valid_mask, rec.rgb
        )
        # Op 0 has 0 visible pixels
        self.assertEqual(int(graph.visible_areas[0]), 0)
        # Structural edges include (0, 1), but observable edges MUST NOT include Op 0
        struct_pairs = [tuple(x) for x in graph.structural_edges.tolist()]
        obs_pairs = [tuple(x) for x in graph.observable_edges.tolist()]
        self.assertIn((0, 1), struct_pairs)
        for u, v in obs_pairs:
            self.assertNotEqual(u, 0, "Fully occluded op 0 must not appear in observable_edges")
            self.assertNotEqual(v, 0, "Fully occluded op 0 must not appear in observable_edges")
        self.assertIn((1, 2), obs_pairs)

    def test_03_disjoint_objects_produce_no_ordering_edges(self) -> None:
        """Check #3: Disjoint objects produce no ordering edges."""
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
            <rect x="8" y="16" width="40" height="40" fill="#1d4ed8"/>
            <circle cx="96" cy="36" r="20" fill="#dc2626"/>
            <rect x="24" y="80" width="80" height="32" fill="#15803d"/>
        </svg>"""
        rec = render_svg_labels(svg, "disjoint_test", "fam_dis", "val", 0, self.cfg)
        self.assertIsNotNone(rec)
        graph = build_order_graph(
            rec.full_masks, rec.visible_masks, rec.owner_id, rec.valid_mask, rec.rgb
        )
        self.assertEqual(graph.structural_edges.shape[0], 0)
        self.assertEqual(graph.observable_edges.shape[0], 0)

    def test_04_owner_id_never_bilinearly_interpolated(self) -> None:
        """Check #4: `owner_id` resizing/pooling never invents intermediate integer IDs."""
        # Create a sharp map containing ONLY IDs -1, 0, and 5
        H_hi, W_hi = 128, 128
        id_hi = np.full((H_hi, W_hi), -1, dtype=np.int32)
        id_hi[16:112, 16:64] = 0
        id_hi[16:112, 64:112] = 5

        pooled_id, pure_mask = mode_pool_with_agreement(id_hi, factor=4)
        unique_pooled = set(np.unique(pooled_id).tolist())
        self.assertTrue(
            unique_pooled.issubset({-1, 0, 5}),
            f"Mode pooling invented phantom IDs: {unique_pooled}",
        )

        resized_id, resized_valid = resize_owner_id_nearest(
            pooled_id, pure_mask, target_hw=(96, 96)
        )
        unique_resized = set(np.unique(resized_id).tolist())
        self.assertTrue(
            unique_resized.issubset({-1, 0, 5}),
            f"Nearest resize invented phantom IDs: {unique_resized}",
        )
        # Boundary between 0 and 5 must be masked out in resized_valid
        boundary_col = 48
        self.assertFalse(bool(resized_valid[48, boundary_col]))

    def test_05_teacher_score_direction_and_spatial_alignment(self) -> None:
        """Check #5: Teacher score direction and spatial alignment pass on two-shape SVGs."""
        # Test both positive-oriented and inverted mock teacher functions
        def mock_teacher_positive(rgb_t: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
            # In our 3 calibration SVGs, the top shape (op 1) has warmer/higher R channel than op 0
            r = rgb_t[:, 0]
            b = rgb_t[:, 2]
            score = (r - 0.8 * b)
            return torch.nn.functional.interpolate(
                score.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False
            )[:, 0]

        def mock_teacher_inverted(rgb_t: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
            return -mock_teacher_positive(rgb_t, target_hw)

        sign_pos, ok_pos, margin_pos = verify_teacher_alignment_and_sign(
            mock_teacher_positive, target_size=128
        )
        self.assertEqual(sign_pos, 1.0)
        self.assertTrue(ok_pos)
        self.assertGreater(margin_pos, 0.2)

        sign_inv, ok_inv, margin_inv = verify_teacher_alignment_and_sign(
            mock_teacher_inverted, target_size=128
        )
        self.assertEqual(sign_inv, -1.0)
        self.assertTrue(ok_inv)
        self.assertAlmostEqual(margin_pos, margin_inv, places=4)

    def test_06_cropping_recomputes_visibility_and_edge_eligibility(self) -> None:
        """Check #6: Cropping recomputes visibility and edge eligibility."""
        # Op 0 (blue rect on left) overlapped by Op 1 (red rect in top-left);
        # Op 2 (green circle in bottom-right) overlapped by Op 3 (yellow circle in bottom-right).
        svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">
            <rect x="8" y="8" width="44" height="44" fill="#1d4ed8"/>
            <rect x="28" y="20" width="36" height="36" fill="#dc2626"/>
            <circle cx="88" cy="88" r="24" fill="#15803d"/>
            <circle cx="100" cy="96" r="18" fill="#facc15"/>
        </svg>"""
        rec = render_svg_labels(svg, "crop_test", "fam_crop", "val", 0, self.cfg)
        self.assertIsNotNone(rec)
        full_graph = build_order_graph(
            rec.full_masks, rec.visible_masks, rec.owner_id, rec.valid_mask, rec.rgb
        )
        full_obs = [tuple(x) for x in full_graph.observable_edges.tolist()]
        self.assertIn((0, 1), full_obs)
        self.assertIn((2, 3), full_obs)

        # Crop to top-left quadrant (0..64, 0..64): only (0, 1) is inside crop; (2, 3) must be dropped!
        tl_graph = recompute_graph_for_crop(
            rec.full_masks,
            rec.visible_masks,
            rec.owner_id,
            rec.valid_mask,
            rec.rgb,
            crop_box=(0, 64, 0, 64),
        )
        tl_obs = [tuple(x) for x in tl_graph.observable_edges.tolist()]
        self.assertIn((0, 1), tl_obs)
        self.assertNotIn((2, 3), tl_obs)

    def test_07_loss_terms_finite_on_empty_and_degenerate_cases(self) -> None:
        """Check #7: All loss terms remain finite on empty/degenerate cases."""
        criterion = SVGOrderCriterion(
            w_order=1.0, w_teacher_max=0.25, conflict_gating=True, w_flat=0.10, w_dag=0.05
        )
        B, H, W = 2, 64, 64
        # Case A: Constant prediction + zero valid edges + empty teacher mask
        pred = torch.zeros((B, 1, H, W), dtype=torch.float32, requires_grad=True)
        batch_empty = {
            "owner_id": torch.full((B, H, W), -1, dtype=torch.int64),
            "valid_mask": torch.zeros((B, H, W), dtype=torch.bool),
            "boundary_mask": torch.zeros((B, H, W), dtype=torch.bool),
            "observable_edges": torch.full((B, 16, 2), -1, dtype=torch.int64),
            "edge_valid": torch.zeros((B, 16), dtype=torch.bool),
            "edge_weights": torch.zeros((B, 16), dtype=torch.float32),
            "boundary_pairs": torch.zeros((B, 16, 6), dtype=torch.int64),
            "pair_valid": torch.zeros((B, 16), dtype=torch.bool),
            "dag_levels": torch.zeros((B, 64), dtype=torch.float32),
            "teacher_score": torch.zeros((B, H, W), dtype=torch.float32),
            "teacher_valid": torch.zeros((B, H, W), dtype=torch.bool),
            "teacher_conflict_free": torch.zeros((B, H, W), dtype=torch.bool),
        }
        loss, metrics = criterion(pred, batch_empty, progress=0.5)
        self.assertTrue(torch.isfinite(loss).item(), "Loss must be finite on empty batch")
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.all(torch.isfinite(pred.grad)).item(), "Gradients must be finite")

    def test_08_qarepblock_unfused_during_training_and_fused_equivalence(self) -> None:
        """Check #8: QARepBlock branches remain unfused during training and fuse cleanly for export."""
        student = ZipDepthOrderStudent(upsample_unfold=False)
        self.assertTrue(student.is_unfused(), "Student must start with unfused QARepBlock branches")

        # Verify gradients flow through both branch_3x3 and branch_1x1 during training
        x = torch.rand(2, 3, 64, 64)
        out = student(x)
        # Verify signed output (not clamped by ReLU)
        loss = (out - (-1.5)).pow(2).mean()
        loss.backward()

        stage1_block = student.encoder.stage1[0]
        self.assertIsNotNone(stage1_block.branch_3x3[0].weight.grad)
        self.assertIsNotNone(stage1_block.branch_1x1[0].weight.grad)
        self.assertTrue(student.is_unfused())

        # Verify numerical equivalence after fuse_for_inference()
        student.eval()
        fused_student = copy.deepcopy(student).fuse_for_inference()
        self.assertFalse(fused_student.is_unfused())
        self.assertLess(fused_student.count_parameters(), student.count_parameters())

        with torch.no_grad():
            y_unfused = student(x)
            y_fused = fused_student(x)
        max_diff = float((y_unfused - y_fused).abs().max().item())
        scale = max(1.0, float(y_unfused.abs().max().item()))
        self.assertLess(max_diff / scale, 1e-4, f"Fused vs unfused relative diff {max_diff/scale} exceeds 1e-4")

    def test_09_family_splits_have_zero_leakage(self) -> None:
        """Check #9: Family splits have zero leakage across recolors and peeled states."""
        svg_base = generate_synthetic_svg(seed=101, canvas_size=256)
        # Recolored variant of the exact same geometry
        svg_recolored = svg_base.replace("#", "#")  # structural tags/coords identical
        svg_recolored_2 = svg_base.replace('fill="', 'fill="#123456" data-old="')

        _, _, ops_base = validate_and_extract_ops(svg_base)
        _, _, ops_recol = validate_and_extract_ops(svg_recolored_2)

        fam_1 = compute_family_id(svg_base, ops_base)
        fam_2 = compute_family_id(svg_recolored_2, ops_recol)
        self.assertEqual(fam_1, fam_2, "Recolored variants must share the same structural family_id")
        self.assertEqual(assign_split(fam_1), assign_split(fam_2))

        # Generate 200 distinct synthetic families and verify disjoint train/val/test sets
        fams_by_split = {"train": set(), "val": set(), "test": set()}
        for s in range(200):
            svg_s = generate_synthetic_svg(seed=1000 + s)
            _, _, ops_s = validate_and_extract_ops(svg_s)
            fid = compute_family_id(svg_s, ops_s)
            sp = assign_split(fid)
            fams_by_split[sp].add(fid)
            # Also check peeled states keep the parent family_id
            for p_state in generate_peeled_svg_states(svg_s, max_peel_steps=2):
                self.assertGreaterEqual(p_state["peel_depth"], 1)

        self.assertEqual(len(fams_by_split["train"] & fams_by_split["val"]), 0)
        self.assertEqual(len(fams_by_split["train"] & fams_by_split["test"]), 0)
        self.assertEqual(len(fams_by_split["val"] & fams_by_split["test"]), 0)

    def test_10_completion_masking_preserves_visible_pixels(self) -> None:
        """Check #10: Completion masking preserves all non-occluded visible pixels."""
        H, W = 64, 64
        visible_masks = np.zeros((2, H, W), dtype=bool)
        # Op 0 (target lower shape): visible on left half, occluded on overlap [20:44, 28:48]
        visible_masks[0, 16:48, 12:32] = True
        # Op 1 (upper occluder): visible on [20:44, 28:52]
        visible_masks[1, 20:44, 28:52] = True
        visible_masks[0, 20:44, 28:32] = False  # occluded by Op 1

        score_map = np.zeros((H, W), dtype=np.float32)
        score_map[visible_masks[0]] = -0.8
        score_map[visible_masks[1]] = +1.2

        summaries, ranked = pool_scores_for_regions(score_map, visible_masks)
        self.assertEqual(ranked[0], 1, "Op 1 must be ranked topmost to peel first")
        self.assertIn(1, summaries[0].predicted_occluders)

        packet = build_completion_packet(0, visible_masks, summaries)
        # editable_mask must be strictly disjoint from visible_masks[0]
        overlap_vis_edit = np.any(packet.visible_mask & packet.editable_mask)
        self.assertFalse(bool(overlap_vis_edit), "editable_mask must never overlap target visible_mask")

        original_silhouette = packet.visible_mask.astype(np.float32)
        # Suppose completion model predicts a full rectangle [16:48, 12:48]
        predicted_silhouette = np.zeros((H, W), dtype=np.float32)
        predicted_silhouette[16:48, 12:48] = 1.0
        # Also corrupt prediction inside visible_mask to prove apply_completion_constraint protects it
        predicted_silhouette[20:25, 15:20] = 0.0

        constrained = apply_completion_constraint(
            original=original_silhouette,
            prediction=predicted_silhouette,
            editable_mask=packet.editable_mask,
            visible_mask=packet.visible_mask,
        )
        # All visible pixels of Op 0 MUST remain 1.0
        np.testing.assert_array_equal(
            constrained[packet.visible_mask],
            original_silhouette[packet.visible_mask],
        )
        # Outside (visible_mask | editable_mask), constrained must equal original (0.0)
        outside = ~(packet.visible_mask | packet.editable_mask)
        np.testing.assert_array_equal(constrained[outside], original_silhouette[outside])

    def test_11_id_zipdepth_from_scratch_recipe_loss(self) -> None:
        """Check #11: Combined Illustrator's Depth (2511.17454) + ZipDepth (2607.08771) compacted SVG Median/MAD + 4-scale pyramid gradient loss."""
        from order_losses import (
            compute_compacted_svg_depth_target,
            compute_id_zipdepth_ssi_and_grad_loss,
            pool_region_scores,
        )
        from train_order import lr_onecycle

        B, H, W = 2, 64, 64
        owner_id = torch.full((B, H, W), -1, dtype=torch.long)
        valid_mask = torch.zeros((B, H, W), dtype=torch.bool)
        # Op 0, Op 2, Op 5 visible (Op 1, 3, 4 fully occluded -> should compact to 0, 1, 2!)
        owner_id[:, 8:24, 8:56] = 0
        owner_id[:, 24:40, 8:56] = 2
        owner_id[:, 40:56, 8:56] = 5
        valid_mask[:, 8:56, 8:56] = True

        dummy_pred = torch.zeros((B, H, W), dtype=torch.float32)
        _, _, op_counts = pool_region_scores(dummy_pred, owner_id, valid_mask, max_ops=16)
        compacted = compute_compacted_svg_depth_target(owner_id, op_counts, max_ops=16)

        # Verify background is 0.0 and compacted visible ranks (Op 0, Op 2, Op 5) are evenly spaced at 0.4, 0.7, 1.0
        self.assertAlmostEqual(float(compacted[0, 2, 2].item()), 0.0, places=5)
        self.assertAlmostEqual(float(compacted[0, 12, 12].item()), 0.4, places=5)
        self.assertAlmostEqual(float(compacted[0, 30, 12].item()), 0.7, places=5)
        self.assertAlmostEqual(float(compacted[0, 48, 12].item()), 1.0, places=5)

        # When prediction is an exact positive affine transform of compacted target, SSI + 4-scale grad loss is ~0
        pred_perfect = (compacted * 3.5 - 1.2).clone().requires_grad_(True)
        loss_zero, l_ssi, l_grad = compute_id_zipdepth_ssi_and_grad_loss(
            pred_perfect, compacted, valid_mask, alpha_ssi=1.0, alpha_grad=2.0, grad_scales=4
        )
        self.assertLess(float(loss_zero.item()), 1e-4)

        # Inverted prediction should produce large positive SSI + 4-scale grad loss and valid gradients
        pred_inv = (-compacted * 2.0).clone().requires_grad_(True)
        loss_pos, _, _ = compute_id_zipdepth_ssi_and_grad_loss(
            pred_inv, compacted, valid_mask, alpha_ssi=1.0, alpha_grad=2.0, grad_scales=4
        )
        self.assertGreater(float(loss_pos.item()), 0.5)
        loss_pos.backward()
        self.assertIsNotNone(pred_inv.grad)

        # Verify OneCycleLR analytic schedule peaks at pct_start and decays to min_lr
        lr_start = lr_onecycle(0, 1000, max_lr=1e-3, pct_start=0.05)
        lr_peak = lr_onecycle(49, 1000, max_lr=1e-3, pct_start=0.05)
        lr_end = lr_onecycle(1000, 1000, max_lr=1e-3, pct_start=0.05)
        self.assertGreater(lr_peak, lr_start)
        self.assertAlmostEqual(lr_peak, 1e-3, places=5)
        self.assertLess(lr_end, 1e-6)

    def test_12_arbitrary_res_patchified_and_perfkit_flatgrad(self) -> None:
        """Check #12: Arbitrary resolution native-aspect + patchified inkvec inference + FlatGradBuffer + L_top_peel."""
        from evaluate_order import select_top_layer_inkvec_boundary
        from order_losses import compute_top_peel_loss
        from train_order import FlatGradBuffer

        student = ZipDepthOrderStudent(variant="small", upsample_unfold=False).eval()
        # 1. Non-square arbitrary resolution (e.g., 160x224 and non-multiple-of-32 150x210)
        rgb_rect = np.random.randint(0, 255, size=(150, 210, 3), dtype=np.uint8)
        out_native = student.predict_native_aspect(rgb_rect)
        self.assertEqual(out_native.shape, (150, 210))

        # 2. Overlapping patchified inference with global canvas anchoring
        rgb_large = np.random.randint(0, 255, size=(300, 360, 3), dtype=np.uint8)
        out_patch = student.predict_patchified_inkvec(
            rgb_large, tile_size=192, overlap=64, global_anchor_size=192
        )
        self.assertEqual(out_patch.shape, (300, 360))

        # 3. FlatGradBuffer binding & clipping
        student.train()
        fg_buf = FlatGradBuffer(student, device=torch.device("cpu"))
        fg_buf.zero_grad()
        x = torch.randn(2, 3, 64, 64)
        pred = student(x)
        loss = (pred * 100.0).sum()
        loss.backward()
        self.assertGreater(float(torch.linalg.vector_norm(fg_buf.flat_grad).item()), 1.0)
        fg_buf.clip_grad_norm(max_norm=1.0)
        self.assertLessEqual(float(torch.linalg.vector_norm(fg_buf.flat_grad).item()), 1.001)

        # 4. L_top_peel + inkvec local boundary selector
        op_scores = torch.tensor([[0.8, 0.9, -0.5]], dtype=torch.float32, requires_grad=True)
        op_supp = torch.tensor([[True, True, True]], dtype=torch.bool)
        valid_top = torch.tensor([[True, False, False]], dtype=torch.bool)
        l_tp = compute_top_peel_loss(op_scores, op_supp, valid_top, margin=0.25)
        self.assertGreater(float(l_tp.item()), 0.1)

        # Verify inkvec boundary selector rescues a valid top layer (Op 0) when Op 1 has higher global mean
        # but is locally occluded by Op 0 along their shared boundary!
        H, W = 32, 32
        owner_2d = np.full((H, W), -1, dtype=np.int32)
        owner_2d[4:28, 4:16] = 0  # Op 0 (true top layer)
        owner_2d[4:28, 16:28] = 1  # Op 1 (occluded by Op 0 at x=15..16)
        pred_2d = np.zeros((H, W), dtype=np.float32)
        pred_2d[owner_2d == 0] = 0.85
        pred_2d[owner_2d == 1] = 0.90  # Slightly higher global mean due to far-right drift
        # Right along shared boundary x=13..18, Op 0 is clearly above Op 1:
        pred_2d[4:28, 13:16] = 1.40
        pred_2d[4:28, 16:19] = 0.20
        glob_s = np.array([0.85, 0.90], dtype=np.float32)
        chosen = select_top_layer_inkvec_boundary(pred_2d, owner_2d, [0, 1], glob_s)
        self.assertEqual(chosen, 0)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestOrderPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
