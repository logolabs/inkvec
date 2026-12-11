#!/usr/bin/env python3
"""
End-to-End Orchestrator for Illustrator's Depth -> ZipDepth Handoff (`run_full_handoff_pipeline.py`)
====================================================================================================
Executes the complete verification, data preparation, 4x supersampled rendering,
frozen 1536x1536 teacher caching, Phase A overfit check, Phase B matched runs
(Runs A/B/C/D + head/DAG ablations), Phase C 512px resolution check, Phase D
iterative peeling evaluation, Phase E branch fusion & <0.2pp parity export,
and device runtime benchmarking on 1-2 NVIDIA GH200 GPUs under `perun monitor`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark_device import run_full_benchmark
from cache_teacher import (
    FrozenIllustratorsDepthTeacher,
    TeacherMetadata,
    _render_single_manifest_task,
    _teacher_gpu_worker,
    build_dataset_shards,
    compute_file_sha256,
    process_teacher_map_and_conflict_gate,
    unpack_sample_masks,
    verify_teacher_alignment_and_sign,
)
from evaluate_order import evaluate_model_on_loader, paired_bootstrap_family_diff
from evaluate_peeling import evaluate_peeling_on_loader
from export_order import export_and_verify_student
from order_to_regions import (
    apply_completion_constraint,
    build_completion_packet,
    pool_scores_for_regions,
)
from prepare_svgs import build_manifest
from svg_order_dataset import SVGOrderDataset, collate_order_batch
from test_order_pipeline import TestOrderPipeline
from train_order import (
    _train_worker_batch_on_gpu,
    _train_worker_on_gpu,
    run_phase_a_overfit,
    train_single_run,
)
from vello_zerodisk import write_zero_disk_descriptor
from zipdepth_order import ZipDepthOrderStudent


def build_shards_multi_gpu(
    manifest_path: Path,
    output_dir: Path,
    illustrators_depth_root: Path,
    teacher_ckpt_path: Path,
    target_size: int = 384,
    supersample: int = 4,
    variants_per_train_svg: int = 2,
    shard_size: int = 256,
    cpu_workers: int = 48,
    teacher_batch_size: int = 8,
    with_teacher: bool = True,
) -> Dict[str, Any]:
    """
    Parallel CPU rendering + multi-GPU (`cuda:0`, `cuda:1`) frozen teacher target caching.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    records_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            sp = rec.get("split", "train")
            if sp in records_by_split:
                records_by_split[sp].append(rec)

    teacher_meta: Optional[TeacherMetadata] = None
    sign_mult = 1.0
    if with_teacher:
        t0_cal = time.time()
        teacher_cal = FrozenIllustratorsDepthTeacher(
            illustrators_depth_root=illustrators_depth_root,
            checkpoint_path=teacher_ckpt_path,
            device="cuda:0" if torch.cuda.is_available() else "cpu",
            use_bf16=True,
        )
        sign_mult, align_ok, margin = verify_teacher_alignment_and_sign(
            teacher_cal.forward_raw, target_size=target_size
        )
        del teacher_cal
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if not align_ok:
            raise RuntimeError(f"Teacher alignment/sign check failed: margin={margin:.4f}")
        ckpt_sha = compute_file_sha256(teacher_ckpt_path, max_bytes=64 * 1024 * 1024)
        teacher_meta = TeacherMetadata(
            repo_revision="d73b30c7def04666094cce46f6de12dc5f306adb",
            submodule_revision="9efe5c1def37a26c5367a71df664b18e1306c708",
            checkpoint_path=str(teacher_ckpt_path),
            checkpoint_sha256=ckpt_sha,
            input_size=1536,
            norm_mean=(0.5, 0.5, 0.5),
            norm_std=(0.5, 0.5, 0.5),
            raw_formula="-1.0 / clamp(canonical_inverse_depth, 1e-4, 1e4)",
            sign_multiplier=sign_mult,
            sign_convention="larger_is_above",
            two_shape_alignment_passed=align_ok,
            two_shape_margin=margin,
        )
        print(
            f"[Step 3] Teacher calibrated in {time.time() - t0_cal:.1f}s: "
            f"sign={sign_mult:+.1f}, margin={margin:.4f}, passed={align_ok}",
            flush=True,
        )

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    summary_stats: Dict[str, Any] = {
        "target_size": target_size,
        "supersample": supersample,
        "with_teacher": with_teacher,
        "num_gpus_used": num_gpus,
        "teacher_metadata": asdict(teacher_meta) if teacher_meta else None,
        "splits": {},
    }

    ctx = mp.get_context("spawn")

    for split_name in ["train", "val", "test"]:
        split_recs = records_by_split[split_name]
        if not split_recs:
            continue
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        tasks = []
        n_vars = variants_per_train_svg if split_name == "train" else 1
        for rec in split_recs:
            v_count = 1 if rec.get("is_peeled", False) else n_vars
            for v_idx in range(v_count):
                bg_mode = "random" if (split_name == "train" and v_idx > 0) else "contrast"
                tasks.append((rec, v_idx, target_size, bg_mode, supersample))

        t_r0 = time.time()
        rendered_samples: List[Dict[str, Any]] = []
        with cf.ProcessPoolExecutor(max_workers=cpu_workers, mp_context=ctx) as ex:
            for idx_res, res in enumerate(ex.map(_render_single_manifest_task, tasks, chunksize=8), 1):
                if res is not None:
                    rendered_samples.append(res)
                if idx_res % 1000 == 0 or idx_res == len(tasks):
                    print(
                        f"[Step 3] '{split_name}' render progress: {idx_res}/{len(tasks)} "
                        f"(valid={len(rendered_samples)}, {time.time() - t_r0:.1f}s)",
                        flush=True,
                    )
        render_sec = time.time() - t_r0
        print(
            f"[Step 3] Rendered {len(rendered_samples)}/{len(tasks)} valid samples "
            f"for '{split_name}' (@{target_size}px, {supersample}x SS) in {render_sec:.1f}s",
            flush=True,
        )

        agreement_rates: List[float] = []
        flip_agreements: List[float] = []

        if with_teacher and len(rendered_samples) > 0:
            t_t0 = time.time()
            if num_gpus >= 2 and len(rendered_samples) >= 16:
                # Split across available GPUs in parallel
                slices = [rendered_samples[i::num_gpus] for i in range(num_gpus)]
                with cf.ProcessPoolExecutor(max_workers=num_gpus, mp_context=ctx) as g_ex:
                    futs = [
                        g_ex.submit(
                            _teacher_gpu_worker,
                            g_id,
                            slices[g_id],
                            str(illustrators_depth_root),
                            str(teacher_ckpt_path),
                            target_size,
                            sign_mult,
                            teacher_batch_size,
                            (split_name == "val" and g_id == 0),
                        )
                        for g_id in range(num_gpus)
                    ]
                    merged: List[Dict[str, Any]] = []
                    for fut in futs:
                        s_out, ag_out, fl_out = fut.result()
                        merged.extend(s_out)
                        agreement_rates.extend(ag_out)
                        flip_agreements.extend(fl_out)
                    rendered_samples = merged
            else:
                rendered_samples, agreement_rates, flip_agreements = _teacher_gpu_worker(
                    0,
                    rendered_samples,
                    str(illustrators_depth_root),
                    str(teacher_ckpt_path),
                    target_size,
                    sign_mult,
                    teacher_batch_size,
                    (split_name == "val"),
                )
            teacher_sec = time.time() - t_t0
            print(
                f"[Step 3] Cached teacher on '{split_name}' ({len(rendered_samples)} imgs) "
                f"in {teacher_sec:.1f}s ({len(rendered_samples)/max(1e-3, teacher_sec):.1f} img/s) | "
                f"mean SVG agreement={np.mean(agreement_rates) if agreement_rates else 1.0:.4f}",
                flush=True,
            )

        for s_idx, start_i in enumerate(range(0, len(rendered_samples), shard_size)):
            chunk = rendered_samples[start_i : start_i + shard_size]
            shard_file = split_dir / f"shard_{s_idx:04d}.pt"
            torch.save(
                {
                    "split": split_name,
                    "target_size": target_size,
                    "with_teacher": with_teacher,
                    "teacher_metadata": asdict(teacher_meta) if teacher_meta else None,
                    "samples": chunk,
                },
                shard_file,
            )

        summary_stats["splits"][split_name] = {
            "num_samples": len(rendered_samples),
            "mean_edge_coverage_ratio": float(
                np.mean([s["edge_coverage_ratio"] for s in rendered_samples])
            )
            if rendered_samples
            else 0.0,
            "mean_teacher_edge_agreement": float(np.mean(agreement_rates))
            if agreement_rates
            else None,
            "mean_teacher_flip_pearson_r": float(np.mean(flip_agreements))
            if flip_agreements
            else None,
        }

    (output_dir / "shards_summary.json").write_text(
        json.dumps(summary_stats, indent=2), encoding="utf-8"
    )
    return summary_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Full Illustrator's Depth -> ZipDepth Pipeline")
    parser.add_argument(
        "--work_dir",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/run_full",
    )
    parser.add_argument(
        "--filtered_dir",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/filtered",
    )
    parser.add_argument(
        "--corpus_dir",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/corpus_svg",
    )
    parser.add_argument(
        "--illustrators_depth_root",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/illustrators_depth",
    )
    parser.add_argument(
        "--teacher_ckpt",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/illustrators_depth/checkpoints/mmsvg_model/checkpoints/id_model.ckpt",
    )
    parser.add_argument(
        "--student_pretrained",
        type=str,
        default="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/ZipDepth/checkpoints/zipdepth_base_npu.pth",
    )
    parser.add_argument("--max_per_parquet", type=int, default=500)
    parser.add_argument("--num_synthetic", type=int, default=500)
    parser.add_argument("--num_peel_sources", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--cpu_workers", type=int, default=48)
    parser.add_argument(
        "--skip_teacher",
        action="store_true",
        help="Skip 1536x1536 teacher caching and run only teacher-free/from-scratch recipes (100x faster data prep)",
    )
    args = parser.parse_args()

    t_pipeline_start = time.time()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    print("======================================================================", flush=True)
    print("ILLUSTRATOR'S DEPTH -> ZIPDEPTH: FULL ENGINEERING PIPELINE EXECUTION", flush=True)
    print(f"Work Dir : {work_dir}", flush=True)
    print(f"GPUs     : {torch.cuda.device_count()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    print("======================================================================", flush=True)

    # -------------------------------------------------------------------------
    # STEP 1: Mandatory 10-check Automated Verification Suite
    # -------------------------------------------------------------------------
    print("\n>>> [STEP 1/8] Running Mandatory 10-Check Automated Verification Suite...", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestOrderPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    test_res = runner.run(suite)
    if not test_res.wasSuccessful():
        raise RuntimeError("Mandatory automated test suite failed!")
    (work_dir / "step1_unit_tests.json").write_text(
        json.dumps(
            {
                "tests_run": test_res.testsRun,
                "failures": len(test_res.failures),
                "errors": len(test_res.errors),
                "all_10_mandatory_checks_passed": test_res.wasSuccessful(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # STEP 2: Build Data Manifest with Family-Hash Splits + Synthetic + Peeled States
    # -------------------------------------------------------------------------
    manifest_path = work_dir / "data_manifest.jsonl"
    if (work_dir / "data_manifest.stats.json").is_file() and manifest_path.is_file():
        print("\n>>> [STEP 2/8] Reusing existing SVG Data Manifest...", flush=True)
        manifest_stats = json.loads((work_dir / "data_manifest.stats.json").read_text(encoding="utf-8"))
    else:
        print("\n>>> [STEP 2/8] Building SVG Data Manifest (Natural + Curated Benchmark + Synthetic + Peeled)...", flush=True)
        manifest_stats = build_manifest(
            output_manifest=manifest_path,
            filtered_dir=Path(args.filtered_dir),
            corpus_svg_dir=Path(args.corpus_dir),
            max_per_parquet=args.max_per_parquet,
            num_synthetic=args.num_synthetic,
            num_peel_sources=args.num_peel_sources,
            seed=42,
        )

    # -------------------------------------------------------------------------
    # STEP 3: Render 4x Supersampled Labels + Overlap Graphs + Cache Frozen Teacher
    #         (or Zero-Disk Direct-SVG Vello GPU Descriptor when --skip_teacher)
    # -------------------------------------------------------------------------
    with_teacher = not bool(args.skip_teacher)
    shards_384_dir = work_dir / "shards_384"
    if with_teacher:
        print(
            f"\n>>> [STEP 3/8] Rendering 384x384 (4x SS) Shards (with_teacher={with_teacher})...",
            flush=True,
        )
        shards_384_stats = build_shards_multi_gpu(
            manifest_path=manifest_path,
            output_dir=shards_384_dir,
            illustrators_depth_root=Path(args.illustrators_depth_root),
            teacher_ckpt_path=Path(args.teacher_ckpt),
            target_size=384,
            supersample=4,
            variants_per_train_svg=2,
            shard_size=256,
            cpu_workers=args.cpu_workers,
            teacher_batch_size=8,
            with_teacher=with_teacher,
        )
    else:
        print(
            "\n>>> [STEP 3/8] Initializing Zero-Disk Direct-SVG Vello GPU Descriptor (@384x384)...",
            flush=True,
        )
        shards_384_stats = write_zero_disk_descriptor(
            manifest_path=manifest_path,
            output_dir=shards_384_dir,
            target_size=384,
            variants_per_train_svg=2,
        )

    # -------------------------------------------------------------------------
    # STEP 4: Phase A — 32-Example Overfit Verification (>= 98% accuracy check)
    # -------------------------------------------------------------------------
    phase_a_json = work_dir / "phase_a_overfit" / "phase_a_overfit_report.json"
    if phase_a_json.is_file():
        print("\n>>> [STEP 4/8] Reusing completed Phase A Overfit Verification...", flush=True)
        phase_a_report = json.loads(phase_a_json.read_text(encoding="utf-8"))
    else:
        print("\n>>> [STEP 4/8] Running Phase A: 32-Example Overfit Verification...", flush=True)
        phase_a_report = run_phase_a_overfit(
            shards_dir=shards_384_dir,
            output_dir=work_dir / "phase_a_overfit",
            pretrained_ckpt=Path(args.student_pretrained),
            device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
            overfit_samples=32,
            overfit_steps=250,
            batch_size=16,
            lr=3e-4,
        )
    if not phase_a_report["passed_98_threshold"]:
        raise RuntimeError(
            f"Phase A 32-example overfit check did not reach 98%: {phase_a_report['best_eligible_edge_acc']:.4f}"
        )

    # -------------------------------------------------------------------------
    # STEP 5: Phase B — Matched Core Experimental Comparison + From-Scratch Recipe + Ablations
    # -------------------------------------------------------------------------
    phase_b_dir = work_dir / "phase_b_runs"
    phase_b_dir.mkdir(parents=True, exist_ok=True)
    ablation_dir = work_dir / "phase_b_ablations"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    step5_json = work_dir / "step5_phase_b_comparison.json"

    if step5_json.is_file() and (phase_b_dir / "run_a_svg_only" / "best.pt").is_file():
        print("\n>>> [STEP 5 & 5b/8] Reusing completed Phase B & Ablations comparison...", flush=True)
        phase_b_summary = json.loads(step5_json.read_text(encoding="utf-8"))
        runs_results = phase_b_summary["runs"]
    else:
        print(
            "\n>>> [STEP 5/8] Running Phase B: Matched Runs + From-Scratch (2511.17454 + 2607.08771) Recipe...",
            flush=True,
        )
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        ctx = mp.get_context("spawn")

        if with_teacher:
            run_Specs = [
                {"run_name": "run_a_svg_only", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_b_teacher_only", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_c_hybrid_gated", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_d_hybrid_nogate", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_scratch_id_zipdepth", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_pretrained_id_zipdepth", "reinit_head": False, "w_dag_override": 0.0},
            ]
        else:
            run_Specs = [
                {"run_name": "run_a_svg_only", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_scratch_id_zipdepth", "reinit_head": False, "w_dag_override": 0.0},
                {"run_name": "run_pretrained_id_zipdepth", "reinit_head": False, "w_dag_override": 0.0},
            ]

        runs_results = {}
        ab_run = "run_c_hybrid_gated" if with_teacher else "run_a_svg_only"
        ablation_specs = [
            {"label": "ablation_reinit_head", "run_name": ab_run, "reinit_head": True, "w_dag": 0.0},
            {"label": "ablation_dag_loss_005", "run_name": ab_run, "reinit_head": False, "w_dag": 0.05},
        ]
        ablation_results: Dict[str, Any] = {}

        if not with_teacher and num_gpus >= 2:
            print(
                "\n>>> [STEP 5 & 5b/8] Running Zero-Disk Direct-SVG Phase B + Ablations across 2 persistent GH200 workers...",
                flush=True,
            )
            all_jobs = []
            for spec in run_Specs:
                all_jobs.append(
                    {
                        "job_label": spec["run_name"],
                        "is_ablation": False,
                        "run_name": spec["run_name"],
                        "shards_dir": str(shards_384_dir),
                        "output_dir": str(phase_b_dir),
                        "pretrained_ckpt": args.student_pretrained,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "lr": 1e-4,
                        "include_peeled": True,
                        "reinit_head": spec["reinit_head"],
                        "w_dag_override": spec["w_dag_override"],
                        "num_workers": 0,
                        "seed": 42,
                    }
                )
            for sp in ablation_specs:
                all_jobs.append(
                    {
                        "job_label": sp["label"],
                        "is_ablation": True,
                        "run_name": sp["run_name"],
                        "shards_dir": str(shards_384_dir),
                        "output_dir": str(ablation_dir / sp["label"]),
                        "pretrained_ckpt": args.student_pretrained,
                        "epochs": args.epochs,
                        "batch_size": args.batch_size,
                        "lr": 1e-4,
                        "include_peeled": True,
                        "reinit_head": sp["reinit_head"],
                        "w_dag_override": sp["w_dag"],
                        "num_workers": 0,
                        "seed": 42,
                    }
                )
            gpu_queues = [all_jobs[g_id::2] for g_id in range(2)]
            with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
                futs = [
                    ex.submit(_train_worker_batch_on_gpu, g_id, gpu_queues[g_id])
                    for g_id in range(2)
                ]
                for fut in futs:
                    batch_res = fut.result()
                    for r_item in batch_res:
                        lbl = r_item.get("_job_label", r_item["run_name"])
                        if lbl.startswith("ablation_"):
                            ablation_results[lbl] = {
                                k: v for k, v in r_item.items() if not k.startswith("_")
                            }
                        else:
                            runs_results[r_item["run_name"]] = r_item
        else:
            if num_gpus >= 2:
                for pair_start in range(0, len(run_Specs), 2):
                    pair = run_Specs[pair_start : pair_start + 2]
                    with cf.ProcessPoolExecutor(max_workers=len(pair), mp_context=ctx) as ex:
                        futs = []
                        for idx_p, spec in enumerate(pair):
                            futs.append(
                                ex.submit(
                                    _train_worker_on_gpu,
                                    {
                                        "gpu_id": idx_p % num_gpus,
                                        "run_name": spec["run_name"],
                                        "shards_dir": str(shards_384_dir),
                                        "output_dir": str(phase_b_dir),
                                        "pretrained_ckpt": args.student_pretrained,
                                        "epochs": args.epochs,
                                        "batch_size": args.batch_size,
                                        "lr": 1e-4,
                                        "include_peeled": True,
                                        "reinit_head": spec["reinit_head"],
                                        "w_dag_override": spec["w_dag_override"],
                                        "num_workers": 4,
                                        "seed": 42,
                                    },
                                )
                            )
                        for fut in futs:
                            res = fut.result()
                            runs_results[res["run_name"]] = res
            else:
                for spec in run_Specs:
                    res = _train_worker_on_gpu(
                        {
                            "gpu_id": 0,
                            "run_name": spec["run_name"],
                            "shards_dir": str(shards_384_dir),
                            "output_dir": str(phase_b_dir),
                            "pretrained_ckpt": args.student_pretrained,
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "lr": 1e-4,
                            "include_peeled": True,
                            "reinit_head": spec["reinit_head"],
                            "w_dag_override": spec["w_dag_override"],
                            "num_workers": 4,
                            "seed": 42,
                        }
                    )
                    runs_results[res["run_name"]] = res

            print("\n>>> [STEP 5b/8] Running Section 4.3 & Section 6 Ablations (Reinit Head & Longest-Path DAG Loss)...", flush=True)
            if num_gpus >= 2:
                with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
                    futs = [
                        ex.submit(
                            _train_worker_on_gpu,
                            {
                                "gpu_id": i % num_gpus,
                                "run_name": sp["run_name"],
                                "shards_dir": str(shards_384_dir),
                                "output_dir": str(ablation_dir / sp["label"]),
                                "pretrained_ckpt": args.student_pretrained,
                                "epochs": args.epochs,
                                "batch_size": args.batch_size,
                                "lr": 1e-4,
                                "include_peeled": True,
                                "reinit_head": sp["reinit_head"],
                                "w_dag_override": sp["w_dag"],
                                "num_workers": 4,
                                "seed": 42,
                            },
                        )
                        for i, sp in enumerate(ablation_specs)
                    ]
                    for sp, fut in zip(ablation_specs, futs):
                        r_ab = fut.result()
                        ablation_results[sp["label"]] = {k: v for k, v in r_ab.items() if not k.startswith("_")}
            else:
                for sp in ablation_specs:
                    r_ab = _train_worker_on_gpu(
                        {
                            "gpu_id": 0,
                            "run_name": sp["run_name"],
                            "shards_dir": str(shards_384_dir),
                            "output_dir": str(ablation_dir / sp["label"]),
                            "pretrained_ckpt": args.student_pretrained,
                            "epochs": args.epochs,
                            "batch_size": args.batch_size,
                            "lr": 1e-4,
                            "include_peeled": True,
                            "reinit_head": sp["reinit_head"],
                            "w_dag_override": sp["w_dag"],
                            "num_workers": 4,
                            "seed": 42,
                        }
                    )
                    ablation_results[sp["label"]] = {k: v for k, v in r_ab.items() if not k.startswith("_")}

        fam_a = runs_results["run_a_svg_only"]["_test_family_records"]
        fam_scratch = runs_results["run_scratch_id_zipdepth"]["_test_family_records"]
        fam_pretrained_id = runs_results["run_pretrained_id_zipdepth"]["_test_family_records"]

        scratch_vs_a_edges = paired_bootstrap_family_diff(fam_a, fam_scratch, "obs_correct", "obs_total")
        scratch_vs_a_peel = paired_bootstrap_family_diff(fam_a, fam_scratch, "peel_correct", "peel_total")
        pretrained_id_vs_a_edges = paired_bootstrap_family_diff(
            fam_a, fam_pretrained_id, "obs_correct", "obs_total"
        )

        paired_boot: Dict[str, Any] = {
            "scratch_id_zipdepth_minus_run_a_edge_acc": scratch_vs_a_edges,
            "scratch_id_zipdepth_minus_run_a_peel_acc": scratch_vs_a_peel,
            "pretrained_id_zipdepth_minus_run_a_edge_acc": pretrained_id_vs_a_edges,
        }
        if "run_c_hybrid_gated" in runs_results:
            fam_b = runs_results["run_b_teacher_only"]["_test_family_records"]
            fam_c = runs_results["run_c_hybrid_gated"]["_test_family_records"]
            fam_d = runs_results["run_d_hybrid_nogate"]["_test_family_records"]
            paired_boot["run_c_minus_run_a_edge_acc"] = paired_bootstrap_family_diff(
                fam_a, fam_c, "obs_correct", "obs_total"
            )
            paired_boot["run_c_minus_run_a_peel_acc"] = paired_bootstrap_family_diff(
                fam_a, fam_c, "peel_correct", "peel_total"
            )
            paired_boot["run_c_minus_run_d_conflict_gate_gain"] = paired_bootstrap_family_diff(
                fam_d, fam_c, "obs_correct", "obs_total"
            )
            paired_boot["run_c_minus_run_b_svg_supervision_gain"] = paired_bootstrap_family_diff(
                fam_b, fam_c, "obs_correct", "obs_total"
            )

        phase_b_summary = {
            "runs": {
                k: {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
                for k, v in runs_results.items()
            },
            "ablations": ablation_results,
            "paired_bootstrap": paired_boot,
        }
        step5_json.write_text(
            json.dumps(phase_b_summary, indent=2), encoding="utf-8"
        )

    # -------------------------------------------------------------------------
    # STEP 6: Phase C — 512x512 Resolution Check for Tiny-Region Ordering
    # -------------------------------------------------------------------------
    step6_json = work_dir / "step6_phase_c_512_report.json"
    if step6_json.is_file():
        print("\n>>> [STEP 6/8] Reusing completed Phase C 512x512 Resolution Check...", flush=True)
        phase_c_report = json.loads(step6_json.read_text(encoding="utf-8"))
    else:
        print("\n>>> [STEP 6/8] Running Phase C: 512x512 Resolution Check...", flush=True)
        shards_512_dir = work_dir / "shards_512"
        if with_teacher:
            build_dataset_shards(
                manifest_path=manifest_path,
                output_dir=shards_512_dir,
                target_size=512,
                supersample=2,
                variants_per_train_svg=1,
                shard_size=128,
                num_workers=args.cpu_workers,
                with_teacher=False,
                max_records_per_split={"train": 800, "val": 200, "test": 250},
            )
        else:
            write_zero_disk_descriptor(
                manifest_path=manifest_path,
                output_dir=shards_512_dir,
                target_size=512,
                variants_per_train_svg=1,
                max_records_per_split={"train": 800, "val": 200, "test": 250},
            )
        res_512_run = _train_worker_on_gpu(
            {
                "gpu_id": 0,
                "run_name": "run_scratch_id_zipdepth",
                "shards_dir": str(shards_512_dir),
                "output_dir": str(work_dir / "phase_c_512"),
                "pretrained_ckpt": args.student_pretrained,
                "epochs": 8,
                "batch_size": 16,
                "lr": 1e-4,
                "include_peeled": False,
                "reinit_head": False,
                "w_dag_override": 0.0,
                "num_workers": 0 if not with_teacher else 4,
                "seed": 42,
            }
        )
        phase_c_report = {
            "res_384_tiny_edge_acc": runs_results["run_scratch_id_zipdepth"]["test_metrics"]["tiny_edge_acc"],
            "res_384_overall_edge_acc": runs_results["run_scratch_id_zipdepth"]["test_metrics"]["eligible_edge_acc"],
            "res_512_tiny_edge_acc": res_512_run["test_metrics"]["tiny_edge_acc"],
            "res_512_overall_edge_acc": res_512_run["test_metrics"]["eligible_edge_acc"],
            "res_512_test_metrics": {k: v for k, v in res_512_run["test_metrics"].items() if not k.startswith("_")},
        }
        step6_json.write_text(
            json.dumps(phase_c_report, indent=2), encoding="utf-8"
        )

    # -------------------------------------------------------------------------
    # STEP 7: Phase D & Section 10 — Constrained Completion Interface Verification
    # -------------------------------------------------------------------------
    step7_json = work_dir / "step7_completion_interface_report.json"
    device0 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if step7_json.is_file():
        print("\n>>> [STEP 7/8] Reusing completed Constrained Completion Interface Verification...", flush=True)
        completion_report = json.loads(step7_json.read_text(encoding="utf-8"))
    else:
        print("\n>>> [STEP 7/8] Verifying Downstream Region Pooling & Constrained Completion Interface...", flush=True)
        test_ds_384 = SVGOrderDataset(shards_384_dir, split="test", augment=False)
        best_ref_ckpt = (
            phase_b_dir / "run_c_hybrid_gated" / "best.pt"
            if (phase_b_dir / "run_c_hybrid_gated" / "best.pt").is_file()
            else phase_b_dir / "run_scratch_id_zipdepth" / "best.pt"
        )
        student_c = ZipDepthOrderStudent(upsample_unfold=False).to(device0)
        student_c.load_state_dict(
            torch.load(best_ref_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        )
        student_c.eval()

        completion_checks = 0
        visible_pixels_preserved_100pct = 0
        for idx_s in range(min(50, len(test_ds_384))):
            raw_item = test_ds_384.samples[idx_s]
            rgb_np = raw_item["rgb"].numpy()
            valid_mask, _, full_masks, visible_masks = unpack_sample_masks(raw_item)
            score_src, lb_tf = student_c.predict_in_source_coords(rgb_np, target_size=384, device=device0)
            summaries, ranked = pool_scores_for_regions(score_src, visible_masks, valid_mask=valid_mask)
            for s in summaries:
                if s.has_valid_support and len(s.predicted_occluders) > 0:
                    pkt = build_completion_packet(s.region_id, visible_masks, summaries)
                    orig_mask = pkt.visible_mask.astype(np.float32)
                    pred_full = full_masks[s.region_id].astype(np.float32)
                    out_mask = apply_completion_constraint(
                        original=orig_mask,
                        prediction=pred_full,
                        editable_mask=pkt.editable_mask,
                        visible_mask=pkt.visible_mask,
                    )
                    completion_checks += 1
                    if np.array_equal(out_mask[pkt.visible_mask], orig_mask[pkt.visible_mask]):
                        visible_pixels_preserved_100pct += 1
                    break

        completion_report = {
            "num_test_scenes_checked": completion_checks,
            "visible_pixels_preserved_count": visible_pixels_preserved_100pct,
            "visible_pixels_preservation_rate": float(
                visible_pixels_preserved_100pct / max(1, completion_checks)
            ),
        }
        step7_json.write_text(
            json.dumps(completion_report, indent=2), encoding="utf-8"
        )

    # -------------------------------------------------------------------------
    # STEP 8: Phase E — Branch Fusion, <0.2 pp Parity Verification & Device Benchmark
    # -------------------------------------------------------------------------
    print("\n>>> [STEP 8/8] Running Phase E: Branch Fusion, Export Parity (<0.2 pp), & Device Benchmark...", flush=True)
    export_a_report = export_and_verify_student(
        checkpoint_path=phase_b_dir / "run_a_svg_only" / "best.pt",
        output_dir=work_dir / "exported_run_a_teacher_free",
        shards_dir=shards_384_dir,
        split="test",
        target_size=384,
        device=device0,
    )
    export_scratch_report = export_and_verify_student(
        checkpoint_path=phase_b_dir / "run_scratch_id_zipdepth" / "best.pt",
        output_dir=work_dir / "exported_run_scratch_id_zipdepth",
        shards_dir=shards_384_dir,
        split="test",
        target_size=384,
        device=device0,
    )
    export_pretrained_id_report = export_and_verify_student(
        checkpoint_path=phase_b_dir / "run_pretrained_id_zipdepth" / "best.pt",
        output_dir=work_dir / "exported_run_pretrained_id_zipdepth",
        shards_dir=shards_384_dir,
        split="test",
        target_size=384,
        device=device0,
    )
    export_reinit_head_report = None
    reinit_best = ablation_dir / "ablation_reinit_head" / "run_a_svg_only" / "best.pt"
    if reinit_best.is_file():
        export_reinit_head_report = export_and_verify_student(
            checkpoint_path=reinit_best,
            output_dir=work_dir / "exported_ablation_reinit_head_best",
            shards_dir=shards_384_dir,
            split="test",
            target_size=384,
            device=device0,
        )
    export_c_report = None
    if (phase_b_dir / "run_c_hybrid_gated" / "best.pt").is_file():
        export_c_report = export_and_verify_student(
            checkpoint_path=phase_b_dir / "run_c_hybrid_gated" / "best.pt",
            output_dir=work_dir / "exported_run_c_hybrid_distilled",
            shards_dir=shards_384_dir,
            split="test",
            target_size=384,
            device=device0,
        )
    bench_report = run_full_benchmark(
        output_json=work_dir / "step8_device_benchmark.json",
        device_str="cuda:0" if torch.cuda.is_available() else "cpu",
        bench_iters=100,
    )

    # Also measure 1536x1536 Teacher single-image latency & peak memory for direct comparison
    if torch.cuda.is_available() and with_teacher:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device0)
        teacher_b = FrozenIllustratorsDepthTeacher(
            illustrators_depth_root=Path(args.illustrators_depth_root),
            checkpoint_path=Path(args.teacher_ckpt),
            device=device0,
            use_bf16=True,
        )
        t_params = sum(p.numel() for p in teacher_b.parameters())
        x_t = torch.rand(1, 3, 384, 384, device=device0)
        for _ in range(3):
            _ = teacher_b.forward_raw(x_t, (384, 384))
        torch.cuda.synchronize(device0)
        t_lats = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = teacher_b.forward_raw(x_t, (384, 384))
            torch.cuda.synchronize(device0)
            t_lats.append((time.perf_counter() - t0) * 1000.0)
        t_peak_mb = float(torch.cuda.max_memory_allocated(device0)) / (1024.0 * 1024.0)
        bench_report["teacher_1536_bf16"] = {
            "num_parameters": t_params,
            "mean_ms": float(np.mean(t_lats)),
            "p50_ms": float(np.median(t_lats)),
            "peak_memory_mb": round(t_peak_mb, 2),
        }
        (work_dir / "step8_device_benchmark.json").write_text(
            json.dumps(bench_report, indent=2), encoding="utf-8"
        )

    total_pipeline_sec = time.time() - t_pipeline_start
    master_summary = {
        "total_pipeline_wall_sec": total_pipeline_sec,
        "manifest_stats": manifest_stats,
        "shards_384_stats": shards_384_stats,
        "phase_a_overfit": {k: v for k, v in phase_a_report.items() if k != "history"},
        "phase_b_summary": phase_b_summary,
        "phase_c_512": phase_c_report,
        "completion_interface": completion_report,
        "export_run_a_teacher_free": export_a_report,
        "export_ablation_reinit_head_best": export_reinit_head_report,
        "export_run_scratch_id_zipdepth": export_scratch_report,
        "export_run_pretrained_id_zipdepth": export_pretrained_id_report,
        "export_run_c_hybrid_distilled": export_c_report,
        "device_benchmark": bench_report,
    }
    (work_dir / "master_handoff_report.json").write_text(
        json.dumps(master_summary, indent=2), encoding="utf-8"
    )
    print("\n======================================================================", flush=True)
    print(f"ALL 8 PIPELINE STEPS COMPLETED SUCCESSFULLY IN {total_pipeline_sec:.1f}s!", flush=True)
    print(f"Master Report: {work_dir / 'master_handoff_report.json'}", flush=True)
    print("======================================================================", flush=True)


if __name__ == "__main__":
    main()
