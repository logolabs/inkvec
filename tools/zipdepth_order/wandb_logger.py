#!/usr/bin/env python3
"""
Unified SLURM + Weights & Biases (`wandb`) + JSONL Logger (`wandb_logger.py`)
=============================================================================
Follows the Arrhenius HPC logging convention from:
  - `/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/jobs/train_text_lora.py`
  - `/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/perf_kit_rel/repo/perf_kit/train.py`

Features:
1. Captures all SLURM environment metadata (`SLURM_JOB_ID`, `SLURM_NODELIST`, etc.)
   and hardware telemetry (`torch.cuda.get_device_name`, GPU count).
2. Writes structured JSONL events (`event="config"`, `"train"`, `"val"`, `"profile"`,
   `"waterfall"`, `"summary"`) to `<run_dir>/log.jsonl`.
3. Initializes Weights & Biases (`wandb.init`) in `$PROJ/shared/wandb` (with automatic
   online -> offline fallback so compute jobs never fail if outbound HTTPS hiccups).
4. Defines `trainer/step` and `trainer/epoch` step metrics and logs all throughput,
   MFU, loss, and accuracy metrics to W&B in real time.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

DEFAULT_ARRHENIUS_WANDB_DIR = "/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/wandb"


def get_slurm_metadata() -> Dict[str, Any]:
    """Collect SLURM job and node environment variables for reproducibility."""
    keys = [
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_NODELIST",
        "SLURM_NNODES",
        "SLURM_GPUS_ON_NODE",
        "SLURM_CPUS_PER_TASK",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_ACCOUNT",
        "SLURM_SUBMIT_DIR",
    ]
    meta: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    for k in keys:
        val = os.environ.get(k)
        if val is not None:
            meta[k.lower()] = val
    if torch.cuda.is_available():
        meta["cuda_device_count"] = torch.cuda.device_count()
        meta["cuda_device_name"] = torch.cuda.get_device_name(0)
        meta["torch_version"] = torch.__version__
    return meta


class ExperimentLogger:
    """
    Dual JSONL + Weights & Biases logger with SLURM metadata tracking.
    """

    def __init__(
        self,
        run_name: str,
        output_dir: Path,
        config: Optional[Dict[str, Any]] = None,
        project: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[List[str]] = None,
        enable_wandb: bool = True,
    ) -> None:
        self.run_name = run_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.output_dir / "log.jsonl"
        self.slurm_meta = get_slurm_metadata()
        self.t0 = time.time()
        self._wandb_run = None

        full_config: Dict[str, Any] = {
            "run_name": run_name,
            "output_dir": str(self.output_dir),
            "slurm": self.slurm_meta,
        }
        if config:
            full_config.update(config)

        # Write initial config event to log.jsonl
        self.log_jsonl("config", full_config)

        if enable_wandb and os.environ.get("WANDB_MODE", "") != "disabled":
            self._init_wandb(
                run_name=run_name,
                full_config=full_config,
                project=project,
                group=group,
                tags=tags,
            )

    def _init_wandb(
        self,
        run_name: str,
        full_config: Dict[str, Any],
        project: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> None:
        try:
            import wandb

            proj = project or os.environ.get("WANDB_PROJECT", "svg-zipdepth-order")
            entity = os.environ.get("WANDB_ENTITY") or None
            wandb_dir = os.environ.get("WANDB_DIR")
            if not wandb_dir:
                if os.path.isdir("/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared"):
                    wandb_dir = DEFAULT_ARRHENIUS_WANDB_DIR
                else:
                    wandb_dir = str(self.output_dir / "wandb")
            Path(wandb_dir).mkdir(parents=True, exist_ok=True)

            # Prefer online if .netrc or WANDB_API_KEY exists and user didn't force offline
            mode = os.environ.get("WANDB_MODE", "")
            if not mode:
                has_netrc = Path.home().joinpath(".netrc").is_file()
                has_key = bool(os.environ.get("WANDB_API_KEY"))
                mode = "online" if (has_netrc or has_key) else "offline"

            slurm_id = self.slurm_meta.get("slurm_job_id")
            display_name = f"{run_name}_j{slurm_id}" if slurm_id else run_name

            try:
                self._wandb_run = wandb.init(
                    project=proj,
                    entity=entity,
                    name=display_name,
                    group=group or os.environ.get("WANDB_RUN_GROUP", "gh200_zipdepth_order"),
                    tags=tags or ["gh200", "zipdepth_order", "vello_cuda", "perf_kit"],
                    dir=wandb_dir,
                    config=full_config,
                    mode=mode,
                    reinit=True,
                )
            except Exception as e_online:
                if mode != "offline":
                    print(
                        f"[wandb] Online init failed ({e_online}); falling back to WANDB_MODE=offline in {wandb_dir}",
                        flush=True,
                    )
                    self._wandb_run = wandb.init(
                        project=proj,
                        entity=entity,
                        name=display_name,
                        group=group or "gh200_zipdepth_order",
                        tags=tags or ["gh200", "zipdepth_order", "vello_cuda", "perf_kit"],
                        dir=wandb_dir,
                        config=full_config,
                        mode="offline",
                        reinit=True,
                    )
                else:
                    raise

            if self._wandb_run is not None:
                wandb.define_metric("trainer/step")
                wandb.define_metric("trainer/epoch")
                wandb.define_metric("*", step_metric="trainer/step")
                print(
                    f"[wandb] Active run: name={display_name} project={proj} mode={self._wandb_run.settings.mode} "
                    f"dir={self._wandb_run.dir}",
                    flush=True,
                )
        except Exception as e:
            print(f"[wandb] Warning: W&B logging unavailable ({e}); continuing with JSONL + SLURM stdout.", flush=True)
            self._wandb_run = None

    def log_jsonl(self, event: str, payload: Dict[str, Any]) -> None:
        rec = {
            "event": event,
            "wall_s": round(time.time() - self.t0, 3),
            "slurm_job_id": self.slurm_meta.get("slurm_job_id"),
            **payload,
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def log_metrics(
        self,
        metrics: Dict[str, Any],
        step: int,
        epoch: Optional[int] = None,
        event: str = "train",
        prefix: str = "",
        image_path: Optional[Path] = None,
    ) -> None:
        payload = {"step": step, "epoch": epoch, **metrics}
        if image_path is not None:
            payload["validation_preview"] = str(image_path)
        self.log_jsonl(event, payload)
        if self._wandb_run is not None:
            try:
                import wandb

                wb_dict: Dict[str, Any] = {"trainer/step": int(step)}
                if epoch is not None:
                    wb_dict["trainer/epoch"] = int(epoch)
                for k, v in metrics.items():
                    if isinstance(v, (int, float, bool)) and v is not None:
                        key_name = f"{prefix}/{k}" if prefix else k
                        wb_dict[key_name] = v
                if image_path is not None:
                    wb_dict["validation/preview"] = wandb.Image(str(image_path))
                self._wandb_run.log(wb_dict)
            except Exception as e:
                print(f"[wandb] log warning: {e}", flush=True)

    def finish(self, summary: Optional[Dict[str, Any]] = None) -> None:
        if summary:
            self.log_jsonl("summary", summary)
        if self._wandb_run is not None:
            try:
                import wandb

                if summary:
                    for k, v in summary.items():
                        if isinstance(v, (int, float, str, bool)):
                            self._wandb_run.summary[k] = v
                        elif isinstance(v, dict):
                            for sk, sv in v.items():
                                if isinstance(sv, (int, float, str, bool)):
                                    self._wandb_run.summary[f"{k}/{sk}"] = sv
                wandb.finish()
            except Exception as e:
                print(f"[wandb] finish warning: {e}", flush=True)
            finally:
                self._wandb_run = None
