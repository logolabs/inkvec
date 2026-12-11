#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 36
#SBATCH --mem 100G
#SBATCH -t 00:15:00
#SBATCH -J zd_eval_adobe
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail

PROJ=/nobackup/proj/disk/ehpc-aif-2026pg01-907
WORKDIR=$PROJ/shared/svg_depth/zipdepth_order
CODEDIR=${ZIPDEPTH_CODEDIR:-$WORKDIR/code/zipdepth_order}
mkdir -p "$WORKDIR/logs" "$WORKDIR/run_full"

source "$PROJ/shared/jobs/train_env.sh"

export WANDB_PROJECT=svg-zipdepth-order
export WANDB_DIR="$PROJ/shared/wandb/zipdepth-eval-$SLURM_JOB_ID"
export WANDB_MODE=online
mkdir -p "$WANDB_DIR"

export PYTHONPATH="$PROJ/shared/perf_kit_rel/repo:$PROJ/shared/svg_depth/pylibs_aarch64:$CODEDIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$CODEDIR"
RUN_DIR="$WORKDIR/run_full/adobe_comparison/$SLURM_JOB_ID"
mkdir -p "$RUN_DIR" "$PROJ/shared/energy"
test -s "$WORKDIR/run_full/overnight_10ep_full_corpus/5263626/best.pt"
test -s "$WORKDIR/run_full/shards_384/zero_disk_vello.json"

perun -c "$PROJ/shared/.perun.ini" monitor --format text \
  --app_name "zipdepth_adobe_eval_$SLURM_JOB_ID" --data_out "$PROJ/shared/energy" \
  "$PROJ/shared/jobs/perun_exec.py" python -u eval_adobe_vs_student.py \
  --shards_dir "$WORKDIR/run_full/shards_384" \
  --adobe_root "$PROJ/shared/svg_depth/external/illustrators_depth" \
  --adobe_ckpt "$PROJ/shared/svg_depth/external/illustrators_depth/checkpoints/mmsvg_model/checkpoints/id_model.ckpt" \
  --student_ckpts \
    "zipdepth_full_10ep=$WORKDIR/run_full/overnight_10ep_full_corpus/5263626/best.pt" \
    "student_baseline_b64=$WORKDIR/run_full/phase_b_ablations/ablation_reinit_head/run_a_svg_only/best.pt" \
  --output_json "$RUN_DIR/report.json"

for offline_run in "$WANDB_DIR"/wandb/offline-run-*; do
  [[ -d "$offline_run" ]] || continue
  wandb sync "$offline_run" || true
done
