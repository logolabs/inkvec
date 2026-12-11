#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 36
#SBATCH --mem 100G
#SBATCH -t 00:45:00
#SBATCH -J zd_top_peel
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORKDIR=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export WANDB_MODE=online
export WANDB_PROJECT=svg-zipdepth-order
export WANDB_DIR="$SHARED/wandb/zipdepth-top-peel-$SLURM_JOB_ID"
mkdir -p "$WANDB_DIR"

perun -c "$SHARED/.perun.ini" monitor --format text \
  --app_name "zipdepth_top_peel_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
  "$SHARED/jobs/perun_exec.py" python -u train_top_peel.py \
  --manifest "$WORKDIR/run_full/data_manifest.jsonl" \
  --checkpoint "$WORKDIR/run_full/overnight_10ep_full_corpus/5263626/best.pt" \
  --output "$WORKDIR/run_full/top_peel/$SLURM_JOB_ID" \
  --contrast-weight "${ZIPDEPTH_CONTRAST_WEIGHT:-0}"

for offline_run in "$WANDB_DIR"/wandb/offline-run-*; do
  [[ -d "$offline_run" ]] || continue
  wandb sync "$offline_run" || true
done
