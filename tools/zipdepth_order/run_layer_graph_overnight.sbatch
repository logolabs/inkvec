#!/bin/bash
# Overnight pilot of the InkVec layer graph model on real SVGs: one GPU, at most 19.5 GPU-hours.
# Billing on this partition is max(GPUs, cores/72, GB/102.6), so 1 GPU with 72 cores and 100 GB
# is ONE unit. Do not add --nodes: an earlier graph job was billed a whole four-GPU node.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 72
#SBATCH --mem 100G
#SBATCH -t 19:30:00
#SBATCH -J inkvec_graph_overnight
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
# shapely and lxml for aarch64 live in pylibs; svgelements (pure Python) is staged with the code.
export PYTHONPATH="$SHARED/svg_depth/pylibs_aarch64:$PWD/vendor:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=online

FILTERED=$SHARED/svg_depth/filtered
PER_PARQUET=${PER_PARQUET:-60000}      # rows read from each parquet file
TRAIN_HOURS=${TRAIN_HOURS:-18}         # the trainer stops itself after this
RUN_DIR="$SHARED/svg_depth/zipdepth_order/run_full/layer_graph/$SLURM_JOB_ID"
# The cache is tens of GB and rebuilt in minutes: node-local disk, not the project quota.
CACHE="/tmp/$USER/layer-graph-$SLURM_JOB_ID"
export WANDB_DIR="$SHARED/wandb/layer-graph-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR" "$WANDB_DIR" "/tmp/$USER"
trap 'rm -rf "$CACHE"' EXIT

monitored() {
  local label="$1"
  shift
  perun -c "$SHARED/.perun.ini" monitor --format text \
    --app_name "inkvec_layer_graph_${label}_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
    "$SHARED/jobs/perun_exec.py" "$@"
}

monitored data python -u prepare_layer_graphs.py "$CACHE" \
  --parquet "$FILTERED/svg-icons.kept.parquet" "$FILTERED/svg-emoji.kept.parquet" \
            "$FILTERED/svg-stack.kept.parquet" \
  --max-per-parquet "$PER_PARQUET" --workers 64 --batch-size 32 --val-percent 2 --vary \
  --exclude heldout_bench_fingerprints.json
cp "$CACHE/manifest.json" "$RUN_DIR/cache-manifest.json"
du -sh "$CACHE"

monitored train python -u train_layer_graph.py "$CACHE" "$RUN_DIR" \
  --preset medium --epochs 100000 --steps 2000 --val-batches 80 --max-hours "$TRAIN_HOURS" \
  --no-compile --lr 0.0002 --warmup-steps 500 --grad-clip 1 --refined-heads \
  --touching-weight 2 --noise 1 --progress-every 100 --wandb "$@"
