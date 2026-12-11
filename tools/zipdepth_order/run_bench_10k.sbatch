#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 2
#SBATCH --cpus-per-task 72
#SBATCH --mem 200G
#SBATCH -t 00:45:00
#SBATCH -J zd_bench_10k
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail

PROJ=/nobackup/proj/disk/ehpc-aif-2026pg01-907
WORKDIR=$PROJ/shared/svg_depth/zipdepth_order
CODEDIR=$WORKDIR/code/zipdepth_order
mkdir -p "$WORKDIR/logs" "$WORKDIR/run_full"

source "$PROJ/shared/jobs/train_env.sh"

export WANDB_PROJECT=svg-zipdepth-order
export WANDB_DIR="$PROJ/shared/wandb"
export WANDB_MODE=online
mkdir -p "$WANDB_DIR"

export PYTHONPATH="$PROJ/shared/perf_kit_rel/repo:$PROJ/shared/svg_depth/pylibs_aarch64:$CODEDIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"

cd "$CODEDIR"
chmod +x *.py

echo "========================================================================"
echo "Job ID: ${SLURM_JOB_ID} | Node: $(hostname) | Date: $(date -Is)"
echo "WANDB_PROJECT=${WANDB_PROJECT} | WANDB_DIR=${WANDB_DIR} | WANDB_MODE=${WANDB_MODE}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "========================================================================"

perun monitor --app_name "zipdepth_bench_10k_$SLURM_JOB_ID" benchmark_10k_throughput.py

# Sync any offline W&B runs if fallback occurred
wandb sync --include-offline "$WANDB_DIR"/offline-run-* 2>/dev/null || true
