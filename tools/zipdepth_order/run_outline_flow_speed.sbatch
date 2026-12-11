#!/bin/bash
# Train the masked-view outline model (train_outline1d.py) for MINUTES of wall clock.
# One GPU. Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
# Submit with a time limit of MINUTES plus about 15 minutes (building the outlines, the scores):
#   sbatch -t 04:20:00 --export=ALL,MINUTES=240,ZIPDEPTH_CODEDIR=... run_outline1d.sbatch
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:20:00
#SBATCH -J outline_flow_speed
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
# svgelements is not in the environment: the copy staged with the layer-graph code is used.
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$HOME/inkvec_radio_full_20261116/code/vendor:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR"' EXIT
OUT=$WORK/run_full/pixel_pair/outlineflow-speed-$SLURM_JOB_ID
D=/tmp/outline_speed_${SLURM_JOB_ID}
common=(--manifest "$WORK/run_full/data_manifest.jsonl" --corpus "$SHARED/svg_depth/filtered" --per_source 3000
        --minutes 30 --speed_only 300 --data_dir "$D")
run() { echo "=== $* $(date +%T)"; python -u train_outline_flow.py "$OUT/x" "${common[@]}" "$@" 2>&1 | grep --line-buffered "SPEED\|MODEL\|rror\|Killed"; }
run --reuse 1 --batch 2048
run --reuse 4 --batch 2048
run --reuse 4 --batch 2048 --half_norm
run --reuse 4 --batch 4096 --half_norm
run --reuse 8 --batch 4096 --half_norm
echo "=== done $(date +%T)"; rm -rf "$OUT" "$D"
