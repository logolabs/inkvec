#!/bin/bash
# Answers of the flow-matching outline model (outline_flow_predict.py) for real queries.
# One GPU, a few minutes. Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#   sbatch --export=ALL,ZIPDEPTH_CODEDIR=...,CHECKPOINT=...,LIKE=<answers.npz of the one-pass model>,QUERIES=<queries.npz> run_outline_flow_predict.sbatch
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:10:00
#SBATCH -J outline_flow_predict
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$HOME/inkvec_radio_full_20261116/code/vendor:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=$WORK/run_full/pixel_pair/outline_flow-answers-$SLURM_JOB_ID
mkdir -p "$OUT"
python -u outline_flow_predict.py "${CHECKPOINT:?}" "${QUERIES:?}" "${LIKE:?}" "$OUT/flow_answers" --samples "${SAMPLES:-8}" --steps "${STEPS:-8}" ${EXPORT:+--export "$EXPORT"} ${DATA:+--data_dir "$DATA"}
echo "=== done $(date +%T)"; ls -la "$OUT"
