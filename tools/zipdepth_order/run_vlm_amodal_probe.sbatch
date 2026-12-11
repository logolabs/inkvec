#!/bin/bash
# Zero-shot + 2-step agentic VLM probe for amodal SVG shape completion.
# Billing: 1 GPU = 1 unit (72 cores, 100 GB); 4 GPUs = 4 units (1 full GH200 node). Do NOT add -N 1.
#   Qwen3.8-27B-FP8 (1 GPU):
#     sbatch --gpus=1 --cpus-per-task=72 --mem=100G -t 00:35:00 -J vlm_amodal_27b \
#       --export=ALL,CODEDIR=...,MODEL=...,TAG=qwen27b,TP=1,EAGER=0,THINKING=both run_vlm_amodal_probe.sbatch
#   Qwen3.8-Flash-Next-FP8 (4 GPUs, 1 node, eager to skip 20m MoE compile):
#     sbatch --gpus=4 --cpus-per-task=288 --mem=380G -t 00:25:00 -J vlm_amodal_fn \
#       --export=ALL,CODEDIR=...,MODEL=...,TAG=flashnext,TP=4,EAGER=1,THINKING=both,GPU_MEM_UTIL=0.88 run_vlm_amodal_probe.sbatch
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:35:00
#SBATCH -J vlm_amodal
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
vllm_env

cd "${CODEDIR:?Set CODEDIR}"
export PYTHONPATH="$SHARED/jobs:$PWD:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$SHARED/vllm_cache"
# Never set expandable_segments for vLLM on GH200 (see env_flashnext.sh)
unset PYTORCH_CUDA_ALLOC_CONF || true
# Avoid thread spin contention inside vLLM serving
export OMP_NUM_THREADS=4

OUT="$WORK/run_full/vlm_amodal_probe/${TAG:-run}-${SLURM_JOB_ID}"
mkdir -p "$OUT"

echo "=== vlm_amodal_probe TAG=${TAG:-run} TP=${TP:-1} EAGER=${EAGER:-0} THINK=${THINKING:-both} host=$(hostname) $(date +%T) ==="
python -m py_compile vlm_amodal_probe.py
python vlm_amodal_probe.py selftest

EAGER_FLAG=""
if [ "${EAGER:-0}" = "1" ]; then
  EAGER_FLAG="--eager"
fi

perun -c "$SHARED/.perun.ini" monitor --format text \
  --app_name "vlm_amodal_${TAG:-run}_${SLURM_JOB_ID}" \
  --data_out "$SHARED/energy" \
  "$SHARED/jobs/perun_exec.py" python -u vlm_amodal_probe.py run \
    --model "${MODEL:?Set MODEL}" \
    --queries-dir "$WORK/run_full/pixel_pair/amodal-queries" \
    --letters "$CODEDIR/vlm_letters20.npz" \
    --out "$OUT" \
    --tp "${TP:-1}" \
    $EAGER_FLAG \
    --thinking "${THINKING:-both}" \
    --agentic-steps "${AGENTIC_STEPS:-2}" \
    --per-bucket "${PER_BUCKET:-15}" \
    --max-model-len "${MAX_MODEL_LEN:-8192}" \
    --max-num-seqs "${MAX_NUM_SEQS:-64}" \
    --gpu-mem-util "${GPU_MEM_UTIL:-0.85}"

echo "=== done $(date +%T) ==="
ls -lh "$OUT"
