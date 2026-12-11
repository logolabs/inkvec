#!/bin/bash
# Speed of each perf_kit.pixel switch on a DA3 training step, plus the module's unit tests.
# One GPU, at most 0.6 GPU-h. Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:36:00
#SBATCH -J pixel_perf
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
EXT=$SHARED/svg_depth/external
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?}"
# PERF_KIT: a staged copy of the perf_kit repository that has perf_kit/pixel.py (the release copy is not touched)
export PYTHONPATH="${PERF_KIT:?}:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
OUT=$WORK/run_full/pixel_pair/perf-$SLURM_JOB_ID
mkdir -p "$OUT"
echo "=== tests $(date +%T)"
(cd "$PERF_KIT" && python -m pytest -q tests/test_pixel.py -p no:cacheprovider 2>&1 | tail -25)
echo "=== da3 variants $(date +%T)"
python -u profile_pixel_model.py "$OUT/perf_da3_variants.json" \
  --da3_source "$EXT/Depth-Anything-3" --da3_weights "$EXT/da3mono_large_f465978e" \
  --batch 32 64 --variants ${VARIANTS:-base cl bf16 cl+bf16 cl+bf16+flat} 2>&1 | grep -v "Warning\|warn(\|INFO \]\|profiler_st"
echo "=== done $(date +%T)"
rm -rf "$TORCHINDUCTOR_CACHE_DIR"
