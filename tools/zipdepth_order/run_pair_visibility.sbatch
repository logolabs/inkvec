#!/bin/bash
# Is the order of each scored pair visible in the picture, plus a blind contact sheet.
# No model is run. One GPU (the pictures are rendered on it), at most 0.25 GPU-h.
# Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:15:00
#SBATCH -J pair_visibility
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
EXT=$SHARED/svg_depth/external
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
DAV2=$EXT/depth_anything_v2_small_5426e4f
DA3=(--da3_source "$EXT/Depth-Anything-3" --da3_weights "$EXT/da3mono_large_f465978e")
SMALL_RUN=$WORK/run_full/dav2_peel/5296093
DA3_RUN=$WORK/run_full/pixel_pair/da3-5336840
SHARDS=$SMALL_RUN/shards
quiet() { grep -v "Warning\|warn(\|INFO \]"; }

OUT=$WORK/run_full/pixel_pair/visibility-$SLURM_JOB_ID
mkdir -p "$OUT"
E=$WORK/run_full/pixel_pair/errors-5358980
python -u pixel_pair_visibility.py "$OUT" --shards_dir "$SHARDS" \
  small="$E/pairs_small.npz" da3_best="$E/pairs_da3_best.npz" da3_last="$E/pairs_da3_last.npz" 2>&1 | quiet
echo "=== done $(date +%T)"; ls -la "$OUT"
