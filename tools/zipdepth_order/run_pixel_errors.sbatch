#!/bin/bash
# Which overlap pairs do the fine-tuned pixel models get wrong, plus the top and bottom picks.
# Scoring only, no training. One GPU, at most 0.5 GPU-h.
# Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:30:00
#SBATCH -J pixel_errors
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
OUT=$WORK/run_full/pixel_pair/errors-$SLURM_JOB_ID
mkdir -p "$OUT"
DAV2=$EXT/depth_anything_v2_small_5426e4f
DA3=(--da3_source "$EXT/Depth-Anything-3" --da3_weights "$EXT/da3mono_large_f465978e")
SMALL_RUN=$WORK/run_full/dav2_peel/5296093
DA3_RUN=$WORK/run_full/pixel_pair/da3-5336840
SHARDS=$SMALL_RUN/shards
quiet() { grep -v "Warning\|warn(\|INFO \]"; }

step() { echo "=== $1 $(date +%T)"; }
step "wrong pairs: small"
python -u pixel_order_errors.py dump "$OUT/pairs_small.npz" --dav2 "$DAV2" \
  --checkpoint "$SMALL_RUN/best.pt" --shards_dir "$SHARDS" 2>&1 | quiet
step "wrong pairs: da3 best"
python -u pixel_order_errors.py dump "$OUT/pairs_da3_best.npz" "${DA3[@]}" \
  --checkpoint "$DA3_RUN/best.pt" --shards_dir "$SHARDS" 2>&1 | quiet
step "wrong pairs: da3 last"
python -u pixel_order_errors.py dump "$OUT/pairs_da3_last.npz" "${DA3[@]}" \
  --checkpoint "$DA3_RUN/last.pt" --shards_dir "$SHARDS" 2>&1 | quiet
step report
python -u pixel_order_errors.py report "$OUT/order_errors.json" \
  small="$OUT/pairs_small.npz" da3_best="$OUT/pairs_da3_best.npz" da3_last="$OUT/pairs_da3_last.npz"
step "picks: da3 last"
python -u eval_pixel_checkpoint.py "$OUT/eval_da3_last.json" "${DA3[@]}" --no_grouping \
  --checkpoint "$DA3_RUN/last.pt" --shards_dir "$SHARDS" 2>&1 | quiet
step "picks: da3 best"
python -u eval_pixel_checkpoint.py "$OUT/eval_da3_best.json" "${DA3[@]}" --no_grouping \
  --checkpoint "$DA3_RUN/best.pt" --shards_dir "$SHARDS" 2>&1 | quiet
step "picks and grouping: small"
python -u eval_pixel_checkpoint.py "$OUT/eval_small.json" --dav2 "$DAV2" \
  --checkpoint "$SMALL_RUN/best.pt" --shards_dir "$SHARDS" 2>&1 | quiet
step done
