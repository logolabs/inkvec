#!/bin/bash
# Score the two label arms (CONTROL_DIR, CLEAN_DIR) and the checkpoint they started from, on the
# validation and the test split: wrong pairs, pair visibility classes, cost of top and bottom picks.
# Scoring only. One GPU, at most 0.42 GPU-h.
# Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:25:00
#SBATCH -J labels_compare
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

OUT=$WORK/run_full/pixel_pair/labelscompare-$SLURM_JOB_ID
mkdir -p "$OUT"
declare -A CKPT=([start]="$SMALL_RUN/best.pt" [control]="${CONTROL_DIR:?}/last.pt" [clean]="${CLEAN_DIR:?}/last.pt")
for split in val test; do
  for name in start control clean; do
    echo "=== $split $name $(date +%T)"
    python -u pixel_order_errors.py dump "$OUT/pairs_${split}_$name.npz" --dav2 "$DAV2"       --checkpoint "${CKPT[$name]}" --shards_dir "$SHARDS" --split $split 2>&1 | quiet | grep -v "Loading weights"
    python -u pixel_pick_harm.py "$OUT/picks_${split}_$name.npz" --dav2 "$DAV2"       --checkpoint "${CKPT[$name]}" --shards_dir "$SHARDS" --split $split 2>&1 | quiet | grep -v "Loading weights"
  done
  mkdir -p "$OUT/vis_$split"
  python -u pixel_pair_visibility.py "$OUT/vis_$split" --shards_dir "$SHARDS" --split $split --sheet_rows 0 0 0     start="$OUT/pairs_${split}_start.npz" control="$OUT/pairs_${split}_control.npz" clean="$OUT/pairs_${split}_clean.npz" 2>&1 | quiet
done
echo "=== done $(date +%T)"; ls "$OUT"
