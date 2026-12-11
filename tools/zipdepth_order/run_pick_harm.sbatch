#!/bin/bash
# Cost of wrong top and bottom picks, judged against the picture. Scoring only.
# One GPU, at most 0.25 GPU-h.
# Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:15:00
#SBATCH -J pick_harm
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

OUT=$WORK/run_full/pixel_pair/pickharm-$SLURM_JOB_ID
mkdir -p "$OUT"
python -u pixel_pick_harm.py "$OUT/picks_small.npz" --dav2 "$DAV2"   --checkpoint "$SMALL_RUN/best.pt" --shards_dir "$SHARDS" 2>&1 | quiet
python -u pixel_pick_harm.py "$OUT/picks_da3_last.npz" "${DA3[@]}"   --checkpoint "$DA3_RUN/last.pt" --shards_dir "$SHARDS" 2>&1 | quiet
python -u pixel_pick_harm.py "$OUT/picks_da3_best.npz" "${DA3[@]}"   --checkpoint "$DA3_RUN/best.pt" --shards_dir "$SHARDS" 2>&1 | quiet
echo "=== done $(date +%T)"
