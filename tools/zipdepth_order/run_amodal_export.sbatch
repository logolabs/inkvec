#!/bin/bash
# Pictures, raw model maps and true shapes of a few held-out drawings for the Inkvec completion
# trial. Scoring only. One GPU, at most 0.1 GPU-h.
# Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:06:00
#SBATCH -J amodal_export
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

OUT=$WORK/run_full/pixel_pair/amodal-$SLURM_JOB_ID
mkdir -p "$OUT"
python -u amodal_export.py "${SUBSET:?}" "$OUT/amodal_export.npz" --dav2 "$DAV2"   --checkpoint "${CHECKPOINT:-$SMALL_RUN/best.pt}" 2>&1 | quiet | grep -v "Loading weights"
echo "=== done $(date +%T)"; ls -la "$OUT"
