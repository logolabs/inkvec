#!/bin/bash
# DA3 trainer smoke: 2 chunks with the background label builder, 2 without, same seed;
# the losses must agree. One GPU, at most 0.83 GPU-h.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:50:00
#SBATCH -J da3_smoke
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
EXT=$SHARED/svg_depth/external
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
OUT=$WORK/run_full/pixel_pair/check-$SLURM_JOB_ID
mkdir -p "$OUT"
DA3=(--da3_source "$EXT/Depth-Anything-3" --da3_weights "$EXT/da3mono_large_f465978e")
SMALL_RUN=$WORK/run_full/dav2_peel/5296093
step() { echo "=== $1 $(date +%T)"; }

smoke() {  # $1 label, rest extra args
  local label=$1; shift
  step "trainer smoke da3 $label"
  mkdir -p "$OUT/$label/shards"
  cp "$SMALL_RUN/shards/zero_disk_vello.json" "$OUT/$label/shards/"
  python -u train_full_corpus_ddp.py "${DA3[@]}" --ckpt_half --all-peel-states --epochs 1 --lowres_epochs 0     --highres_size 384 --batch_size_highres 32 --chunk_svgs 512 --lr 5e-5     --objective pairwise --w_flat_pairwise 0.5 --max_chunks 2     --max_records_per_source 1024 --shards_dir "$OUT/$label/shards" --output_dir "$OUT/$label"     --run_name "da3_smoke_$label" --no_wandb "$@" 2>&1 | grep -v "Warning\|warn(" | tail -30
  rm -f "$OUT/$label"/*.pt
}
smoke ahead --eval_every_chunks 1
smoke serial --no-build_ahead
step done
rm -rf "$TORCHINDUCTOR_CACHE_DIR"
