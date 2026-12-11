#!/bin/bash
# One arm of the Depth Anything V2 Small / DA3 Mono Large pair, on the shared pixel trainer.
# Same data (all peel states), same chunks, same batch, same objective in both arms:
#   ARM=small  Depth Anything V2 Small (Apache 2.0)
#   ARM=da3    Depth Anything 3 Mono Large (Apache 2.0)
# Submit with an explicit limit so that GPUs x hours stays inside the approved budget, e.g.
#   sbatch -t 01:45:00 --export=ALL,ARM=small,ZIPDEPTH_CODEDIR=... run_pixel_pair_arm.sbatch
# A score and a checkpoint are written every EVAL_EVERY chunks, so a stopped run still leaves one.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=400G
#SBATCH -t 01:00:00
#SBATCH -J pixel_pair_arm
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
EXT=$SHARED/svg_depth/external
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=${WANDB_MODE:-online} WANDB_PROJECT=svg-zipdepth-order
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
export ZIPDEPTH_EDGE_WEIGHTING=${EDGE_WEIGHTING:-ones}
ARM=${ARM:?ARM=small or ARM=da3}
MAX_CHUNKS=${MAX_CHUNKS:-200}        # 200 of 520 chunks: about 38 % of one pass
EVAL_EVERY=${EVAL_EVERY:-25}
BATCH=${BATCH:-32}
LR=${LR:-5e-5}
W_FLAT=${W_FLAT:-0.5}

RUN_DIR="$WORK/run_full/pixel_pair/$ARM-$SLURM_JOB_ID"
export WANDB_DIR="$SHARED/wandb/pixel-pair-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR/shards" "$WANDB_DIR"
cp "$WORK/run_full/dav2_peel/5296093/shards/zero_disk_vello.json" "$RUN_DIR/shards/"
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR"' EXIT

case "$ARM" in
  small) model=(--depth-anything --pretrained_ckpt "$EXT/depth_anything_v2_small_5426e4f") ;;
  da3)   model=(--da3_source "$EXT/Depth-Anything-3" --da3_weights "$EXT/da3mono_large_f465978e" --ckpt_half) ;;
  *) echo "unknown ARM $ARM"; exit 2 ;;
esac
args=("${model[@]}" --all-peel-states --epochs 1 --lowres_epochs 0 --highres_size 384
      --batch_size_highres "$BATCH" --chunk_svgs 512 --lr "$LR"
      --objective pairwise --w_flat_pairwise "$W_FLAT"
      --max_chunks "$MAX_CHUNKS" --eval_every_chunks "$EVAL_EVERY"
      --shards_dir "$RUN_DIR/shards" --output_dir "$RUN_DIR"
      --run_name "pixel_pair_${ARM}_$SLURM_JOB_ID")
[[ -n "${MAX_RECORDS:-}" ]] && args+=(--max_records_per_source "$MAX_RECORDS")
[[ "${BUILD_AHEAD:-1}" == 0 ]] && args+=(--no-build_ahead)
[[ "${WANDB_MODE}" == disabled ]] && args+=(--no_wandb)

perun -c "$SHARED/.perun.ini" monitor --format text \
  --app_name "pixel_pair_${ARM}_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
  "$SHARED/jobs/perun_exec.py" python -u train_full_corpus_ddp.py "${args[@]}"
