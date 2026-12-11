#!/bin/bash
# Does training on pairs the picture shows help? Two arms that differ in one thing only.
# Both continue ChatGPT's Depth Anything V2 Small fine-tune (5296093) with its own objective
# (top-layer term + pairwise ranking), same drawings in the same order, same learning rate:
#   LABELS=overlap  every overlapping pair, as before (control: more of the same training)
#   LABELS=visible  only pairs whose order the picture shows (ZIPDEPTH_PAIR_FILTER=visible)
# The filter touches training pairs only; validation pairs are the same in both arms.
# One GPU, at most 1.25 GPU-h per arm. Billing: 1 GPU, 72 cores, 100 GB is one unit.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 01:15:00
#SBATCH -J small_labels
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
EXT=$SHARED/svg_depth/external
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
LABELS=${LABELS:?LABELS=overlap or LABELS=visible}
export ZIPDEPTH_PAIR_FILTER=$LABELS ZIPDEPTH_EDGE_WEIGHTING=ones
MAX_CHUNKS=${MAX_CHUNKS:-120}
EVAL_EVERY=${EVAL_EVERY:-60}
LR=${LR:-2e-5}
MAX_RECORDS=${MAX_RECORDS:-15000}

SMALL_RUN=$WORK/run_full/dav2_peel/5296093
RUN_DIR="$WORK/run_full/pixel_pair/smalllabels-$LABELS-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR/shards"
cp "$SMALL_RUN/shards/zero_disk_vello.json" "$RUN_DIR/shards/"
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR"' EXIT
echo "=== labels=$LABELS chunks=$MAX_CHUNKS lr=$LR records/source=$MAX_RECORDS $(date +%T)"

python -u train_full_corpus_ddp.py --depth-anything \
  --pretrained_ckpt "$EXT/depth_anything_v2_small_5426e4f" --init_checkpoint "$SMALL_RUN/best.pt" \
  --all-peel-states --epochs 1 --lowres_epochs 0 --highres_size 384 \
  --batch_size_highres 32 --chunk_svgs 512 --lr "$LR" --objective peel \
  --max_chunks "$MAX_CHUNKS" --eval_every_chunks "$EVAL_EVERY" --max_records_per_source "$MAX_RECORDS" \
  --shards_dir "$RUN_DIR/shards" --output_dir "$RUN_DIR" --no_wandb \
  --run_name "small_labels_${LABELS}_$SLURM_JOB_ID" 2>&1 | grep -v "Warning\|warn(\|Loading weights"
echo "=== done $(date +%T)"; ls -la "$RUN_DIR"
