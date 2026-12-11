#!/bin/bash
# Checks before the Depth Anything V2 Small / DA3 Mono Large pair: one GPU, at most 0.75 GPU-h.
#   1. the unit tests of the pixel trainer;
#   2. speed and precision of a training step of both networks (profile_pixel_model.py);
#   3. ordering + grouping of the earlier Small fine-tune (5296093) on its own validation set,
#      which also checks the new scorer against the scores stored in that checkpoint;
#   4. the same for the released DA3 weights: strict load, output shape, and the sign.
# Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:45:00
#SBATCH -J pixel_pair_check
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
EXT=$SHARED/svg_depth/external
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
OUT=$WORK/run_full/pixel_pair/check-$SLURM_JOB_ID
mkdir -p "$OUT"
DAV2=$EXT/depth_anything_v2_small_5426e4f
DA3=(--da3_source "$EXT/Depth-Anything-3" --da3_weights "$EXT/da3mono_large_f465978e")
SMALL_RUN=$WORK/run_full/dav2_peel/5296093

step() { echo "=== $1 $(date +%T)"; }

step tests
python -m pytest -q test_full_corpus_ddp.py test_order_pipeline.py 2>&1 | tail -15

step "da3 shape and load"
python - "$EXT/Depth-Anything-3" "$EXT/da3mono_large_f465978e" <<'PY'
import sys, torch
from layer_da3 import DepthAnything3Order
m = DepthAnything3Order(sys.argv[1], sys.argv[2]).cuda().eval()
print("load", m.load_report, "params %.1fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    out = m(torch.rand(2, 3, 384, 384, device="cuda"))
print("output", tuple(out.shape), out.dtype, float(out.float().std()))
assert out.shape == (2, 1, 384, 384)
PY

step "speed small"
python -u profile_pixel_model.py "$OUT/perf_dav2_small.json" --dav2 "$DAV2" --batch 32 64
step "speed da3"
python -u profile_pixel_model.py "$OUT/perf_da3_large.json" "${DA3[@]}" --batch 16 32

step "score earlier small fine-tune"
python -u eval_pixel_checkpoint.py "$OUT/eval_dav2_small_5296093.json" --dav2 "$DAV2" \
  --checkpoint "$SMALL_RUN/best.pt" --shards_dir "$SMALL_RUN/shards"
step "score released small"
python -u eval_pixel_checkpoint.py "$OUT/eval_dav2_small_released.json" --dav2 "$DAV2" \
  --shards_dir "$SMALL_RUN/shards"
step "score released da3"
python -u eval_pixel_checkpoint.py "$OUT/eval_da3_released.json" "${DA3[@]}" \
  --shards_dir "$SMALL_RUN/shards"
step done
rm -rf "$TORCHINDUCTOR_CACHE_DIR"
