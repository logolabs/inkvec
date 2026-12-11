#!/bin/bash
# DA3 part of the pair check, after the omegaconf fix: load, shape, speed, released-weight
# scores, then a 4-chunk single-GPU trainer smoke. One GPU, at most 0.75 GPU-h.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:45:00
#SBATCH -J da3_check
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

step "da3 shape and load"
python - "$EXT/Depth-Anything-3" "$EXT/da3mono_large_f465978e" <<'PY' || exit 1
import sys, torch
from layer_da3 import DepthAnything3Order
m = DepthAnything3Order(sys.argv[1], sys.argv[2]).cuda().eval()
print("load", m.load_report, "params %.1fM" % (sum(p.numel() for p in m.parameters()) / 1e6))
with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
    out = m(torch.rand(2, 3, 384, 384, device="cuda"))
print("output", tuple(out.shape), out.dtype, float(out.float().std()))
assert out.shape == (2, 1, 384, 384)
PY
step "speed da3"
python -u profile_pixel_model.py "$OUT/perf_da3_large.json" "${DA3[@]}" --batch 16 32
step "score released da3"
python -u eval_pixel_checkpoint.py "$OUT/eval_da3_released.json" "${DA3[@]}" --shards_dir "$SMALL_RUN/shards"
step "trainer smoke da3 (1 GPU, 4 chunks)"
mkdir -p "$OUT/smoke/shards"
cp "$SMALL_RUN/shards/zero_disk_vello.json" "$OUT/smoke/shards/"
python -u train_full_corpus_ddp.py "${DA3[@]}" --ckpt_half --all-peel-states --epochs 1 --lowres_epochs 0 \
  --highres_size 384 --batch_size_highres 32 --chunk_svgs 512 --lr 5e-5 \
  --objective pairwise --w_flat_pairwise 0.5 --max_chunks 4 --eval_every_chunks 2 \
  --max_records_per_source 1024 --shards_dir "$OUT/smoke/shards" --output_dir "$OUT/smoke" \
  --run_name da3_smoke --no_wandb 2>&1 | grep -v "Warning\|warn(" | tail -40
step done
rm -rf "$TORCHINDUCTOR_CACHE_DIR" "$OUT/smoke"/*.pt
