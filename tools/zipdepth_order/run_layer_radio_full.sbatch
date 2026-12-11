#!/bin/bash
# Frozen C-RADIOv4-H layer model on all usable cluster drawings: one GPU, at most 15 GPU-hours.
# Billing on this partition is max(GPUs, cores/72, GB/102.6): 1 GPU, 72 cores and 100 GB is ONE
# unit. Do not add --nodes: that reserves and bills the whole four-GPU node.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 15:00:00
#SBATCH -J inkvec_radio_full
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/svg_depth/pylibs_aarch64:$PWD/vendor:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 USE_TF=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=online

FILTERED=$SHARED/svg_depth/filtered
PER_PARQUET=${PER_PARQUET:-100000}     # rows read from each parquet file
BIG_HOURS=${BIG_HOURS:-7}              # the 52.86M decoder stops itself after this
SMALL_HOURS=${SMALL_HOURS:-4}          # the 1.7M decoder
STEPS=${STEPS:-2000}                   # training batches per round
RUN_DIR="$SHARED/svg_depth/zipdepth_order/run_full/layer_radio/$SLURM_JOB_ID"
# Pictures and features are 100+ GB and rebuilt in under an hour: node-local disk, not the quota.
RGB="/tmp/$USER/radio-rgb-$SLURM_JOB_ID"
FEATURES="/tmp/$USER/radio-features-$SLURM_JOB_ID"
export WANDB_DIR="$SHARED/wandb/layer-radio-$SLURM_JOB_ID"
mkdir -p "$RUN_DIR" "$WANDB_DIR" "/tmp/$USER"
trap 'rm -rf "$RGB" "$FEATURES"' EXIT

monitored() {
  local label="$1"
  shift
  perun -c "$SHARED/.perun.ini" monitor --format text \
    --app_name "inkvec_radio_full_${label}_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
    "$SHARED/jobs/perun_exec.py" "$@"
}

df -hT /tmp | tail -1
python -c "import render_labels as r; print(\"[RENDER] native inkvec:\", r._get_native_inkvec() is not None); import resvg_py; print(\"[RENDER] resvg_py\", getattr(resvg_py, \"__version__\", \"?\"))" || true
free_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
# The feature cache needs about 1.8 MB per drawing, and pictures sit beside it until read.
if [ "$free_gb" -lt 300 ]; then
  PER_PARQUET=$(( PER_PARQUET * free_gb / 300 ))
  echo "[DISK] only ${free_gb} GB free on /tmp: reading $PER_PARQUET rows per parquet"
fi

# The bench drawings stay out (fingerprints), and so do the emoji families of the held-out
# bench emoji (emoji-nofam.parquet was filtered by family before staging).
monitored data python -u prepare_layer_graphs.py "$RGB" \
  --parquet "$FILTERED/svg-icons.kept.parquet" emoji-nofam.parquet "$FILTERED/svg-stack.kept.parquet" \
  --max-per-parquet "$PER_PARQUET" --workers 64 --batch-size 16 --val-percent 2 --samples 128 \
  --radio-size 384 --exclude heldout_bench_fingerprints.json
cp "$RGB/manifest.json" "$RUN_DIR/rgb-manifest.json"
du -sh "$RGB"

monitored extract python -u extract_layer_radio.py "$RGB" "$FEATURES" \
  --batch-size 32 --local-only --consume
cp "$FEATURES/manifest.json" "$RUN_DIR/features-manifest.json"
du -sh "$FEATURES"
df -h /tmp | tail -1

common=(--epochs 100000 --steps "$STEPS" --val-batches 60 --no-compile --grad-clip 1
        --touching-weight 8 --progress-every 200 --wandb)
# The small decoder first: it matched the big one on 677 drawings, and it is the cheaper answer.
if [ "$SMALL_HOURS" != 0 ]; then
  monitored small python -u train_layer_graph.py "$FEATURES" "$RUN_DIR/small" --arch radio \
    --lr 0.0003 --warmup-steps 500 --max-hours "$SMALL_HOURS" "${common[@]}"
fi
if [ "$BIG_HOURS" != 0 ]; then
  monitored big python -u train_layer_graph.py "$FEATURES" "$RUN_DIR/big" --arch radio-transformer \
    --lr 0.0002 --warmup-steps 500 --max-hours "$BIG_HOURS" "${common[@]}"
fi
ls -la "$RUN_DIR" "$RUN_DIR"/*/ | head -40
