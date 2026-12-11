#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH -t 00:12:00
#SBATCH -J inkvec_radio_smoke

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
source "$SHARED/jobs/train_env.sh"
STAGE=${1:?Pass the staged RADIO smoke directory}
cd "$STAGE/code"
RUN="$STAGE/runs/$SLURM_JOB_ID"
FEATURES="${SLURM_TMPDIR:-/tmp}/inkvec-radio-$SLURM_JOB_ID/features"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 USE_TF=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=online WANDB_DIR="$RUN/wandb"
mkdir -p "$WANDB_DIR"

monitor() {
  local stage="$1"
  shift
  nice -n 10 perun -c "$SHARED/.perun.ini" monitor --format text \
    --app_name "inkvec_radio_${stage}_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
    "$SHARED/jobs/perun_exec.py" python -u "$@"
}

if [[ "${2:-}" == "--encoder-speed" ]]; then
  monitor speed benchmark_layer_radio_encoder.py "$RUN/encoder-speed.json" --size 384
  exit
fi
monitor extract extract_layer_radio.py "$STAGE/rgb" "$FEATURES" \
  --batch-size "${RADIO_ENCODE_BATCH:-16}" --local-only
if [[ "${2:-}" == "--extract-only" ]]; then
  test -s "$FEATURES/manifest.json"
  exit
fi
monitor decoder train_layer_graph.py "$FEATURES" "$RUN" --arch radio-transformer \
  --epochs 1 --no-compile --warmup-steps 4 --grad-clip 1 --lr 0.0002 --progress-every 1 --wandb
test -s "$RUN/last.pt"
