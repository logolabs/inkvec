#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH -t 02:00:00
#SBATCH -J inkvec_graph
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
CACHE=${1:?Pass the prepared graph cache directory as the first argument}
shift
RUN_DIR="$SHARED/svg_depth/zipdepth_order/run_full/layer_graph/$SLURM_JOB_ID"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export WANDB_MODE=online
export TORCHINDUCTOR_CACHE_DIR="/tmp/inkvec-graph-inductor-$SLURM_JOB_ID"
# The cluster's Inductor build can hit CantSplit during dynamic-shape backward fusion.
export TORCHINDUCTOR_MIX_ORDER_REDUCTION=0

run_preset() {
  local label="$1" out="$2"
  shift 2
  export WANDB_DIR="$SHARED/wandb/layer-graph-$SLURM_JOB_ID$label"
  mkdir -p "$out" "$WANDB_DIR"
  perun -c "$SHARED/.perun.ini" monitor --format text \
    --app_name "inkvec_layer_graph_$SLURM_JOB_ID$label" --data_out "$SHARED/energy" \
    "$SHARED/jobs/perun_exec.py" python -u train_layer_graph.py "$CACHE" "$out" \
    --wandb --compile "$@"
}

if [[ "${1:-}" == "--compare" ]]; then
  shift
  for preset in medium large; do
    run_preset "_$preset" "$RUN_DIR/$preset" --preset "$preset" "$@"
  done
else
  run_preset "" "$RUN_DIR" "$@"
fi
