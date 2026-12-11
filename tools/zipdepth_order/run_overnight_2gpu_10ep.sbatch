#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 2
#SBATCH --cpus-per-task 72
#SBATCH --mem 220G
#SBATCH -t 12:00:00
#SBATCH -J zd_full_10ep
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail

PROJ=/nobackup/proj/disk/ehpc-aif-2026pg01-907
WORKDIR=$PROJ/shared/svg_depth/zipdepth_order
CODEDIR=${ZIPDEPTH_CODEDIR:-$WORKDIR/code/zipdepth_order}
mkdir -p "$WORKDIR/logs" "$WORKDIR/run_full"

source "$PROJ/shared/jobs/train_env.sh"

export WANDB_PROJECT=svg-zipdepth-order
export WANDB_DIR="$PROJ/shared/wandb/zipdepth-$SLURM_JOB_ID"
export WANDB_MODE=online
mkdir -p "$WANDB_DIR"

export PYTHONPATH="$PROJ/shared/perf_kit_rel/repo:$PROJ/shared/svg_depth/pylibs_aarch64:$CODEDIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
export PYTHONUNBUFFERED=1

cd "$CODEDIR"

EXTRA_ARGS="${EXTRA_ARGS:-}"
PERUN_CONFIG="$PROJ/shared/.perun.ini"
ENERGY_DIR="$PROJ/shared/energy"
ENERGY_APP="zipdepth_full_${SLURM_JOB_ID}"
mkdir -p "$ENERGY_DIR"
test -r "$PERUN_CONFIG"

echo "========================================================================"
echo "Job ID: ${SLURM_JOB_ID} | Node: $(hostname) | Date: $(date -Is)"
echo "WANDB_PROJECT=${WANDB_PROJECT} | WANDB_DIR=${WANDB_DIR} | EXTRA_ARGS=${EXTRA_ARGS}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "========================================================================"

# Launch Python as a subprocess so Perun does not interfere with DDP spawning.
if [[ "${ZIPDEPTH_ENERGY_PROBE:-0}" == 1 ]]; then
  command=(python -c 'import time, torch
assert torch.cuda.device_count() == 2
inputs = [torch.randn(4096, 4096, device=f"cuda:{i}", dtype=torch.bfloat16) for i in range(2)]
end = time.monotonic() + 45
while time.monotonic() < end:
    outputs = [x @ x for x in inputs]
    for i in range(2):
        torch.cuda.synchronize(i)')
else
  command=(python -u train_full_corpus_ddp.py
    --output_dir "$WORKDIR/run_full/overnight_10ep_full_corpus/$SLURM_JOB_ID")
  if [[ -n "$EXTRA_ARGS" ]]; then
    read -r -a extra <<< "$EXTRA_ARGS"
    command+=("${extra[@]}")
  fi
fi

perun -c "$PERUN_CONFIG" monitor --format text --app_name "$ENERGY_APP" \
  --data_out "$ENERGY_DIR" "$PROJ/shared/jobs/perun_exec.py" "${command[@]}"

reports=("$ENERGY_DIR"/"${ENERGY_APP}_"*.txt)
if [[ ! -s "${reports[0]}" ]] ||
   ! grep -Eq '[1-9][0-9.]* [kMGT]?J.*\|' "${reports[0]}" ||
   ! grep -Eq 'MODULE_ENERGY' "${reports[0]}" ||
   ! grep -Eq '[0-9]+(\.[0-9]+)? kgCO2e' "${reports[0]}"; then
  echo "Perun did not produce a complete module-energy and CO2e report" >&2
  exit 1
fi
cat "${reports[0]}"

for offline_run in "$WANDB_DIR"/wandb/offline-run-*; do
  [[ -d "$offline_run" ]] || continue
  wandb sync "$offline_run" || true
done
