#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --gpus=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=420192M
#SBATCH -t 24:00:00
#SBATCH -J zd_full_peel
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORKDIR=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export WANDB_MODE=online
export WANDB_PROJECT=svg-zipdepth-order
export WANDB_DIR="$SHARED/wandb/zipdepth-full-peel-$SLURM_JOB_ID"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"

RUN_DIR="$WORKDIR/run_full/peel_full/$SLURM_JOB_ID"
mkdir -p "$RUN_DIR/shards" "$WANDB_DIR"
python - "$WORKDIR/run_full/shards_384/zero_disk_vello.json" "$RUN_DIR/shards/zero_disk_vello.json" <<'PY'
import json
from pathlib import Path
import sys
descriptor = json.loads(Path(sys.argv[1]).read_text())
descriptor["all_peel_states"] = True
Path(sys.argv[2]).write_text(json.dumps(descriptor))
PY

args=(--all-peel-states --epochs 1 --lowres_epochs 0 --highres_size 384
      --batch_size_highres 128 --chunk_svgs 512 --lr 5e-5
      --shards_dir "$RUN_DIR/shards" --output_dir "$RUN_DIR"
      --run_name zipdepth_full_next_peel
      --pretrained_ckpt "$WORKDIR/run_full/overnight_10ep_full_corpus/5263626/best.pt")
if [[ "${ZIPDEPTH_PEEL_SMOKE:-0}" == 1 ]]; then
  args+=(--max_records_per_source 256 --run_name zipdepth_full_next_peel_smoke)
fi
perun -c "$SHARED/.perun.ini" monitor --format text \
  --app_name "zipdepth_full_peel_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
  "$SHARED/jobs/perun_exec.py" python -u train_full_corpus_ddp.py "${args[@]}"

for offline_run in "$WANDB_DIR"/wandb/offline-run-*; do
  [[ -d "$offline_run" ]] || continue
  wandb sync "$offline_run" || true
done
