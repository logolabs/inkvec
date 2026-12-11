#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 36
#SBATCH --mem 100G
#SBATCH -t 00:45:00
#SBATCH -J zd_native_gallery
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORKDIR=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export WANDB_MODE=online
export WANDB_PROJECT=svg-zipdepth-order
export WANDB_DIR="$SHARED/wandb/zipdepth-native-gallery-$SLURM_JOB_ID"
mkdir -p "$WANDB_DIR"

ADOBE="$SHARED/svg_depth/external/illustrators_depth"
perun -c "$SHARED/.perun.ini" monitor --format text \
  --app_name "zipdepth_native_gallery_$SLURM_JOB_ID" --data_out "$SHARED/energy" \
  "$SHARED/jobs/perun_exec.py" python -u eval_native_gallery.py \
  --manifest "$WORKDIR/run_full/data_manifest.jsonl" \
  --adobe-root "$ADOBE" \
  --adobe-ckpt "$ADOBE/checkpoints/mmsvg_model/checkpoints/id_model.ckpt" \
  --student-ckpt "$WORKDIR/run_full/overnight_10ep_full_corpus/5263626/best.pt" \
  --output "$WORKDIR/run_full/native_gallery/$SLURM_JOB_ID"
