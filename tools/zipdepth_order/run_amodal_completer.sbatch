#!/bin/bash
# Train the learned completer (amodal_completer.py) for MINUTES of wall clock, then answer the
# query files in QUERY_DIR with the last and the best checkpoint.
# Submit with a time limit that covers MINUTES plus about 12 minutes of start-up and answers:
#   sbatch -t 03:45:00 --export=ALL,MINUTES=205,ZIPDEPTH_CODEDIR=... run_amodal_completer.sbatch
# One GPU. Billing: 1 GPU, 72 cores, 100 GB is one unit. Do not add --nodes.
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=100G
#SBATCH -t 00:14:00
#SBATCH -J amodal_completer
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -uo pipefail
SHARED=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared
WORK=$SHARED/svg_depth/zipdepth_order
source "$SHARED/jobs/train_env.sh"
cd "${ZIPDEPTH_CODEDIR:?Set ZIPDEPTH_CODEDIR to the staged source directory}"
export PYTHONPATH="$SHARED/perf_kit_rel/repo:$SHARED/svg_depth/pylibs_aarch64:$PWD:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}_${SLURM_JOB_ID}"
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR"' EXIT
OUT=$WORK/run_full/pixel_pair/completer-$SLURM_JOB_ID
Q=${QUERY_DIR:?folder with queries_*.npz}
P=$WORK/run_full/pixel_pair
echo "=== minutes=${MINUTES:?} per_source=${PER_SOURCE:-200000} $(date +%T)"
python -u amodal_completer.py train "$OUT" --manifest "$WORK/run_full/data_manifest.jsonl" \
  --corpus "$SHARED/svg_depth/filtered" --minutes "$MINUTES" --report_minutes "${REPORT_MINUTES:-15}" \
  --per_source "${PER_SOURCE:-200000}" --batch "${BATCH:-64}" --lr "${LR:-4e-4}" \
  --queries "$Q/queries_valfit.npz:$P/amodal-5363033/amodal_export.npz" \
            "$Q/queries_verify.npz:$P/amodal-5361462/amodal_export.npz" 2>&1 \
  | grep --line-buffered -v "Warning\|warn(\|INFO \]"
echo "=== done $(date +%T)"; ls -la "$OUT"
