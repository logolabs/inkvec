#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 2
#SBATCH --cpus-per-task 72
#SBATCH --mem 200G
#SBATCH -t 01:30:00
#SBATCH -J zipdepth_ord
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail

PROJ=/nobackup/proj/disk/ehpc-aif-2026pg01-907
WORKDIR=$PROJ/shared/svg_depth/zipdepth_order
CODEDIR=$WORKDIR/code/zipdepth_order
mkdir -p "$WORKDIR/logs" "$WORKDIR/run_full"

source "$PROJ/shared/jobs/train_env.sh"

export PYTHONPATH="$PROJ/shared/perf_kit_rel/repo:$PROJ/shared/svg_depth/pylibs_aarch64:$CODEDIR:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1

cd "$CODEDIR"
chmod +x *.py

echo "=== Preflight --help and checkpoint check on compute node ==="
python3 run_full_handoff_pipeline.py --help >/dev/null
python3 -c '
from zipdepth_order import ZipDepthOrderStudent
m1 = ZipDepthOrderStudent(upsample_unfold=False, pretrained_path="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/ZipDepth/checkpoints/zipdepth_base_npu.pth")
m2 = ZipDepthOrderStudent(upsample_unfold=True, pretrained_path="/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/external/ZipDepth/checkpoints/zipdepth_base.pth")
print(f"[Preflight] zipdepth_base_npu.pth ({m1.count_parameters()} params) and zipdepth_base.pth ({m2.count_parameters()} params) loaded cleanly!")
'
echo "Preflight passed. Launching under perun monitor on $(nvidia-smi -L | wc -l) GPUs..."

perun monitor --app_name "zipdepth_order_zerodisk_$SLURM_JOB_ID" run_full_handoff_pipeline.py \
  --work_dir "$WORKDIR/run_full" \
  --filtered_dir "$PROJ/shared/svg_depth/filtered" \
  --corpus_dir "$WORKDIR/corpus_svg" \
  --illustrators_depth_root "$PROJ/shared/svg_depth/external/illustrators_depth" \
  --teacher_ckpt "$PROJ/shared/svg_depth/external/illustrators_depth/checkpoints/mmsvg_model/checkpoints/id_model.ckpt" \
  --student_pretrained "$PROJ/shared/svg_depth/external/ZipDepth/checkpoints/zipdepth_base_npu.pth" \
  --max_per_parquet 400 \
  --num_synthetic 450 \
  --num_peel_sources 200 \
  --epochs 14 \
  --batch_size 64 \
  --cpu_workers 32 \
  --skip_teacher
