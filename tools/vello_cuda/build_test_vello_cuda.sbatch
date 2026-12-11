#!/bin/bash
#SBATCH -A ehpc-aif-2026pg01-907-gpu
#SBATCH -p gpu
#SBATCH --gpus 1
#SBATCH --cpus-per-task 16
#SBATCH --mem 48G
#SBATCH -t 00:15:00
#SBATCH -J vello_cuda_bld
#SBATCH -o /nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/logs/%x-%j.out

set -euo pipefail

PROJ=/nobackup/proj/disk/ehpc-aif-2026pg01-907
VELLO_DIR=$PROJ/shared/svg_depth/vello_cuda
PYLIBS=$PROJ/shared/svg_depth/pylibs_aarch64

source "$PROJ/shared/jobs/train_env.sh"

# Ensure aarch64 GH200 Rust toolchain (avoid inherited login-node x86_64 MODULEPATH)
export RUST_PREFIX=/software/sse2/el9_gh200/easybuild/prefix/software/Rust/1.91.1-GCCcore-14.3.0
export PATH="$RUST_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$RUST_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export CARGO_HOME=$PROJ/shared/svg_depth/cargo_home
export PYO3_PYTHON=$(which python3)
export RUSTFLAGS="-C target-cpu=native"

echo "ARCH=$(uname -m) | RUSTC=$(rustc -V) | PY=$(python3 --version)"
cd "$VELLO_DIR"

cargo build --release --offline -j 16

mkdir -p "$PYLIBS"
cp -f target/release/libvello_cuda.so "$PYLIBS/vello_cuda.so"
echo "Installed $PYLIBS/vello_cuda.so"

export PYTHONPATH="$PYLIBS:$PROJ/shared/svg_depth/zipdepth_order/code/zipdepth_order:${PYTHONPATH:-}"
python3 "$VELLO_DIR/test_vello_cuda.py"
