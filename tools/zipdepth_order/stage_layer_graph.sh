#!/bin/bash
# Stage the layer graph pilot on Arrhenius and submit it. Needs a valid SSH certificate.
#
#   bash stage_layer_graph.sh smoke      # 2,000 rows per parquet, 6 minutes of training, 30 min limit
#   bash stage_layer_graph.sh overnight  # 60,000 rows per parquet, 18 h of training, 19.5 h limit
set -euo pipefail
mode=${1:?smoke or overnight}
here=$(cd "$(dirname "$0")" && pwd)
remote=/nobackup/proj/disk/ehpc-aif-2026pg01-907/shared/svg_depth/zipdepth_order/graph_pilot_$(date +%Y%m%d)/code-$mode
svgelements=$(python -c "import svgelements, os; print(os.path.dirname(svgelements.__file__))")

ssh -o BatchMode=yes arrhenius "mkdir -p '$remote/vendor/svgelements'"
scp -q "$here"/{layer_graph_model,layer_graph_noise,train_layer_graph,prepare_layer_graphs,svg_vector_graph,svg_layer_graph,prepare_svgs,render_labels,wandb_logger}.py \
  "$here/run_layer_graph_overnight.sbatch" "$here/heldout_bench_fingerprints.json" "arrhenius:$remote/"
# svgelements is pure Python (MIT) and absent from the cluster's environment.
scp -q "$svgelements"/{__init__,svgelements}.py "arrhenius:$remote/vendor/svgelements/"

case $mode in
  smoke) submit="PER_PARQUET=2000,TRAIN_HOURS=0.1 --time=00:30:00 --job-name=inkvec_graph_smoke" ;;
  overnight) submit="PER_PARQUET=100000,TRAIN_HOURS=18" ;;
  *) echo "unknown mode $mode"; exit 2 ;;
esac
ssh -o BatchMode=yes arrhenius "cd '$remote' && sbatch --export=ALL,ZIPDEPTH_CODEDIR='$remote',$submit run_layer_graph_overnight.sbatch"
