#!/bin/bash
# One batch file on one dev cell on one GPU: the cell's orchestrator runs in the
# background, dev_cell.py batch submits the entries, and the job ends when none
# of the cell's attempts is left waiting. This re-measures chosen configs on
# devcv_r1/devcv_r2 (a study's checkpoints, Phase C2). The batch is idempotent by
# name, so a later job on the same cell runs only what is new; --dependency=singleton
# with one job name per cell keeps two orchestrators off one cell.
#
# HPO_ENV is the same host file as in hpo_study.sh. Submit:
#   sbatch --account=rrg-jma --export=ALL,HPO_ENV=<file> --job-name=<cell> --dependency=singleton \
#       [--time=48:00:00] [--gpus=nvidia_h100_80gb_hbm3_3g.40gb:1 --cpus-per-task=6 --mem=140G] \
#       benchmarks/scripts/slurm/hpo_batch.sh <cell dir> <batch json> <in flight>
# Keep the GPU type of the study these configs came from.
#
#SBATCH --job-name=hpo_batch
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --gpus=h100:1
#SBATCH --mem=400G
#SBATCH --output=hpo_batch_%j.out

set -euo pipefail
: "${HPO_ENV:?set HPO_ENV to the host file that exports the HPO paths}"
[ "$#" -eq 3 ] || { echo "usage: hpo_batch.sh <cell dir> <batch json> <in flight>" >&2; exit 2; }
cell=$1 batch=$2 in_flight=$3
source "$HPO_ENV"
cd "$HPO_REPO"
umask 007
bin=$UV_PROJECT_ENVIRONMENT/bin

# The cell's run command starts with a bare `python`: the environment's.
export PATH=$bin:$PATH
export AUTOBENCH_BAG_CACHE=${SLURM_TMPDIR:?}/bag_cache
export AUTOMIL_VISIBLE_GPUS=0 AUTOMIL_MAX_CONCURRENT_PER_GPU=$in_flight

"$bin/automil" --project "$cell" orchestrator start &
orchestrator=$!
trap '"$bin/automil" --project "$cell" orchestrator stop || true' EXIT

"$bin/python" "${HPO_SCRIPTS:-benchmarks/scripts}/dev_cell.py" batch "$cell" "$batch"

waiting() {
    "$bin/python" -I -c 'import json, sys
nodes = json.load(open(sys.argv[1]))["nodes"].values()
print(sum(n.get("status") in ("pending", "running") for n in nodes))' "$cell/automil/graph.json"
}
until [ "$(waiting)" = 0 ] || ! kill -0 "$orchestrator" 2>/dev/null; do sleep 60; done
echo "$(date -Is) job done: $cell"
