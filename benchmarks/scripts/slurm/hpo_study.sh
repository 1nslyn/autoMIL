#!/bin/bash
# One dev cell's Optuna study on one GPU: the cell's orchestrator runs in the
# background and the study driver (dev_optuna.py run) in the foreground.
# At USR1 (sent DRAIN seconds before the wall by --signal) the driver stops, so
# no attempt starts that cannot finish; the attempts in flight run to the end,
# then the orchestrator stops. A successor chained with afterany resumes both
# from the cell's graph and journal, so a chain of these jobs is one study.
#
# HPO_ENV names the host file that exports HPO_REPO, UV_PROJECT_ENVIRONMENT,
# AUTOBENCH_HPO_BENCH_ROOT and the cohort roots (no credentials). It may also
# export HPO_SCRIPTS, another checkout's benchmarks/scripts: the driver then runs
# from there while HPO_REPO stays at the commit the cell's root ran. Submit:
#   sbatch --account=rrg-jma --export=ALL,HPO_ENV=<file> [--dependency=afterany:<job>] \
#       [--time=72:00:00 --signal=B:USR1@43200] \
#       benchmarks/scripts/slurm/hpo_study.sh <cell dir> <n trials> <in flight> [dev_optuna run options]
# The default drain (2 h) fits attempts under 2 h; give a longer wall and drain
# to an arm whose attempts run longer. --gpus=nvidia_h100_80gb_hbm3_3g.40gb:1
# asks for a slice, which starts sooner than a full H100. Keep one GPU type for
# a whole study: the two types give different folds from the same config.
#
#SBATCH --job-name=hpo_study
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --gpus=h100:1
#SBATCH --mem=400G
#SBATCH --signal=B:USR1@7200
#SBATCH --output=hpo_study_%j.out

set -euo pipefail
: "${HPO_ENV:?set HPO_ENV to the host file that exports the HPO paths}"
[ "$#" -ge 3 ] || { echo "usage: hpo_study.sh <cell dir> <n trials> <in flight> [options]" >&2; exit 2; }
cell=$1 n_trials=$2 in_flight=$3
shift 3
source "$HPO_ENV"
cd "$HPO_REPO"
umask 007
bin=$UV_PROJECT_ENVIRONMENT/bin
state=$cell/automil/orchestrator/gpu_state.json

# The cell's run command starts with a bare `python`: the environment's.
export PATH=$bin:$PATH
export AUTOBENCH_BAG_CACHE=${SLURM_TMPDIR:?}/bag_cache
export AUTOMIL_VISIBLE_GPUS=0 AUTOMIL_MAX_CONCURRENT_PER_GPU=$in_flight

"$bin/automil" --project "$cell" orchestrator start &
orchestrator=$!
"$bin/python" "${HPO_SCRIPTS:-benchmarks/scripts}/dev_optuna.py" run "$cell" \
    --n-trials "$n_trials" --in-flight "$in_flight" "$@" &
driver=$!
trap 'echo "$(date -Is) drain: driver stopped"; kill "$driver" 2>/dev/null || true' USR1

# wait returns early when USR1 arrives; loop until the driver has exited.
while kill -0 "$driver" 2>/dev/null; do wait "$driver" || true; done

in_flight_now() {
    "$bin/python" -I -c 'import json, sys
s = json.load(open(sys.argv[1]))
print(int(s.get("total_running", 0)) + int(s.get("queue_depth", 0)))' "$state"
}
until [ "$(in_flight_now)" = 0 ] || ! kill -0 "$orchestrator" 2>/dev/null; do sleep 60; done
# Signal the orchestrator this job started, not the PID in its file: a link that
# starts on a finished study gets here before the daemon has written that file.
kill -TERM "$orchestrator" 2>/dev/null || true
wait "$orchestrator" || true
echo "$(date -Is) job done: $cell"
