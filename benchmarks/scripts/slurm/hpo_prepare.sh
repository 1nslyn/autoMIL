#!/bin/bash
# Data preparation for the HPO-distillation cohorts: the splits and each arm's
# own artefacts on devcv, devcv_r1 and devcv_r2 (run_experiment --prepare-only),
# made once before any study starts, so concurrent attempts never race to
# create them. CPU only; the artefacts go under AUTOBENCH_HPO_BENCH_ROOT.
# STRATEGIES and ENCODERS (space-separated) override the partitions and the
# encoders, e.g. STRATEGIES=standard for Phase D's transfer cells.
#
# HPO_ENV names the host file that exports HPO_REPO, UV_PROJECT_ENVIRONMENT,
# AUTOBENCH_HPO_BENCH_ROOT and the cohort roots (no credentials). Submit from
# anywhere (on fir, rrg-jma is a GPU allocation; a CPU job goes to def-jma-ab):
#   sbatch --account=def-jma-ab --export=ALL,HPO_ENV=<file> \
#       benchmarks/scripts/slurm/hpo_prepare.sh <dataset yaml>:<task> [...]
#
#SBATCH --job-name=hpo_prepare
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=hpo_prepare_%j.out

set -euo pipefail
: "${HPO_ENV:?set HPO_ENV to the host file that exports the HPO paths}"
[ "$#" -gt 0 ] || { echo "usage: hpo_prepare.sh <dataset yaml>:<task> [...]" >&2; exit 2; }
source "$HPO_ENV"
cd "$HPO_REPO"
umask 007

ARMS=(abmil:abmil clam:clam_mb dtfd:dtfd_mil nnmil:simple_mil)
for pair in "$@"; do
    dataset=${pair%%:*} task=${pair##*:}
    for strategy in ${STRATEGIES:-devcv devcv_r1 devcv_r2}; do
        for encoder in ${ENCODERS:-hoptimus1}; do
            for arm in "${ARMS[@]}"; do
                echo "== $dataset $task $strategy $encoder ${arm##*:}"
                "$UV_PROJECT_ENVIRONMENT/bin/python" benchmarks/scripts/run_experiment.py \
                    --dataset "$dataset" --task "$task" --encoder "$encoder" \
                    --framework "${arm%%:*}" --model "${arm##*:}" --strategy "$strategy" \
                    --seed 42 --n_folds 5 --prepare-only --no_wandb
            done
        done
    done
done
echo "prepared: $*"
