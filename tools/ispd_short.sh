#!/usr/bin/env bash
# Run from the repository root with an unused output directory.
set -euo pipefail

output=${1:?usage: tools/ispd_short.sh OUTPUT [BINARY]}
binary=${2:-build/TritonRoute}
baseline=${ISPD_BASELINE:-build/p0/runs}
evaluators=${ISPD_EVALUATORS:-../DetailedRouting/dr-cu}
mkdir -p "$(dirname "$output")"
mkdir "$output"

run_case() {
    local design=$1 mode=$2
    local key="$design-$mode-1"
    local run="$output/$key" ref="$baseline/$key"
    echo "Running $key"
    python3 tools/ispd_run.py "$design" "$run" --binary "$binary" --mode "$mode" --threads 1
    python3 tools/ispd_score.py run --run-dir "$run" --output-dir "$run/score-01" \
        --evaluator "$evaluators/${design%%_*}eval"
    python3 tools/ispd_compare.py quality \
        --reference "$ref/result.json" "$ref/score-01/score.json" \
        --candidate "$run/result.json" "$run/score-01/score.json" \
        --output "$run/original-quality.json"
}

run_case ispd18_sample2 guided
run_case ispd19_sample unguided
run_case ispd19_sample2 guided
# A real single-thread design takes about five to six minutes on the baseline host.
run_case ispd19_test1 guided
