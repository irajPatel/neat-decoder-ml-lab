#!/usr/bin/env bash
# A final candidate only: train on the training and validation blocks (data/sandbox, as the organisers do) and score
# the test block once. Do not tune on this number; choose settings with scripts/fair_eval.sh.
# Usage: scripts/final_test.sh <tag>  (same experiment settings as fair_eval.sh)   results in zoo/d2/runs/<tag>_final/
set -euo pipefail
L="$(cd "$(dirname "$0")/.." && pwd)"; R="$(cd "$L/../.." && pwd)"; T="${1:?usage: final_test.sh <tag>}"
export NEAT_PYTHON="${PY:-python3}" NEAT_MODELS="$L/runs/${T}_final"
mkdir -p "$NEAT_MODELS"
env | grep -E '^(SNN_ARGS|FB_SPARS|NEAT_H|PRUNE_WEAK)=' > "$NEAT_MODELS/settings.txt" || true
"$L/pipeline/run_pipeline.sh" train "$R/data/sandbox" > "$NEAT_MODELS/train.log" 2>&1
"$NEAT_PYTHON" "$L/tools/chip_score.py" "$NEAT_MODELS" "$R/data/prepared" test | tail -1
"$NEAT_PYTHON" "$L/tools/power_proxy.py" "$NEAT_MODELS" "$R/data/prepared" test | tail -1
