#!/usr/bin/env bash
# The development loop: train the whole pipeline on data/trainonly (it never sees the validation block), then score
# the chip on the real validation block and count the spiking groups' work. About 50 minutes on one CPU thread;
# the filter-network training needs more than 3.5 GB of memory.
# Usage: scripts/fair_eval.sh <tag>        results in zoo/d2/runs/<tag>/ (score_val.json, power_proxy_val.json)
# Experiment settings (environment, all optional; the defaults are D2):
#   SNN_ARGS="--rate_pen 0.002"   extra options of pipeline/snn_train.py, appended last so they win
#   FB_SPARS=0.5                  share of zero hidden weights of the filter networks
#   NEAT_H=240                    spiking neurons in all (3 groups); set --H in SNN_ARGS to NEAT_H / 3 as well
#   PRUNE_WEAK=0                  switch off the N neurons of least read-out use
set -euo pipefail
L="$(cd "$(dirname "$0")/.." && pwd)"; R="$(cd "$L/../.." && pwd)"; T="${1:?usage: fair_eval.sh <tag>}"
export NEAT_PYTHON="${PY:-python3}" NEAT_MODELS="$L/runs/$T"
mkdir -p "$NEAT_MODELS"
env | grep -E '^(SNN_ARGS|FB_SPARS|NEAT_H|PRUNE_WEAK)=' > "$NEAT_MODELS/settings.txt" || true
"$L/pipeline/run_pipeline.sh" train "$R/data/trainonly" > "$NEAT_MODELS/train.log" 2>&1
"$NEAT_PYTHON" "$L/tools/chip_score.py" "$NEAT_MODELS" "$R/data/prepared" val | tail -1
"$NEAT_PYTHON" "$L/tools/power_proxy.py" "$NEAT_MODELS" "$R/data/prepared" val | tail -1
