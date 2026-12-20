#!/usr/bin/env bash
# Back to the RTL: copy this lab's pipeline into a submission folder (same layout as the challenge's
# submission_template: submission.json, rtl/, pipeline/), retrain there exactly as the organisers will, write
# rtl/gen/<session>/ and the read-out constants into submission.json, and run the challenge's file check.
# The organisers run the pipeline with NO environment settings: make your final choice the default in the code first.
# Usage: scripts/export_to_submission.sh <submission folder> <challenge repo>
set -euo pipefail
L="$(cd "$(dirname "$0")/.." && pwd)"; R="$(cd "$L/../.." && pwd)"; S="$(cd "${1:?usage: export_to_submission.sh <submission> <challenge repo>}" && pwd)"
C="$(cd "${2:?challenge repo}" && pwd)"; export NEAT_PYTHON="${PY:-python3}"
if env | grep -qE '^(SNN_ARGS|FB_SPARS|NEAT_H|PRUNE_WEAK|NEAT_MODELS)='; then
  echo "unset SNN_ARGS FB_SPARS NEAT_H PRUNE_WEAK NEAT_MODELS first: the organisers' run will not have them"; exit 1
fi
rsync -a --delete --exclude __pycache__ "$L/pipeline/" "$S/pipeline/"
"$S/pipeline/run_pipeline.sh" all "$R/data/sandbox"
"$NEAT_PYTHON" "$L/tools/chip_score.py" "$S/models" "$R/data/prepared" test | tail -1
"$NEAT_PYTHON" "$C/evaluate/subm.py" --check "$S"
echo "Next (in the challenge repo): circuit simulation and power estimate, see README 'Back to the RTL'."
