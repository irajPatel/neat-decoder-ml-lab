#!/usr/bin/env bash
# NumPy seed search: train the given seeds two at a time (about 1.1 GB and 3 min each), then score them one by one.
# Usage: np_seeds.sh <seed> [<seed> ...]
set -uo pipefail
cd "$(dirname "$0")"
run() { NOEVAL=1 ./np_run.sh np "$1" > "models/gamam_np_s$1.log" 2>&1 || echo "seed $1 FAILED"; }
seeds=("$@")
for ((i = 0; i < ${#seeds[@]}; i += 2)); do
  run "${seeds[i]}" & p=$!
  [[ -n "${seeds[i+1]:-}" ]] && run "${seeds[i+1]}"
  wait $p
done
for s in "${seeds[@]}"; do cat "models/gamam_np_s$s.log"; done
files=(); for s in "${seeds[@]}"; do files+=("models/gamam_np_s$s.json"); done
../../.venv/bin/python np_seed_score.py 2,1 "${files[@]}"
