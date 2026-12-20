#!/usr/bin/env bash
# Training recipes for the NumPy trainer: each recipe on the given seeds, two trainings at a time, then scored.
# Usage: np_recipes.sh "<tag> <key=value ...>" ... -- <seed> [<seed> ...]
set -uo pipefail
cd "$(dirname "$0")"
R="$(cd ../.. && pwd)"; PY="$R/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
recipes=(); while [[ "$1" != "--" ]]; do recipes+=("$1"); shift; done; shift; seeds=("$@")
jobs=(); for r in "${recipes[@]}"; do for s in "${seeds[@]}"; do jobs+=("$r|$s"); done; done
one() { local r="${1%|*}" s="${1#*|}"; set -- $r; local tag=$1; shift
        "$PY" np_train.py "$tag" "$s" 8 "$@" > "models/gamam_${tag}_s$s.log" 2>&1 || echo "$tag seed $s FAILED"; }
for ((i = 0; i < ${#jobs[@]}; i += 2)); do
  one "${jobs[i]}" & p=$!
  [[ -n "${jobs[i+1]:-}" ]] && one "${jobs[i+1]}"
  wait $p
done
files=(); for j in "${jobs[@]}"; do r="${j%|*}"; s="${j#*|}"; set -- $r; cat "models/gamam_$1_s$s.log"; files+=("models/gamam_$1_s$s.json"); done
"$PY" np_seed_score.py 2,1 "${files[@]}"
