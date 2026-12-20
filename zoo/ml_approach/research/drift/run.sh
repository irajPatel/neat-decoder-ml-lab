#!/usr/bin/env bash
# Drift experiments, two at a time: drift/run.sh "<args of exp.py>" ...
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_CORETYPE=Haswell
PY=../../.venv/bin/python; a=("$@")
for ((i = 0; i < ${#a[@]}; i += 2)); do
  $PY drift/exp.py ${a[i]} > "drift/log_$i.txt" 2>&1 & p=$!
  [[ -n "${a[i+1]:-}" ]] && $PY drift/exp.py ${a[i+1]} > "drift/log_$((i+1)).txt" 2>&1
  wait $p
done
cat drift/exp.tsv
