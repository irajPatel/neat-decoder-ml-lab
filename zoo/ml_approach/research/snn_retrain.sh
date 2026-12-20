#!/usr/bin/env bash
# Train single MASIHA-type SNN members (submissions/masiha_1, Apache-2.0) with that pipeline's exact options and
# environment, one member per seed, in parallel (one CPU thread each). Output: ML_APPROACH/research/snn_retrain/raw/s<seed>/
# Usage: snn_retrain.sh <seed> [<seed> ...]
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
B="$R/submissions/masiha_1"
PY="$R/.venv/bin/python"
OUT="$R/ML_APPROACH/research/snn_retrain/raw"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
for s in "$@"; do
  mkdir -p "$OUT/s$s"
  "$PY" "$B/pipeline/snn_train.py" --data "$R/data/prepared" --out "$OUT/s$s" --seeds "$s" \
      --H 96 --k1 4,5,6 --k2 4,6,8 --steps 3000 --w_step 16 --sparsity 0.75 > "$OUT/s$s/train.log" 2>&1 &
done
wait
for s in "$@"; do tail -n 3 "$OUT/s$s/train.log"; done
