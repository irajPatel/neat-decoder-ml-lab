#!/usr/bin/env bash
# Smaller GamAM brains: train_small.py <H1> <H2> <seed> for each seed in parallel (about 1.1 GB each), then their
# outputs (members/ours_h<H1>x<H2>_s<seed>_<session>.npz). Environment of src/run_pipeline.sh.
# Usage: small_seeds.sh <H1> <H2> <seed> [<seed> ...]
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"; M="$R/ML_APPROACH"; PY="$R/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
H1=$1; H2=$2; shift 2
pids=()
for s in "$@"; do
  ( "$PY" "$M/research/train_small.py" "$H1" "$H2" "$s"
    "$PY" "$M/research/ours_outputs.py" "$M/research/models/gamam_h${H1}x${H2}_s$s.json" "ours_h${H1}x${H2}_s$s" "$M/research/members"
  ) > "$M/research/models/gamam_h${H1}x${H2}_s$s.log" 2>&1 & pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
for s in "$@"; do cat "$M/research/models/gamam_h${H1}x${H2}_s$s.log"; done
exit $fail
