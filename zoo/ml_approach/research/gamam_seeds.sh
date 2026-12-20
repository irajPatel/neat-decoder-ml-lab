#!/usr/bin/env bash
# More seeds of our GamAM-HW with the chip's recipe and the environment of src/run_pipeline.sh
# (train_variant.py ref <seed>: the calls of src/train.py, written to models/gamam_ref_s<seed>.json, never to the
# chip's model), then their outputs on val and test: members/ours_s<seed>_<session>.npz.
# With --no-outputs only the training (used to check that seed 1 reproduces models/seeds/gamam_hw_seed1.json).
# Usage: gamam_seeds.sh [--no-outputs] <seed> [<seed> ...]
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
M="$R/ML_APPROACH"
PY="$R/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
OUT=1; [ "${1:-}" = "--no-outputs" ] && { OUT=0; shift; }
for s in "$@"; do
  ( "$PY" "$M/research/train_variant.py" ref "$s"
    [ $OUT = 1 ] && "$PY" "$M/research/ours_outputs.py" "$M/research/models/gamam_ref_s$s.json" "ours_s$s" "$M/research/members"
    true ) > "$M/research/models/gamam_ref_s$s.log" 2>&1 &
done
wait
for s in "$@"; do tail -n 4 "$M/research/models/gamam_ref_s$s.log"; done
