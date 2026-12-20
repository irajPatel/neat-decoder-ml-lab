#!/usr/bin/env bash
# NumPy-trained GamAM: train (np_train.py) then score (thrifty_eval.py), in the pipeline's environment.
# Usage: np_run.sh <tag> <seed> [f_bits] [dead-band settings, e.g. "0,0 2,1"]
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"; M="$R/ML_APPROACH"; PY="$R/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
"$PY" "$M/research/np_train.py" "$1" "$2" "${3:-8}" ${EXTRA:-}
[[ "${NOEVAL:-0}" == 1 ]] || "$PY" "$M/research/thrifty_eval.py" "$M/research/models/gamam_$1_s$2.json" "$1_s$2" ${4:-0,0 2,1 4,2}
