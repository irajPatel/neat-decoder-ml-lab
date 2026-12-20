#!/usr/bin/env bash
# Re-train J.d'Arc's GamAM-MLP (submissions/jdarc_1, Apache-2.0) with other seeds, each in its own copy
# (jdarc_retrain/s<seed>/: SEED edited in pipeline/train.py), with that pipeline's environment; then its generate step
# and our exact rebuild (jdarc_rebuild.py): members/jdarc_s<seed>_<session>.npz
# Memory: one run peaks above 3.5 GB in its last fitting step; on a 7.5 GB machine run one seed at a time.
# Usage: jdarc_retrain.sh <seed> [<seed> ...]
set -euo pipefail
R="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$R/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
SESSIONS="indy_20160622_01 indy_20160630_01 indy_20170131_02"
one() {
  local D="$R/ML_APPROACH/research/jdarc_retrain/s$1"
  "$PY" "$D/pipeline/train.py" "$R/data/prepared" $SESSIONS > "$D/train.log" 2>&1
  for S in $SESSIONS; do "$PY" "$D/pipeline/generate.py" "$S" >> "$D/train.log" 2>&1; done
  JDARC_SUB="$D" JDARC_TAG="jdarc_s$1" "$PY" "$R/ML_APPROACH/research/jdarc_rebuild.py" \
      "$R/ML_APPROACH/research/members" >> "$D/train.log" 2>&1
}
pids=()
for s in "$@"; do one "$s" & pids+=($!); done
fail=0
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "seed ${@:$((i + 1)):1} FAILED"; fail=1; }; done
for s in "$@"; do tail -n 3 "$R/ML_APPROACH/research/jdarc_retrain/s$s/train.log"; done
exit $fail
