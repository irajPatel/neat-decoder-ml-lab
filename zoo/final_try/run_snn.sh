#!/usr/bin/env bash
# One screening run of the spiking members: Hyper Grey's recipe on the TRAINING block only (validation scored).
# Usage: run_snn.sh <tag> [extra snn_train.py options...]      e.g. run_snn.sh base --steps 600
set -euo pipefail
F="$(cd "$(dirname "$0")" && pwd)"; R="$(dirname "$F")"; TAG="$1"; shift
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 SNN_DEVICE=cpu
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2 ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
BASE=(--seeds 801,802,803 --H 80 --k1 4,5,6 --k2 4,6,8 --steps 3000 --L 512 --chunks 11
      --fit train --recency 120000 --clamp_w --wd 3e-4 --aug 0.3)
mkdir -p "$F/runs/$TAG"
"$R/.venv/bin/python" "$F/pipeline/snn_train.py" --data "$R/data/prepared" --out "$F/runs/$TAG" "${BASE[@]}" "$@" \
  > "$F/runs/$TAG/log.txt" 2>&1
grep -E "ENSEMBLE|saved" "$F/runs/$TAG/log.txt" | sed "s/^/$TAG: /"
