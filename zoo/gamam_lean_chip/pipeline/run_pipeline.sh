#!/usr/bin/env bash
# The pipeline of the GamAM-HW design. The organisers call the two commands of submission.json from the submission
# directory, with {data_dir} pointing at their copy of data/prepared in which the test block is blanked, on a copy
# without rtl/gen/, models/ and the read-out constants, in a sandbox without network (evaluate/regenerate.sh).
#   pipeline/run_pipeline.sh train    <data_dir> [--seed N]  trains the three sessions into models/gamam_hw.json
#   pipeline/run_pipeline.sh generate <session>              writes rtl/gen/<session>/ and the session's read-out
#                                                            constants into submission.json
#   pipeline/run_pipeline.sh all      <data_dir> [--seed N]  both, for the three sessions
# Needs Python with numpy and PyTorch (NEAT_PYTHON, else python3). The environment lines are those of the
# challenge's starter design (submission_template/), which keep the training the same on every computer with an
# Intel processor (FAQ.md).
set -euo pipefail
B="$(cd "$(dirname "$0")/.." && pwd)"
PY="${NEAT_PYTHON:-python3}"
# one thread for the linear algebra: the same sums in the same order, so the same bits on every run
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# PyTorch and the maths libraries held to the AVX2 instructions of the organisers' computer
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 MKL_ENABLE_INSTRUCTIONS=AVX2
export ONEDNN_MAX_CPU_ISA=AVX2 OPENBLAS_CORETYPE=Haswell
SESSIONS="indy_20160622_01 indy_20160630_01 indy_20170131_02"
case "${1:-}" in
  train)
    "$PY" "$B/pipeline/train.py" "${2:?usage: run_pipeline.sh train <data_dir> [--seed N]}" $SESSIONS "${@:3}" ;;
  generate)
    "$PY" "$B/pipeline/generate.py" "${2:?usage: run_pipeline.sh generate <session>}" ;;
  all)
    "$0" train "${2:?usage: run_pipeline.sh all <data_dir> [--seed N]}" "${@:3}"
    for S in $SESSIONS; do "$0" generate "$S"; done ;;
  *)
    echo "usage: $0 train <data_dir> [--seed N] | generate <session> | all <data_dir> [--seed N]"; exit 2 ;;
esac
