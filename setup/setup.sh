#!/usr/bin/env bash
# Install what the lab needs. Works on a laptop (Linux, macOS, WSL) and in Google Colab.
#   setup/setup.sh           explore mode: in Colab keep its own numpy and torch; locally make .venv with the pins
#   setup/setup.sh --exact   the pinned versions (numpy 1.26.4, torch 2.2.2): needed only to reproduce a pipeline
#                            bit for bit, e.g. before a submission. In Colab, restart the session afterwards.
# Then: setup/get_data.sh
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${COLAB_RELEASE_TAG:-}" || -d /content ]]; then
  if [[ "${1:-}" == "--exact" ]]; then
    pip install -q -r "$R/requirements.txt"
    echo "Installed the pinned versions. Now: Runtime -> Restart session, then continue."
  else
    pip install -q h5py matplotlib
    echo "Colab ready (its own numpy and torch). Results can differ in the last digits from the pinned versions."
  fi
  exit 0
fi
PYV="${PYTHON:-python3.12}"; command -v "$PYV" > /dev/null || PYV=python3
"$PYV" -m venv "$R/.venv"
"$R/.venv/bin/pip" install -q --upgrade pip
"$R/.venv/bin/pip" install -q -r "$R/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cpu
echo "Ready. Use: export PY=$R/.venv/bin/python   (the scripts use \$PY, else python3)"
