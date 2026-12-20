#!/usr/bin/env bash
# Screening batch: runs "tag|options" entries of run_snn.sh, N at a time (default 4), then prints the summary.
# Usage: batch.sh [-n N] "tag|--opt v ..." ...
set -uo pipefail
cd "$(dirname "$0")"; N=4; [[ "$1" == -n ]] && { N=$2; shift 2; }
run() { local tag="${1%%|*}" opts="${1#*|}"; ./run_snn.sh "$tag" $opts >> runs/summary.txt 2>&1 || echo "$tag: FAILED" >> runs/summary.txt; }
for e in "$@"; do
  while (( $(jobs -rp | wc -l) >= N )); do wait -n; done
  run "$e" &
done
wait
python3 tools_summary.py
