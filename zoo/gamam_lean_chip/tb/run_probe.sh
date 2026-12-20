#!/usr/bin/env bash
# Simulates the GamAM-HW Verilog with the challenge's testbench (tb/tb_neat.v) and a probe module that writes values
# from inside the circuit (default tb/probe.v). Same compile options as the challenge's tb/run_rtl.sh, without
# its sandbox; the stream is the session's whole test block, cut to n_bins by the testbench.
# Usage: ravi_gamam/tb/run_probe.sh <session> <n_bins> <out dir> [probe.v]
# Writes <out dir>/out.txt (the testbench's result lines), probe.txt, sim.log, iverilog.log.
set -euo pipefail
TBD="$(cd "$(dirname "$0")" && pwd)"; SUB="$(dirname "$TBD")"; REPO="$(dirname "$SUB")"
S="${1:?usage: run_probe.sh <session> <n_bins> <out dir> [probe.v]}"; N="${2:?n_bins}"; OUT="${3:?out dir}"
PROBE="${4:-$TBD/probe.v}"
source "$REPO/env/env.sh" > /dev/null
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
eval "$("$NEAT_PYTHON" "$REPO/evaluate/subm.py" "$SUB/submission.json" "$S")"     # RTL_FILES INCDIR CLK_NS TOP
STREAM="$REPO/data/streams/$S/test_full.hex"
iverilog -g2012 -I "$INCDIR" -o "$OUT/probe.vvp" -DCLK_PERIOD_NS="$CLK_NS" -DN_BINS="$N" \
  -DSTREAM_HEX="\"$STREAM\"" -DOUT_FILE="\"$OUT/out.txt\"" -DLOAD_HEX="\"$INCDIR/neat_weights.hex\"" \
  -DPROBE_FILE="\"$OUT/probe.txt\"" "$REPO/tb/tb_neat.v" "${RTL_FILES[@]}" "$PROBE" 2> "$OUT/iverilog.log" \
  || { cat "$OUT/iverilog.log"; exit 1; }
(cd "$OUT" && vvp -n probe.vvp > sim.log 2>&1)
grep -E "^TB: [0-9]+ configuration|^RT:|^PASS|^FAIL|OVERRUN" "$OUT/sim.log" || true
