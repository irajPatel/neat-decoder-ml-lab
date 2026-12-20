#!/usr/bin/env bash
# A local stand-in for the challenge's synthesis-view check (tb/run_rtl.sh ... --synth-view): the same Yosys script
# (the circuit as the synthesis reads it, NEAT_SYNTH defined, clock gates as sky130 cells, not mapped to cells) and
# the same testbench, but with the Yosys of the OSS CAD Suite instead of LibreLane's (no `nix develop`, no network)
# and without the sandbox. The official check stays tb/run_rtl.sh --synth-view.
# Usage: ravi_gamam/tb/run_synth_view_local.sh <session> <n_bins> <out dir>
# Writes <out dir>/synth_view.v, out.txt, sim.log; compare out.txt with the RTL run's.
set -euo pipefail
TBD="$(cd "$(dirname "$0")" && pwd)"; SUB="$(dirname "$TBD")"; REPO="$(dirname "$SUB")"
S="${1:?usage: run_synth_view_local.sh <session> <n_bins> <out dir>}"; N="${2:?n_bins}"; OUT="${3:?out dir}"
source "$REPO/env/env.sh" > /dev/null
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
eval "$("$NEAT_PYTHON" "$REPO/evaluate/subm.py" "$SUB/submission.json" "$S")"     # RTL_FILES INCDIR CLK_NS TOP
LIB=sky130_fd_sc_hd
LIBERTY="$PDK_ROOT/$PDK/libs.ref/$LIB/lib/${LIB}__tt_025C_1v80.lib"
MODELS="$PDK_ROOT/$PDK/libs.ref/$LIB/verilog"
DEFINES="-DNEAT_SYNTH -DPDK_${PDK//-/_} -DSCL_$LIB -D__librelane__ -D__pnr__"
quote() { local f; for f in "$@"; do printf ' "%s"' "$f"; done; }
{
  echo "read_liberty -lib$(quote "$LIBERTY")"
  echo "read_verilog -sv $DEFINES -I $INCDIR$(quote "${RTL_FILES[@]}")"
  echo "hierarchy -check -top $TOP"
  echo "proc -noopt"
  echo "chtype -map \$eqx \$eq -map \$nex \$ne"
  echo "memory_collect"
  echo "memory_map r:WR_PORTS>0"
  echo "opt_clean"
  echo "setattr -unset init"
  echo "write_verilog -noattr synth_view.v"
} > "$OUT/synth_view.ys"
(cd "$OUT" && "$OSS_CAD_SUITE/bin/yosys" -q -l yosys.log synth_view.ys > yosys.out 2>&1) ||
  { echo "Yosys could not elaborate the design (see $OUT/yosys.log)"; tail -n 5 "$OUT/yosys.log"; exit 1; }
if grep -n -E '\$(display|write|strobe|monitor|fwrite|fdisplay|finish|stop)\b' "$OUT/synth_view.v"; then
  echo "FAIL: the synthesis view prints or stops the simulation"; exit 1
fi
STREAM="$REPO/data/streams/$S/test_full.hex"
iverilog -g2012 -I "$INCDIR" -o "$OUT/sim.vvp" -DCLK_PERIOD_NS="$CLK_NS" -DN_BINS="$N" -DFUNCTIONAL -DUNIT_DELAY= \
  -DSTREAM_HEX="\"$STREAM\"" -DOUT_FILE="\"$OUT/out.txt\"" -DLOAD_HEX="\"$INCDIR/neat_weights.hex\"" \
  "$REPO/tb/tb_neat.v" "$MODELS/primitives.v" "$MODELS/$LIB.v" "$OUT/synth_view.v" 2> "$OUT/iverilog.log" \
  || { tail -n 20 "$OUT/iverilog.log"; exit 1; }
(cd "$OUT" && vvp -n sim.vvp > sim.log 2>&1)
grep -E "^TB: [0-9]+ configuration|^RT:|^PASS|^FAIL|OVERRUN" "$OUT/sim.log" || true
