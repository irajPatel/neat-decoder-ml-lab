#!/usr/bin/env bash
# Power ESTIMATE before place and route, with the challenge's own tools wherever possible:
#   1. the netlist of the official synthesis (SYNTH_ONLY=1 flow/harden.sh ...: LibreLane's Yosys, sky130 cells);
#   2. flow/gls.sh --zero-delay: the gate-level simulation of that netlist on the first n bins of the power window,
#      with the official toggle counter (no cell delays: glitches are not seen);
#   3. flow/tools/toggles_to_activity.py, then OpenSTA (ravi_gamam/tb/power_est_sta.tcl = the official power_sta.tcl
#      without SPEF, wire capacitance from a liberty wire-load model);
#   4. flow/tools/root_clock_correction.py: the clock is stopped between bins, as in flow/power.sh.
# NOT in this number (they come with place and route): clock-tree buffers, the buffers on long wires, hold delay
# cells, real wire capacitance, glitches. In the challenge's baseline these were about 40 % of the total (TIPS.md).
# Usage: ravi_gamam/tb/power_estimate.sh <synth work dir> <session> <n_bins> <out dir> [WLM: Small|Medium|Large|none]
# PE_SUB=<submission dir> estimates another design (default: ravi_gamam), from its own SYNTH_ONLY netlist.
set -euo pipefail
TBD="$(cd "$(dirname "$0")" && pwd)"; REPO="$(dirname "$(dirname "$TBD")")"; F="$REPO/flow"
SUB="$(cd "${PE_SUB:-$(dirname "$TBD")}" && pwd)"   # PE_SUB: another submission (a reference design)
SYN="$(cd "${1:?synth work dir}" && pwd)"; S="${2:?session}"; NB="${3:?n_bins}"; OUT="${4:?out dir}"; WLM="${5:-Small}"
source "$REPO/env/env.sh" > /dev/null
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
NL="$(ls "$SYN"/runs/synth/*-yosys-synthesis/neat_decoder.nl.v | head -n 1)"
echo "==> netlist $NL"

# a run folder in the layout that flow/gls.sh reads; the SDF and SPEF are empty (zero-delay simulation, no wires)
RUN="$OUT/run"; mkdir -p "$RUN/final/nl" "$RUN/final/sdf/nom_tt_025C_1v80" "$RUN/final/spef/nom"
cp "$NL" "$RUN/final/nl/neat_decoder.nl.v"
printf '(DELAYFILE\n (SDFVERSION "3.0")\n (DESIGN "neat_decoder")\n (TIMESCALE 1ns)\n)\n' \
  > "$RUN/final/sdf/nom_tt_025C_1v80/neat_decoder.sdf"
printf '*SPEF "IEEE 1481-1998"\n*DESIGN "neat_decoder"\n' > "$RUN/final/spef/nom/neat_decoder.nom.spef"

STREAM="$REPO/data/streams/$S/test_w5000.hex"
if [[ -s "$OUT/gls/rt.json" && -s "$OUT/gls/toggles.tsv" ]]; then
  echo "==> reusing the gate-level simulation in $OUT/gls"
else
  "$F/gls.sh" "$RUN" "$SUB" "$S" "$STREAM" "$OUT/gls" "$NB" --zero-delay
fi
CLK_NS=200
echo "==> activities"
"$NEAT_PYTHON" "$F/tools/toggles_to_activity.py" "$OUT/gls/toggles.tsv" --scope tb_neat/u_dut --period-s "${CLK_NS}e-9" \
  -o "$OUT/activity.tcl" --summary "$OUT/activity_summary.json"
sed -E 's/^(__(pin|top)_act \{[^}]*\}) [^ ]+ /\1 0 /' "$OUT/activity.tcl" > "$OUT/activity_clock.tcl"

sta() {   # <out dir> <activity tcl>
  mkdir -p "$1"
  env TOP=neat_decoder NETLIST="$OUT/gls/design.nl.v" PERIOD_NS="$CLK_NS" OUT="$1" ACT_TCL="$2" WLM="$WLM" \
    LIB_SC="$PDK_ROOT/$PDK/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib" \
    nix --extra-experimental-features "nix-command flakes" develop --accept-flake-config "$LIBRELANE_ROOT" -c \
    sta -no_splash -exit "$TBD/power_est_sta.tcl" > "$1/sta.log" 2>&1 || { tail -n 20 "$1/sta.log"; exit 1; }
}
echo "==> OpenSTA, measured activities (wire-load model $WLM)"
sta "$OUT/sta" "$OUT/activity.tcl"
echo "==> OpenSTA, the clock alone (for the root-clock correction)"
sta "$OUT/sta_clock" "$OUT/activity_clock.tcl"
DUTY=$("$NEAT_PYTHON" -c "import json; r = json.load(open('$OUT/gls/rt.json')); print(r['clk_cycles_in_window'] * $CLK_NS / r['window_ns'])")
"$NEAT_PYTHON" "$F/tools/root_clock_correction.py" "$OUT/gls/design.nl.v" clk "$DUTY" "$OUT/sta" "$OUT/sta_clock" \
  -o "$OUT/root_clock_correction.json" > /dev/null
"$NEAT_PYTHON" - "$OUT/root_clock_correction.json" "$OUT/gls/rt.json" "$OUT/sta/power_vcd.rpt" "$OUT/estimate.json" \
    "$DUTY" "$WLM" <<'PY'
import json, sys
corr, rt = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
t = corr["corrected"]
groups = {f[0].lower(): float(f[4]) * 1e6 for f in (l.split() for l in open(sys.argv[3]))
          if len(f) == 6 and f[0] in ("Sequential", "Combinational", "Clock", "Macro")}
est = {"p_total_uW": t["total"] * 1e6, "p_leak_uW": t["leakage"] * 1e6, "p_dyn_uW": (t["total"] - t["leakage"]) * 1e6,
       "root_clock_removed_uW": corr["removed_W"] * 1e6, "sta_groups_uW": groups, "clock_duty": float(sys.argv[5]),
       "bins": rt["bins"], "events": rt["events"], "wire_load_model": sys.argv[6],
       "note": "synthesised netlist, zero-delay simulation, no clock tree, no wires beyond the wire-load model, "
               "no hold cells: place and route adds to this"}
json.dump(est, open(sys.argv[4], "w"), indent=1)
print(f"ESTIMATE (before place and route): {est['p_total_uW']:.3f} µW = leakage {est['p_leak_uW']:.3f} + dynamic "
      f"{est['p_dyn_uW']:.3f}; groups before the root-clock correction {groups}")
PY
