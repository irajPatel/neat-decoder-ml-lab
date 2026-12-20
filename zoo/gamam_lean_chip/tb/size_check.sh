#!/usr/bin/env bash
# Quick size check (no layout): synthesize a block to sky130 cells with the OSS CAD Suite's Yosys and report the
# cells, the area and a leakage estimate (sum of the cells' leakage at the typical corner of the liberty file).
# Usage: ravi_gamam/tb/size_check.sh <top: size_l1 | neat_trunk | neat_decoder> <out dir> [session]
# Not the official flow (LibreLane's Yosys 0.62 with its own script): numbers to compare designs, not to report.
set -euo pipefail
TOP="${1:?top}"; OUT="${2:?out dir}"; S="${3:-indy_20160622_01}"
B="$(cd "$(dirname "$0")/.." && pwd)"
LIB="${PDK_ROOT:-$HOME/.ciel}/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
YOSYS="${OSS_CAD_SUITE:-$HOME/oss-cad-suite}/bin/yosys"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
FILES="$B/rtl/neat_icg.v $B/rtl/neat_trunk.v"
[[ "$TOP" == size_l1 ]] && FILES="$FILES $B/tb/size_l1.v"
[[ "$TOP" == neat_decoder ]] && FILES="$FILES $B/rtl/neat_decoder.v $B/rtl/neat_cfg.v $B/rtl/neat_ev.v $B/rtl/neat_fb.v"
cat > "$OUT/size.ys" << YS
read_liberty -lib "$LIB"
read_verilog -sv -DNEAT_SYNTH -I $B/rtl/gen/$S $FILES
hierarchy -check -top $TOP
synth -top $TOP
dfflibmap -liberty "$LIB"
abc -liberty "$LIB"
opt_clean
tee -o "$OUT/stat.json" stat -json -liberty "$LIB"
YS
(cd "$OUT" && "$YOSYS" -q -l yosys.log size.ys > /dev/null)
python3 - "$OUT/stat.json" "$LIB" "$TOP" << 'PY'
import json, re, sys
st, lib, top = json.load(open(sys.argv[1])), open(sys.argv[2]).read(), sys.argv[3]
leak = {m.group(1): float(m.group(2)) for m in
        re.finditer(r'cell \("?([\w]+)"?\)\s*\{.*?cell_leakage_power\s*:\s*([\d.eE+-]+)', lib, re.S)}
unit = re.search(r'leakage_power_unit\s*:\s*"?([\w]+)"?', lib).group(1)
d = st.get("design", {})
cells = d.get("num_cells_by_type", {})
n = sum(cells.values())
ff = sum(v for k, v in cells.items() if "df" in k)
icg = cells.get("sky130_fd_sc_hd__dlclkp_1", 0)
lk = sum(v * leak.get(k, 0.0) for k, v in cells.items())
print(f"{top}: {n} cells ({ff} flip-flops, {icg} clock gates), area {d.get('area', 0):.0f} um^2, "
      f"leakage about {lk:.0f} x {unit} (tt corner, sum of cell leakage)")
top5 = sorted(cells.items(), key=lambda kv: -kv[1])[:8]
print("  most used cells: " + ", ".join(f"{k.replace('sky130_fd_sc_hd__', '')} {v}" for k, v in top5))
PY
