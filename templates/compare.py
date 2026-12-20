#!/usr/bin/env python3
"""Table of every run in results_local/ next to the references (D2 and the records). Usage: python templates/compare.py"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results_local"
print(f"{'run':30s} {'val R²':>7s}  {'µW before layout (est.)':>24s}")
print(f"{'D2 (reference, measured)':30s} {0.7888:7.4f}  {2.713:24.2f}")
for f in sorted(R.glob("*.json")):
    r = json.loads(f.read_text())
    lo, mid, hi = r["power_estimate_uW"]["before_layout"]
    q = " (quick)" if r.get("quick") else ""
    print(f"{r['name'] + q:30s} {r['val_mean']:7.4f}  {mid:10.2f} ({lo:.2f}-{hi:.2f})")
