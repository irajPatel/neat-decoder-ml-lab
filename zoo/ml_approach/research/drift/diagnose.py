#!/usr/bin/env python3
"""Drift, step 1: what changes over a session? No training, no fitting on test labels except the clearly marked
'oracle' rows, which only DIAGNOSE (they are not a method).
Per session, in windows of the validation and test blocks (the later 40 % of the recording):
  - the firing: mean events per bin, and how different each window's per-channel rates are from the training block;
  - the labels: velocity spread (R² depends on it);
  - R² of three trained decoders (ours seed 0, J.d'Arc, MASIHA's spiking nets) with their own read-out constants;
  - oracle 1: the same predictions with a fresh offset per window (how much is a slow bias);
  - oracle 2: fresh offset and gain per window (bias + scale).
Usage: drift/diagnose.py   (writes drift/diagnose.txt)"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "research"))
import gamam_hw as g, hybrid_rate as hr
NW = 6
out = []
def say(t=""):
    print(t, flush=True); out.append(t)
def r2(p, y): return hr.r2(p, y)
for s in hr.SESSIONS:
    spk, vel, b = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz")
    rate_tr = spk[b["train"]].mean(0)
    say(f"\n=== {s}: training rate {rate_tr.sum():.2f} events/bin")
    mem = {}
    for name in ("ours_s0", "jdarc_1", "masiha_1"):
        z = np.load(ROOT / "research" / "members" / f"{name}_{s}.npz")
        mem[name] = {blk: z[blk] * z["a"] + z["b"] for blk in ("val", "test")}
    say(f"{'window':>12s} {'events/bin':>10s} {'rate change':>11s} {'vel spread':>10s} | "
        + " | ".join(f"{n:>8s} R² (+offset, +gain)" for n in mem))
    for blk in ("val", "test"):
        idx = b[blk]; edges = np.linspace(0, len(idx), NW // 2 + 1).astype(int) if blk == "val" else np.linspace(0, len(idx), NW + 1).astype(int)
        for w in range(len(edges) - 1):
            sl = slice(edges[w], edges[w + 1]); ii = idx[sl]
            rate = spk[ii].mean(0)
            change = np.abs(rate - rate_tr).sum() / rate_tr.sum()          # share of the firing that moved between channels/levels
            y = vel[ii]
            cells = []
            for n, p in mem.items():
                pr = p[blk][sl]
                base = r2(pr, y)
                off = r2(pr - pr.mean(0) + y.mean(0), y)                    # oracle: fresh offset
                gain = np.empty_like(pr)
                for a in range(2):
                    A = np.stack([pr[:, a], np.ones(len(pr))], 1); gain[:, a] = A @ np.linalg.lstsq(A, y[:, a], rcond=None)[0]
                cells.append(f"{base:6.3f} ({off:6.3f}, {r2(gain, y):6.3f})")
            say(f"{blk + ' ' + str(w + 1):>12s} {rate.sum():10.2f} {change * 100:10.1f}% {y.std(0).mean():10.4f} | " + " | ".join(cells))
(Path(__file__).parent / "diagnose.txt").write_text("\n".join(out) + "\n")
