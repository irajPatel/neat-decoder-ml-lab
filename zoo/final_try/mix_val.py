#!/usr/bin/env python3
"""Validation-only mix check (all members trained on the TRAINING block): spiking ensemble(s) (runs/<tag>/val_pred.npz)
and our GamAM (a drift-experiment model json, integer model, read-out fitted on the training block).
Usage: mix_val.py <gamam.json> <run tag> [<run tag> ...]"""
import json, sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(R / "ML_APPROACH" / "src")); sys.path.insert(0, str(R / "ML_APPROACH" / "research"))
import gamam_hw as g, hybrid_rate as hr
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
m = json.loads(Path(sys.argv[1]).read_text()); sh, fmt = m["shared"], m["fmt"]
def gam(x, sp):
    _, tr = g.golden(x, sp, sh, fmt, keep=True); return tr["out"] if "out" in tr else g.golden(x, sp, sh, fmt)
P, labs = [], []
for i, s in enumerate(hr.SESSIONS):
    spk, vel, b = g.load(R / "data" / "prepared" / f"{s}.npz"); sp = m["sessions"][s]
    aff = g.fit_affine(g.golden(spk[b["train"]], sp, sh, fmt), vel[b["train"]])
    P.append(g.apply_affine(g.golden(spk[b["val"]], sp, sh, fmt), aff)); labs.append(vel[b["val"]])
r = lambda pr: np.mean([hr.r2(pr[i], labs[i]) for i in range(3)])
print(f"GamAM alone {r(P):.4f}")
S = {t: [np.load(F / 'runs' / t / 'val_pred.npz')[f's{i}'] for i in range(3)] for t in sys.argv[2:]}
for t, sp in S.items():
    print(f"{t}: spiking alone {r(sp):.4f} | 50/50 with GamAM {r([(sp[i] + P[i]) / 2 for i in range(3)]):.4f} | "
          + " ".join(f"w{w}: {r([w * sp[i] + (1 - w) * P[i] for i in range(3)]):.4f}" for w in (0.3, 0.4, 0.6, 0.7)))
if len(S) > 1:
    allsp = [np.mean([S[t][i] for t in S], 0) for i in range(3)]
    print(f"all spiking runs averaged: {r(allsp):.4f} | 50/50 with GamAM {r([(allsp[i] + P[i]) / 2 for i in range(3)]):.4f}")
