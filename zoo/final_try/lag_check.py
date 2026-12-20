#!/usr/bin/env python3
"""Timing check: R² when the prediction is compared with the label d bins EARLIER (d > 0: the prediction is late by d
bins) or later (d < 0). Diagnosis only. Validation: train-only spiking run f3k_H128_aug15_A + train-only GamAM; test:
the team. Prints R² per axis for d = -10..+10."""
import json, sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(R / "ML_APPROACH" / "src")); sys.path.insert(0, str(R / "ML_APPROACH" / "research" / "ootb"))
import gamam_hw as g
from common import members_test, load, SESSIONS
def r2ax(p, y): return np.array([1 - ((p[:, a] - y[:, a]) ** 2).sum() / ((y[:, a] - y[:, a].mean()) ** 2).sum() for a in range(2)])
def shifted(p, y, d):   # pair p[t] with y[t - d]
    return (p[d:], y[:len(y) - d]) if d >= 0 else (p[:d], y[-d:])
m = json.loads((R / "ML_APPROACH/research/models/gamam_drift_s0_aug0.35_ac0.json").read_text())
jd, sn1, ours = members_test()
sp_te = [np.load(F / "runs/final_B_trval/test_pred.npz")[f"s{i}"] for i in range(3)]
for i, s in enumerate(SESSIONS):
    x, y, b = load(s); xb = x > 0; sp = m["sessions"][s]
    aff = g.fit_affine(g.golden(xb[b["train"]], sp, m["shared"], m["fmt"]), y[b["train"]])
    gv = g.apply_affine(g.golden(xb[b["val"]], sp, m["shared"], m["fmt"]), aff)
    sv = np.load(F / "runs/f3k_H128_aug15_A/val_pred.npz")[f"s{i}"]
    for name, p, yy in (("val  (train-only models)", (gv + sv) / 2, y[b["val"]]), ("test (team)", (sp_te[i] + ours[i] + jd[i]) / 3, y[b["test"]])):
        res = {d: r2ax(*shifted(p, yy, d)) for d in range(-10, 11)}
        bx = max(res, key=lambda d: res[d][0]); by = max(res, key=lambda d: res[d][1])
        print(f"{s} {name}: at d=0 x {res[0][0]:.3f} y {res[0][1]:.3f} | best x d={bx:+d} {res[bx][0]:.3f} | best y d={by:+d} {res[by][1]:.3f}")
