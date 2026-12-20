#!/usr/bin/env python3
"""Lead correction against a late decoder: p'(t) = p(t) + c * (p(t) - p(t - k)), causal, one (c, k) per session (a
per-session constant loaded through the configuration port). c and k are chosen on VALIDATION (train-only models);
then applied once to the test team."""
import json, sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(R / "ML_APPROACH" / "src")); sys.path.insert(0, str(R / "ML_APPROACH" / "research" / "ootb"))
import gamam_hw as g
from common import members_test, load, r2, SESSIONS
def lead(p, c, k):
    q = p.copy(); q[k:] = p[k:] + c * (p[k:] - p[:-k]); return q
m = json.loads((R / "ML_APPROACH/research/models/gamam_drift_s0_aug0.35_ac0.json").read_text())
jd, sn1, ours = members_test()
sp_te = [np.load(F / "runs/final_B_trval/test_pred.npz")[f"s{i}"] for i in range(3)]
grid = [(c, k) for k in (2, 4, 8, 16) for c in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)]
tot0, tot1 = [], []
for i, s in enumerate(SESSIONS):
    x, y, b = load(s); xb = x > 0; sp = m["sessions"][s]
    aff = g.fit_affine(g.golden(xb[b["train"]], sp, m["shared"], m["fmt"]), y[b["train"]])
    pv = (g.apply_affine(g.golden(xb[b["val"]], sp, m["shared"], m["fmt"]), aff) + np.load(F / "runs/f3k_H128_aug15_A/val_pred.npz")[f"s{i}"]) / 2
    sc = {ck: r2(lead(pv, *ck), y[b["val"]]) for ck in grid}
    best = max(sc, key=sc.get)
    pt = (sp_te[i] + ours[i] + jd[i]) / 3; yt = y[b["test"]]
    tot0.append(r2(pt, yt)); tot1.append(r2(lead(pt, *best), yt))
    print(f"{s}: val {sc[(0.0, 2)]:.4f} -> {sc[best]:.4f} with c={best[0]} k={best[1]} | TEST team {tot0[-1]:.4f} -> {tot1[-1]:.4f}")
print(f"mean TEST team {np.mean(tot0):.4f} -> {np.mean(tot1):.4f}")
