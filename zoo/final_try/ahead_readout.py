#!/usr/bin/env python3
"""Anticipating read-out: refit the per-session read-out of our GamAM (train-only model) from its last hidden layer
(48 units, traces 0/3/5) to the label d bins AHEAD, y(t+d), on the training block; score on validation against y(t).
d per session chosen on validation. Diagnosis of the timing lag of indy_20160630_01."""
import json, sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(R / "ML_APPROACH" / "src")); sys.path.insert(0, str(R / "ML_APPROACH" / "research"))
import gamam_hw as g, hybrid_rate as hr
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
m = json.loads((R / "ML_APPROACH/research/models/gamam_drift_s0_aug0.35_ac0.json").read_text()); sh, fmt = m["shared"], m["fmt"]
lim = g.limits(fmt); C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "E1", "C2", "D2", "E2"))
def feats(x, sp):
    _, tr = g.golden(x, sp, sh, fmt, keep=True)
    H1 = np.clip((mm(tr["F"], C1) + D1) >> E1, 0, lim["HMAX"]); H2 = np.clip((mm(H1, C2) + D2) >> E2, 0, lim["HMAX"]).astype(np.float64)
    out = [H2]
    for k in (3, 5):
        a = 1 - 2.0 ** -k; t = np.zeros(H2.shape[1]); o = np.empty_like(H2)
        for i in range(len(H2)): t = a * t + H2[i]; o[i] = t
        out.append(o * 2.0 ** -k)
    return np.concatenate(out, 1)
def ridge(X, Y, lam=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; ym = Y.mean(0)
    w = np.linalg.solve(Z.T @ Z + lam * len(Z) * np.eye(Z.shape[1]), Z.T @ (Y - ym)); return lambda Xn: ((Xn - mu) / sd) @ w + ym
for s in hr.SESSIONS:
    spk, vel, b = g.load(R / "data" / "prepared" / f"{s}.npz"); sp = m["sessions"][s]
    Xtr, Xva = feats(spk[b["train"]], sp), feats(spk[b["val"]], sp); ytr, yva = vel[b["train"]], vel[b["val"]]
    line = []
    for d in (0, 2, 4, 6, 8):
        f = ridge(Xtr[:len(Xtr) - d] if d else Xtr, ytr[d:])          # features at t -> label at t + d
        line.append(f"d={d}: {hr.r2(f(Xva), yva):.4f}")
    print(f"{s}: validation R² of the refitted read-out, " + " | ".join(line), flush=True)
