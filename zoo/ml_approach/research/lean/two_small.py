#!/usr/bin/env python3
"""Mix J.d'Arc (published) + 2 spiking nets (15 re-trained pairs) + ONE or TWO of our GamAMs, lean dead-band (2,1),
our read-out constants fitted on train + validation. Equal weights per member; 'ours as one' = our nets averaged
first, then one member of three. Usage: two_small.py <model.json> [<model.json> ...]"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "research"))
import gamam_hw as g, hybrid_rate as hr
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
def db(V, t):
    o, cur = np.empty_like(V), np.zeros(V.shape[1], V.dtype)
    for i in range(len(V)):
        u = np.abs(V[i] - cur) > t; cur[u] = V[i][u]; o[i] = cur
    return o
def run(m, x, s):
    sh, fmt = m["shared"], m["fmt"]; lim = g.limits(fmt); sp = m["sessions"][s]
    C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "E1", "C2", "D2", "E2"))
    _, tr = g.golden(x, sp, sh, fmt, keep=True)
    H1 = np.clip((mm(db(tr["F"], 2), C1) + D1) >> E1, 0, lim["HMAX"]); H2 = np.clip((mm(db(H1, 1), C2) + D2) >> E2, 0, lim["HMAX"])
    return mm(H2, np.asarray(sp["R"], dtype=np.int64))
jd = hr.preds("jdarc_1"); pair = {}
for i, s in enumerate(hr.SESSIONS):
    z = np.load(ROOT / "research" / "snn_retrain" / f"test_{s}.npz")
    for k, n in enumerate(z["sets"]):
        if str(n).count(",") == 1: pair.setdefault(str(n), [None] * 3)[i] = z["Y"][:, k] * z["a"][k] + z["b"][k]
P, labs = {}, []
for i, s in enumerate(hr.SESSIONS):
    spk, vel, b = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz"); tv = np.concatenate([b["train"], b["val"]])
    labs.append(vel[b["test"]])
    for p in sys.argv[1:]:
        m = json.loads(Path(p).read_text())
        P.setdefault(Path(p).stem, []).append(g.apply_affine(run(m, spk[b["test"]], s), g.fit_affine(run(m, spk[tv], s), vel[tv])))
names = list(P)
def rep(label, ours):
    r_one = np.array([np.mean([hr.r2((jd[i] + pair[n][i] + np.mean([P[o][i] for o in ours], 0)) / 3, labs[i]) for i in range(3)]) for n in pair])
    r_eq = np.array([np.mean([hr.r2((jd[i] + pair[n][i] + sum(P[o][i] for o in ours)) / (2 + len(ours)), labs[i]) for i in range(3)]) for n in pair])
    print(f"{label:40s} ours-as-one {r_one.mean():.4f} (pass {int((r_one >= hr.TARGET).sum())}/15)   "
          f"equal-per-net {r_eq.mean():.4f} (pass {int((r_eq >= hr.TARGET).sum())}/15)", flush=True)
for o in names: rep(o, [o])
for a in range(len(names)):
    for c in range(a + 1, len(names)): rep(names[a] + " + " + names[c], [names[a], names[c]])
