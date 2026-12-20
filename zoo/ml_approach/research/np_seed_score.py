#!/usr/bin/env python3
"""Score trained GamAM models for the planned mix, with the lean chip's dead-band (th_f, th_h) and read-out constants
refitted on train + validation (as ravi_gamam_lean): test R² alone; the smarter mix J.d'Arc 0.40 + one spiking net
0.20 + ours 0.40 (6 re-trained single nets: mean, min, how many beat 0.772506); the equal mix with 2 spiking nets.
Usage: np_seed_score.py <th_f,th_h> <model.json> [<model.json> ...]     appends to lean/np_seeds.tsv"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "research"))
import gamam_hw as g, hybrid_rate as hr
th = tuple(int(v) for v in sys.argv[1].split(","))
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
def deadband(V, t):
    if t == 0: return V
    out, cur = np.empty_like(V), np.zeros(V.shape[1], V.dtype)
    for i in range(len(V)):
        u = np.abs(V[i] - cur) > t; cur[u] = V[i][u]; out[i] = cur
    return out
X = {}
for s in hr.SESSIONS:
    spk, vel, b = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz")
    X[s] = (spk[np.concatenate([b["train"], b["val"]])], vel[np.concatenate([b["train"], b["val"]])], spk[b["test"]], vel[b["test"]].astype(float))
jd = hr.preds("jdarc_1"); single, pair = {}, {}
for i, s in enumerate(hr.SESSIONS):
    z = np.load(ROOT / "research" / "snn_retrain" / f"test_{s}.npz")
    for k, n in enumerate(z["sets"]):
        d = single if "," not in str(n) else pair if str(n).count(",") == 1 else None
        if d is not None: d.setdefault(str(n), [None] * 3)[i] = z["Y"][:, k] * z["a"][k] + z["b"][k]
tsv = ROOT / "research" / "lean" / "np_seeds.tsv"
for path in sys.argv[2:]:
    m = json.loads(Path(path).read_text()); sh, fmt = m["shared"], m["fmt"]; lim = g.limits(fmt)
    SH, C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("SH", "C1", "D1", "E1", "C2", "D2", "E2"))
    def run(x, sp):
        _, tr = g.golden(x, sp, sh, fmt, keep=True)
        H1 = np.clip((mm(deadband(tr["F"], th[0]), C1) + D1) >> E1, 0, lim["HMAX"])
        H2 = np.clip((mm(deadband(H1, th[1]), C2) + D2) >> E2, 0, lim["HMAX"])
        return mm(H2, np.asarray(sp["R"], dtype=np.int64))
    preds = []
    for s in hr.SESSIONS:
        sp = m["sessions"][s]
        aff = g.fit_affine(run(X[s][0], sp), X[s][1]); preds.append(g.apply_affine(run(X[s][2], sp), aff))
    labs = [X[s][3] for s in hr.SESSIONS]
    alone = np.mean([hr.r2(preds[i], labs[i]) for i in range(3)])
    smart = np.array([np.mean([hr.r2(0.4 * jd[i] + 0.2 * single[n][i] + 0.4 * preds[i], labs[i]) for i in range(3)]) for n in single])
    eq2 = np.array([np.mean([hr.r2((jd[i] + pair[n][i] + preds[i]) / 3, labs[i]) for i in range(3)]) for n in pair])
    line = (f"{Path(path).stem}\tth {th}\talone {alone:.4f}\tsmart-1net mean {smart.mean():.4f} min {smart.min():.4f} "
            f"beat {int((smart >= hr.TARGET).sum())}/6\tequal-2net mean {eq2.mean():.4f} beat {int((eq2 >= hr.TARGET).sum())}/15")
    print(line, flush=True)
    with open(tsv, "a") as f: f.write(line + "\n")
