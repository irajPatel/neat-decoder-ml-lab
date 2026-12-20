#!/usr/bin/env python3
"""Why is indy_20160630_01 stuck at about 0.70? Diagnosis only (no model is trained or chosen here).
Team = our spiking 3x128 (final_B, train+val) + our GamAM (train+val) + J.d'Arc (published), equal thirds."""
import sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(R / "ML_APPROACH" / "research" / "ootb"))
from common import members_test, load, r2, SESSIONS
jd, sn1, ours = members_test()
sp = [np.load(F / "runs" / "final_B_trval" / "test_pred.npz")[f"s{i}"] for i in range(3)]
team = [(sp[i] + ours[i] + jd[i]) / 3 for i in range(3)]
def r2ax(p, y): return [1 - ((p[:, a] - y[:, a]) ** 2).sum() / ((y[:, a] - y[:, a].mean()) ** 2).sum() for a in range(2)]
for i, s in enumerate(SESSIONS):
    x, y, b = load(s); yt = y[b["test"]]; p = team[i]
    print(f"\n=== {s}: team test R² {r2(p, yt):.3f}  per axis x {r2ax(p, yt)[0]:.3f} y {r2ax(p, yt)[1]:.3f}")
    # 1. behaviour: speed and spread per block
    for blk in ("train", "val", "test"):
        v = y[b[blk]]; print(f"  {blk:5s} vel sd x {v[:, 0].std():.3f} y {v[:, 1].std():.3f}  mean x {v[:, 0].mean():+.3f} y {v[:, 1].mean():+.3f}  "
                              f"speed med {np.median(np.hypot(*v.T)):.3f}  events/bin {x[b[blk]].sum(1).mean():.2f}")
    # 2. per window of the test block: R² per axis, label spread, best gain and offset (oracle, diagnosis only), lag
    n = len(yt); E = np.linspace(0, n, 7).astype(int)
    for w in range(6):
        sl = slice(E[w], E[w + 1]); pw, yw = p[sl], yt[sl]
        g = [np.polyfit(pw[:, a], yw[:, a], 1) for a in range(2)]
        lagbest = []
        for a in range(2):
            cc = [np.corrcoef(pw[max(0, -L):len(pw) - max(0, L), a], yw[max(0, L):len(yw) - max(0, -L), a])[0, 1] for L in range(-25, 26, 5)]
            lagbest.append(range(-25, 26, 5)[int(np.argmax(cc))])
        print(f"  win {w}: R² x {r2ax(pw, yw)[0]:.3f} y {r2ax(pw, yw)[1]:.3f} | label sd x {yw[:, 0].std():.3f} y {yw[:, 1].std():.3f} | "
              f"best gain x {g[0][0]:.2f} y {g[1][0]:.2f} | best lag (bins, + = pred late) x {lagbest[0]} y {lagbest[1]} | events/bin {x[b['test']][sl].sum(1).mean():.2f}")
    # 3. channels: firing rate in train vs test, biggest changes
    rtr, rte = x[b["train"]].mean(0), x[b["test"]].mean(0); rva = x[b["val"]].mean(0)
    ch = np.argsort(-np.abs(rte - rtr))[:8]
    print(f"  channels: active in train {int((rtr > 0.001).sum())}, in test {int((rte > 0.001).sum())}; "
          f"rate change test vs train: median {np.median(np.abs(rte - rtr) / (rtr + 1e-4)) * 100:.0f} %, >50 %: {int(((np.abs(rte - rtr) / (rtr + 1e-4)) > 0.5).sum())} channels")
    print("  biggest changes (channel: train -> val -> test, spikes/bin): " + ", ".join(f"{c}: {rtr[c]:.3f}->{rva[c]:.3f}->{rte[c]:.3f}" for c in ch))
