#!/usr/bin/env python3
"""No-limits ceiling test: how much accuracy do the spikes hold, without chip limits?

Features: each electrode's spikes through causal leaky filters of 7 time scales (alpha = 2^-k, k = 1..7), run from
the start of the session (no look-ahead). Fitted on the training block only, scored on the validation block (the
test block is never read). Settings (ridge penalty, network epoch) are picked on validation, so the numbers are a
slightly optimistic ceiling, which is what this test wants to know.
  1. ridge: a linear read-out per session;
  2. mlp: a float network 672 -> 512 -> 256 (ReLU, dropout), shared by the sessions, one linear head per session;
  3. mixes with the spiking model's validation predictions (runs/<tag>/val_pred.npz).
Training rows: the last 200 000 bins of each training block, every 2nd bin (RAM about 1.3 GB).
Usage: ceiling.py [spiking run tags ...]
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

F = Path(__file__).resolve().parent
DATA = F.parent / "data" / "prepared"
SESSIONS = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]
KS = range(1, 8)
torch.manual_seed(0); np.random.seed(0)


def r2(p, y):
    return float(np.mean([1 - ((y[:, c] - p[:, c]) ** 2).sum() / ((y[:, c] - y[:, c].mean()) ** 2).sum()
                          for c in range(2)]))


def features(x):
    """x (T, 96) float32 spikes -> (T, 96 * len(KS)) causal leaky traces."""
    T = len(x); out = np.empty((T, 96 * len(KS)), np.float32); z = np.zeros((len(KS), 96), np.float32)
    a = np.array([2.0 ** -k for k in KS], np.float32)[:, None]
    for t in range(T):
        z += a * (x[t] - z)
        out[t] = z.ravel()
    return out


def load():
    sets = []
    for s in SESSIONS:
        d = np.load(DATA / f"{s}.npz")
        tr, va = d["ind_train"], d["ind_val"]
        hi = int(va[-1]) + 1
        X = features((d["spikes"][:hi] > 0).astype(np.float32))
        tri = tr[-200000:][::2]
        mu, sd = X[tri].mean(0), X[tri].std(0) + 1e-6
        Xtr, Xva = (X[tri] - mu) / sd, (X[va] - mu) / sd
        del X
        sets.append((Xtr.astype(np.float32), d["vel"][tri].astype(np.float32), Xva.astype(np.float32),
                     d["vel"][va].astype(np.float64)))
        print(f"{s}: {len(tri)} training rows, {len(va)} validation bins", flush=True)
    return sets


def ridge(sets):
    best = None
    for lam in (1e1, 1e2, 1e3, 1e4):
        preds = []
        for Xtr, ytr, Xva, _ in sets:
            A = np.c_[Xtr, np.ones(len(Xtr))].astype(np.float64)
            W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ ytr)
            preds.append(np.c_[Xva, np.ones(len(Xva))] @ W)
        sc = [r2(p, s[3]) for p, s in zip(preds, sets)]
        print(f"ridge lam {lam:g}: validation {np.mean(sc):.4f} ({' '.join(f'{x:.3f}' for x in sc)})", flush=True)
        if best is None or np.mean(sc) > best[0]:
            best = (np.mean(sc), preds)
    return best


def mlp(sets, epochs=12):
    torch.set_num_threads(2)
    D = sets[0][0].shape[1]
    trunk = torch.nn.Sequential(torch.nn.Linear(D, 512), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                torch.nn.Linear(512, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2))
    heads = torch.nn.ModuleList(torch.nn.Linear(256, 2) for _ in sets)
    ys = [s[1].std(0) for s in sets]
    opt = torch.optim.AdamW(list(trunk.parameters()) + list(heads.parameters()), lr=1e-3, weight_decay=1e-4)
    Xs = [torch.from_numpy(s[0]) for s in sets]; Ys = [torch.from_numpy(s[1] / y) for s, y in zip(sets, ys)]
    best = None
    for ep in range(epochs):
        trunk.train(); t0 = time.time()
        perm = [torch.randperm(len(X)) for X in Xs]
        n = max(len(X) for X in Xs) // 512
        for b in range(n):
            loss = 0.0
            for i, (X, Y) in enumerate(zip(Xs, Ys)):
                idx = perm[i][(b * 512) % len(X):(b * 512) % len(X) + 512]
                loss = loss + ((heads[i](trunk(X[idx])) - Y[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        trunk.eval()
        with torch.no_grad():
            preds = [heads[i](trunk(torch.from_numpy(s[2]))).numpy() * ys[i] for i, s in enumerate(sets)]
        sc = [r2(p, s[3]) for p, s in zip(preds, sets)]
        print(f"mlp epoch {ep + 1}: validation {np.mean(sc):.4f} ({' '.join(f'{x:.3f}' for x in sc)}) {time.time() - t0:.0f}s",
              flush=True)
        if best is None or np.mean(sc) > best[0]:
            best = (np.mean(sc), preds)
    return best


def main():
    sets = load()
    rb, rp = ridge(sets)
    mb, mp = mlp(sets)
    labs = [s[3] for s in sets]
    print(f"BEST ridge {rb:.4f} | BEST mlp {mb:.4f}")
    for tag in sys.argv[1:]:
        sp = np.load(F / "runs" / tag / "val_pred.npz"); sp = [sp[f"s{i}"].astype(np.float64) for i in range(3)]
        for name, other in (("ridge", rp), ("mlp", mp)):
            for w in (0.3, 0.5, 0.7):
                m = np.mean([r2(w * sp[i] + (1 - w) * other[i], labs[i]) for i in range(3)])
                print(f"mix {tag} {w:.1f} + {name} {1 - w:.1f}: validation {m:.4f}")
        m = np.mean([r2((sp[i] + rp[i] + mp[i]) / 3, labs[i]) for i in range(3)])
        print(f"mix {tag} + ridge + mlp (thirds): validation {m:.4f}  (spiking alone "
              f"{np.mean([r2(sp[i], labs[i]) for i in range(3)]):.4f})")
    np.savez(F / "runs" / "ceiling_val_pred.npz", **{f"mlp{i}": mp[i] for i in range(3)}, **{f"ridge{i}": rp[i] for i in range(3)})


if __name__ == "__main__":
    main()
