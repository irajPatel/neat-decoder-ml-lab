#!/usr/bin/env python3
"""Kalman-style decoder. Observation z: leaky rates of the 96 channels (leak 2^-k, one or two time scales), centred.
State: velocity (2) and acceleration (2), centred. A, W, H, Q fitted by least squares on the fitting block; steady-
state gain; Q scaled by c (the rates are smoothed, so their noise is not white: c > 1 trusts them less).
Control: ridge regression from the same z to velocity (no movement model).
Stage val: fit on train, score val, grid over k and c. Stage test: fit on train+val with the given k and c, score test.
Usage: kf.py val      kf.py test <k-list e.g. 3,5> <c>"""
import sys
import numpy as np
from common import load, r2, SESSIONS, report
def rates(x, ks):
    out = []
    for k in ks:
        a = 1 - 2.0 ** -k; s = np.zeros(x.shape[1]); o = np.empty(x.shape, np.float32)
        for t in range(len(x)):
            s = a * s + x[t]; o[t] = s
        out.append(o * 2.0 ** -k)
    return np.concatenate(out, 1)
def fit(Z, Y):
    X = np.column_stack([Y, np.vstack([np.zeros((1, 2)), np.diff(Y, axis=0)])])   # velocity, change per bin
    xm, zm = X.mean(0), Z.mean(0); Xc, Zc = X - xm, Z - zm
    A = np.linalg.lstsq(Xc[:-1], Xc[1:], rcond=None)[0].T; W = np.cov((Xc[1:] - Xc[:-1] @ A.T).T)
    H = np.linalg.lstsq(Xc, Zc, rcond=None)[0].T; Q = np.cov((Zc - Xc @ H.T).T)
    return dict(A=A, W=W, H=H, Q=Q + 1e-6 * np.eye(len(Q)), xm=xm, zm=zm)
def gain(p, c):
    A, W, H, Q = p["A"], p["W"], p["H"], c * p["Q"]; P = W.copy(); Qi = np.linalg.inv(Q)
    for _ in range(2000):
        Pp = A @ P @ A.T + W
        Pn = np.linalg.inv(np.linalg.inv(Pp) + H.T @ Qi @ H)       # information form: 4x4 inverses only
        if np.abs(Pn - P).max() < 1e-12: break
        P = Pn
    return Pn @ H.T @ Qi
def run(p, K, Z):
    A, H = p["A"], p["H"]; M = A - K @ H @ A; KZ = (Z - p["zm"]) @ K.T; x = np.zeros(4); out = np.empty((len(Z), 2))
    for t in range(len(Z)):
        x = M @ x + KZ[t]; out[t] = x[:2]
    return out + p["xm"][:2]
def ridge(Z, Y, lam=1.0):
    zm, ym = Z.mean(0), Y.mean(0); Zc = Z - zm
    w = np.linalg.solve(Zc.T @ Zc + lam * len(Z) * 1e-4 * np.eye(Z.shape[1]), Zc.T @ (Y - ym))
    return lambda Zn: (Zn - zm) @ w + ym
stage = sys.argv[1]
if stage == "val":
    res = {}
    for s in SESSIONS:
        x, y, b = load(s)
        for ks in ((3,), (4,), (5,), (3, 5), (4, 6)):
            Ztr, Zva = rates(x[b["train"]], ks), rates(x[b["val"]], ks)
            p = fit(Ztr.astype(np.float64), y[b["train"]])
            res.setdefault(("ridge", ks, 0), []).append(r2(ridge(Ztr, y[b["train"]])(Zva), y[b["val"]]))
            for c in (1, 4, 16, 64):
                res.setdefault(("kalman", ks, c), []).append(r2(run(p, gain(p, c), Zva.astype(np.float64)), y[b["val"]]))
        print(f"  {s} done", flush=True)
    for (kind, ks, c), v in sorted(res.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {kind:6s} k {ks} c {c:<3} val {np.mean(v):.4f} ({' '.join(f'{a:.3f}' for a in v)})")
else:
    ks = tuple(int(v) for v in sys.argv[2].split(",")); c = float(sys.argv[3]); preds, ctrl = [], []
    for s in SESSIONS:
        x, y, b = load(s); Zf, Zt = rates(x[b["trval"]], ks), rates(x[b["test"]], ks)
        p = fit(Zf.astype(np.float64), y[b["trval"]]); preds.append(run(p, gain(p, c), Zt.astype(np.float64)))
        ctrl.append(ridge(Zf, y[b["trval"]])(Zt))
    report(f"ridge on rates k {ks}", ctrl, "ootb.tsv"); report(f"kalman k {ks} c {c}", preds, "ootb.tsv")
