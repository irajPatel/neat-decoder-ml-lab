#!/usr/bin/env python3
"""Learning-memory decoder: a GRU per session, float, no hardware limits (a ceiling test).
Input per 4 ms bin: the 96 spikes (and with filt=1 also leaky rates k 3 and 5) -> linear 32 -> GRU(H) -> linear 2.
Training: random chunks of 512 bins, the first 128 only to warm up the state, batch 32, Adam with cosine decay,
targets standardised. Evaluation: the whole block as one stream from a zero state.
Stage val: train on train, score val. Stage test: train on train+val, score test once (alone and in the mixes).
Usage: gru.py val|test <H> <filt 0|1> [steps=1500]"""
import sys, time
import numpy as np, torch
from common import load, r2, SESSIONS, report
torch.set_num_threads(4); torch.manual_seed(0)
stage, H, filt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
def inputs(x):
    if not filt: return x
    out = [x]
    for k in (3, 5):
        a = 1 - 2.0 ** -k; s = np.zeros(x.shape[1], np.float32); o = np.empty_like(x)
        for t in range(len(x)):
            s = a * s + x[t]; o[t] = s
        out.append(o * 2.0 ** -k)
    return np.concatenate(out, 1)
class Net(torch.nn.Module):
    def __init__(s, n_in):
        super().__init__(); s.inp = torch.nn.Linear(n_in, 32); s.gru = torch.nn.GRU(32, H, batch_first=True); s.out = torch.nn.Linear(H, 2)
    def forward(s, x, h=None):
        o, h = s.gru(torch.tanh(s.inp(x)), h); return s.out(o), h
fit_b, ev_b = ("train", "val") if stage == "val" else ("trval", "test")
preds, t0 = [], time.time()
for s in SESSIONS:
    x, y, b = load(s); X, Xe = inputs(x[b[fit_b]]), inputs(x[b[ev_b]])
    ym, ys = y[b[fit_b]].mean(0), y[b[fit_b]].std(0); Y = ((y[b[fit_b]] - ym) / ys).astype(np.float32)
    net = Net(X.shape[1]); opt = torch.optim.Adam(net.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); rng = np.random.default_rng(0)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    for it in range(steps):
        st = rng.integers(0, len(X) - 512, 32); idx = torch.from_numpy(st[:, None] + np.arange(512)[None])
        out, _ = net(Xt[idx]); loss = ((out[:, 128:] - Yt[idx][:, 128:]) ** 2).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad():
        out, h, Xe_t = [], None, torch.from_numpy(Xe)[None]
        for i in range(0, Xe_t.shape[1], 8192):
            o, h = net(Xe_t[:, i:i + 8192], h); out.append(o[0].numpy())
    p = np.concatenate(out) * ys + ym; preds.append(p)
    print(f"  {s}: {ev_b} R² {r2(p, y[b[ev_b]]):.4f} (last loss {loss.item():.3f}, {time.time() - t0:.0f} s)", flush=True)
tag = f"GRU H{H} filt{filt} steps{steps}"
if stage == "val":
    labs = [load(s)[1][load(s)[2]["val"]] for s in SESSIONS]
    line = f"val\t{tag}\t{np.mean([r2(preds[i], labs[i]) for i in range(3)]):.4f}"
    print(line); open("ootb.tsv", "a").write(line + "\n")
else:
    report(tag, preds, "ootb.tsv")
