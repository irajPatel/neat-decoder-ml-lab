"""neatlib: shared helpers for IrajPatel's NEAT model tutorial notebooks (Python only, floating point).

Everything here is CAUSAL: the output of bin t only uses spikes of bins <= t, as the real-time circuit must.
Each block (train / val / test) is processed from reset, as the challenge evaluation does.

Sections:
  1. data       : load a session, list sessions
  2. metric     : the NeuroBench R² used by the challenge
  3. features   : leaky integrators (single, bank, cascade) and boxcar history windows
  4. linear     : ridge regression in closed form, with streaming Gram matrices (low memory)
  5. nonlinear  : MLP, GamAM-style shared MLP, GRU, all in PyTorch
  6. utils      : timing, parameter counts, result table
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]            # .../ML_APPROACH (the folder root)
DATA = REPO / "data" / "prepared"
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
BIN_S = 0.004                                          # one bin = 4 ms


# ============================================================== 1. data
def load_session(session: str):
    """Return spikes (T x 96, float32 0/1), velocity (T x 2, float64) and {block: index array}."""
    d = np.load(DATA / f"{session}.npz")
    spikes = (d["spikes"] > 0).astype(np.float32)
    vel = d["vel"].astype(np.float64)
    blocks = {b: d["ind_" + b] for b in ("train", "val", "test")}
    return spikes, vel, blocks


def block(spikes, vel, blocks, name):
    idx = blocks[name]
    return spikes[idx], vel[idx]


# ============================================================== 2. metric
def r2(pred, label):
    """NeuroBench R²: mean over x and y of 1 - SS_res / (N * var(label)). 1 = perfect, 0 = predicting the mean."""
    pred = np.asarray(pred, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    return float(np.mean([1.0 - np.sum((label[:, i] - pred[:, i]) ** 2) / (label[:, i].var() * len(label))
                          for i in range(2)]))


# ============================================================== 3. features
def leaky_bank(x, ks, chunk=None):
    """Leaky integrators s_k = (1 - 2^-k) s_k + x for each k in ks, every channel.

    Time constant: about 2^k bins (= 2^k x 4 ms). Output: T x (len(ks) * C), grouped by k.
    In hardware: s = s - (s >> k) + x  (one shift and two adds per channel, no multiplier).
    If chunk is given, yields (start, features) pieces instead of one big array (saves memory).
    """
    x = np.asarray(x, dtype=np.float32)
    T, C = x.shape
    r = np.array([1.0 - 2.0 ** -k for k in ks], dtype=np.float32)[:, None]   # (K, 1)
    s = np.zeros((len(ks), C), dtype=np.float32)

    def run(t0, t1):
        out = np.empty((t1 - t0, len(ks) * C), dtype=np.float32)
        nonlocal s
        for t in range(t0, t1):
            s = r * s + x[t]
            out[t - t0] = s.ravel()
        return out

    if chunk is None:
        return run(0, T)
    return ((t0, run(t0, min(T, t0 + chunk))) for t0 in range(0, T, chunk))


def cascade_bank(x, ks, slow_k=None):
    """A chain of leaky stages (a 'gamma' filter bank, the idea of J.d'Arc's GamAM-MLP).

    stage 1 filters the spikes, stage 2 filters stage 1, ... Each tap is a smoothed copy with a longer delay,
    so the taps together describe the recent history at several time scales. In hardware, each stage is
    s += (in - s) >> k. Optional slow_k adds one slow low-pass of the spikes (about 2^slow_k bins).
    Output: T x (n_taps * C).
    """
    x = np.asarray(x, dtype=np.float32)
    T, C = x.shape
    g = np.array([2.0 ** -k for k in ks], dtype=np.float32)
    n = len(ks) + (1 if slow_k is not None else 0)
    s = np.zeros((len(ks), C), dtype=np.float32)
    slow = np.zeros(C, dtype=np.float32)
    gs = np.float32(2.0 ** -slow_k) if slow_k is not None else None
    out = np.empty((T, n * C), dtype=np.float32)
    for t in range(T):
        inp = x[t]
        for i in range(len(ks)):
            s[i] += g[i] * (inp - s[i])
            inp = s[i]
        if slow_k is not None:
            slow += gs * (x[t] - slow)
            out[t] = np.concatenate([s.ravel(), slow])
        else:
            out[t] = s.ravel()
    return out


def boxcar_history(x, windows):
    """Spike counts of each channel over the last w bins, for each w in windows (a causal FIR 'Wiener' history).

    Output: T x (len(windows) * C). In hardware this needs a delay line (memory) per channel: expensive.
    """
    x = np.asarray(x, dtype=np.float32)
    cs = np.vstack([np.zeros((1, x.shape[1]), np.float32), np.cumsum(x, axis=0, dtype=np.float32)])
    T = x.shape[0]
    feats = []
    for w in windows:
        lo = np.maximum(np.arange(1, T + 1) - w, 0)
        feats.append((cs[1:] - cs[lo]) / w)
    return np.hstack(feats).astype(np.float32)


# ============================================================== 4. linear (ridge)
class Ridge:
    """y = [X, 1] @ W, W = (X'X + alpha I)^-1 X'y with standardised X. Fitted from Gram matrices (any size data)."""

    def __init__(self):
        self.n = 0
        self.sx = None

    def add(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if self.sx is None:
            F = X.shape[1]
            self.sx = np.zeros(F); self.sxx = np.zeros((F, F)); self.sy = np.zeros(y.shape[1]); self.sxy = np.zeros((F, y.shape[1]))
        self.n += len(X)
        self.sx += X.sum(0); self.sxx += X.T @ X; self.sy += y.sum(0); self.sxy += X.T @ y
        return self

    def solve(self, alpha):
        n = self.n
        mx, my = self.sx / n, self.sy / n
        cxx = self.sxx / n - np.outer(mx, mx)
        cxy = self.sxy / n - np.outer(mx, my)
        sd = np.sqrt(np.clip(np.diag(cxx), 1e-12, None))
        A = cxx / np.outer(sd, sd) + alpha * np.eye(len(sd))
        Wz = np.linalg.solve(A, cxy / sd[:, None])
        self.W = Wz / sd[:, None]
        self.b = my - mx @ self.W
        self.alpha = alpha
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.W + self.b


def fit_ridge_feature_fn(feature_fn, spikes, vel, blocks, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1, 10)):
    """Fit ridge on train features, choose alpha on val R², report val and test R². feature_fn(block_spikes)->X."""
    Xtr = feature_fn(block(spikes, vel, blocks, "train")[0]); ytr = block(spikes, vel, blocks, "train")[1]
    rg = Ridge().add(Xtr, ytr); del Xtr
    Xva = feature_fn(block(spikes, vel, blocks, "val")[0]); yva = block(spikes, vel, blocks, "val")[1]
    best = None
    for a in alphas:
        rg.solve(a)
        s = r2(rg.predict(Xva), yva)
        if best is None or s > best[1]:
            best = (a, s)
    rg.solve(best[0])
    Xte = feature_fn(block(spikes, vel, blocks, "test")[0]); yte = block(spikes, vel, blocks, "test")[1]
    out = {"alpha": best[0], "val": best[1], "test": r2(rg.predict(Xte), yte), "n_features": rg.W.shape[0]}
    return out, rg


# ============================================================== 5. nonlinear (PyTorch)
def torch_setup(threads=8, seed=0):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    return torch


class Standardizer:
    def __init__(self, X):
        self.m = X.mean(0, dtype=np.float64).astype(np.float32)
        self.s = (X.std(0, dtype=np.float64) + 1e-6).astype(np.float32)

    def __call__(self, X):
        return ((X - self.m) / self.s).astype(np.float32)


def train_mlp(Xtr, ytr, Xva, yva, hidden=(128, 64), epochs=12, lr=2e-3, batch=1024, wd=1e-5, dropout=0.1,
              seed=0, threads=8, verbose=True):
    """A plain MLP: X -> hidden layers (ReLU) -> 2 velocities. Early stopping on val R²."""
    torch = torch_setup(threads, seed)
    import torch.nn as nn
    st = Standardizer(Xtr)
    Xt = torch.from_numpy(st(Xtr))
    Xv = torch.from_numpy(st(Xva)) if Xva is not None else None
    ym, ys = ytr.mean(0), ytr.std(0)
    yt = torch.from_numpy(((ytr - ym) / ys).astype(np.float32))
    layers, d = [], Xt.shape[1]
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers += [nn.Linear(d, 2)]
    net = nn.Sequential(*layers)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = (-1e9, None, 0)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), batch):
            j = perm[i:i + batch]
            loss = ((net(Xt[j]) - yt[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        net.eval()
        if Xv is None:                                   # no validation: keep the weights of the last epoch
            best = (float("nan"), {k: v.clone() for k, v in net.state_dict().items()}, ep + 1)
            continue
        with torch.no_grad():
            pv = net(Xv).numpy() * ys + ym
        s = r2(pv, yva)
        if verbose:
            print(f"  epoch {ep + 1:2d}: val R² {s:.4f}")
        if s > best[0]:
            best = (s, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    net.eval()

    def predict(X):
        with torch.no_grad():
            return net(torch.from_numpy(st(X))).numpy() * ys + ym

    return predict, {"val": best[0], "best_epoch": best[2], "params": sum(p.numel() for p in net.parameters())}


def train_gru(sessions_data, hidden=96, input_k=None, seq=256, warm=64, steps=3000, batch=32, lr=3e-3,
              seed=0, threads=8, verbose=True):
    """A small recurrent network (GRU), the floating-point cousin of the recurrent SNNs of the leaderboard.

    One shared GRU for all sessions; each session has its own input layer (96 -> 96) and read-out (hidden -> 2),
    which are the parts that would be loaded per session in hardware.
    sessions_data: {session: (Xtr, ytr, Xva, yva)} with X = spikes (optionally pre-smoothed).
    Trains on random windows of `seq` bins; the first `warm` bins of each window only warm up the state.
    Returns predict(session, X) -> velocities (run causally over the whole block) and info.
    """
    torch = torch_setup(threads, seed)
    import torch.nn as nn
    names = list(sessions_data)
    C = next(iter(sessions_data.values()))[0].shape[1]
    stats = {s: (d[1].mean(0), d[1].std(0)) for s, d in sessions_data.items()}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.ModuleDict({s: nn.Linear(C, C) for s in names})
            self.gru = nn.GRU(C, hidden, batch_first=True)
            self.out = nn.ModuleDict({s: nn.Linear(hidden, 2) for s in names})

        def forward(self, s, x, h=None):
            z, h = self.gru(torch.relu(self.inp[s](x)), h)
            return self.out[s](z), h

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    tens = {s: (torch.from_numpy(d[0]), torch.from_numpy(((d[1] - stats[s][0]) / stats[s][1]).astype(np.float32)))
            for s, d in sessions_data.items()}
    rng = np.random.default_rng(seed)

    def predict(s, X):
        net.eval()
        with torch.no_grad():
            y, _ = net(s, torch.from_numpy(np.asarray(X, np.float32))[None])
        return y[0].numpy() * stats[s][1] + stats[s][0]

    best, t0 = (-1e9, None, 0), time.time()
    for step in range(1, steps + 1):
        net.train()
        s = names[step % len(names)]
        X, Y = tens[s]
        starts = rng.integers(0, len(X) - seq, size=batch)
        xb = torch.stack([X[a:a + seq] for a in starts]); yb = torch.stack([Y[a:a + seq] for a in starts])
        pred, _ = net(s, xb)
        loss = ((pred[:, warm:] - yb[:, warm:]) ** 2).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if (step % 500 == 0 or step == steps) and sessions_data[names[0]][2] is None:
            if step == steps:
                best = (float("nan"), {k: v.clone() for k, v in net.state_dict().items()}, step)
            if verbose:
                print(f"  step {step:5d}  ({time.time() - t0:.0f} s)")
            continue
        if step % 500 == 0 or step == steps:
            vals = {n: r2(predict(n, sessions_data[n][2]), sessions_data[n][3]) for n in names}
            mean = float(np.mean(list(vals.values())))
            if verbose:
                print(f"  step {step:5d}: val R² mean {mean:.4f} " + " ".join(f"{v:.3f}" for v in vals.values())
                      + f"  ({time.time() - t0:.0f} s)")
            if mean > best[0]:
                best = (mean, {k: v.clone() for k, v in net.state_dict().items()}, step)
    net.load_state_dict(best[1])
    return predict, {"val_mean": best[0], "best_step": best[2], "params": sum(p.numel() for p in net.parameters()),
                     "shared_params": sum(p.numel() for p in net.gru.parameters())}


def train_gamam(sessions_data, P=20, hidden=(96, 48), epochs=10, lr=2e-3, batch=1024, wd=1e-5, dropout=0.1,
                seed=0, threads=8, verbose=True):
    """J.d'Arc-style 'GamAM-MLP' in floating point.

    Per session (loaded in hardware): a projection P_s (P x 96) that maps the 96 electrodes onto P common channels,
    and a read-out (last hidden -> 2). Shared by all sessions (hardwired in hardware): the MLP trunk.
    Because the projection and the leaky filters are both linear, filtering then projecting equals projecting then
    filtering, so we feed the per-channel filter bank B (T x K x 96) and compute (P_s @ B_k) for every scale k.
    sessions_data: {session: (Btr, ytr, Bva, yva)} with B arrays of shape (T, K, 96), float32.
    """
    torch = torch_setup(threads, seed)
    import torch.nn as nn
    names = list(sessions_data)
    K, C = next(iter(sessions_data.values()))[0].shape[1:]
    norm = {s: (d[0].reshape(len(d[0]), -1).mean(0).reshape(K, C), d[0].reshape(len(d[0]), -1).std(0).reshape(K, C) + 1e-6)
            for s, d in sessions_data.items()}
    ystat = {s: (d[1].mean(0), d[1].std(0)) for s, d in sessions_data.items()}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ParameterDict({s: nn.Parameter(torch.randn(P, C) / C ** 0.5) for s in names})
            layers, d = [], K * P
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            self.trunk = nn.Sequential(*layers)
            self.out = nn.ModuleDict({s: nn.Linear(d, 2) for s in names})

        def forward(self, s, B):                       # B: (n, K, C)
            z = torch.einsum("pc,nkc->nkp", self.proj[s], B).reshape(len(B), -1)
            return self.out[s](self.trunk(z))

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    T = {s: (torch.from_numpy((d[0] - norm[s][0]) / norm[s][1]),
             torch.from_numpy(((d[1] - ystat[s][0]) / ystat[s][1]).astype(np.float32))) for s, d in sessions_data.items()}
    V = {s: torch.from_numpy((d[2] - norm[s][0]) / norm[s][1]) for s, d in sessions_data.items()}
    n_batches = sum(len(v[0]) for v in T.values()) // batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches)
    rng = np.random.default_rng(seed)

    def predict(s, B, normed=False):
        net.eval()
        with torch.no_grad():
            x = B if normed else torch.from_numpy((np.asarray(B, np.float32) - norm[s][0]) / norm[s][1])
            return net(s, x).numpy() * ystat[s][1] + ystat[s][0]

    best = (-1e9, None, 0)
    for ep in range(epochs):
        net.train()
        order = rng.permutation(np.concatenate([[i] * (len(T[s][0]) // batch) for i, s in enumerate(names)]))
        perms = {s: torch.randperm(len(T[s][0])) for s in names}
        ptr = {s: 0 for s in names}
        for i in order:
            s = names[i]
            j = perms[s][ptr[s]:ptr[s] + batch]; ptr[s] += batch
            loss = ((net(s, T[s][0][j]) - T[s][1][j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        vals = {s: r2(predict(s, V[s], normed=True), sessions_data[s][3]) for s in names}
        mean = float(np.mean(list(vals.values())))
        if verbose:
            print(f"  epoch {ep + 1:2d}: val R² mean {mean:.4f} " + " ".join(f"{v:.3f}" for v in vals.values()))
        if mean > best[0]:
            best = (mean, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    shared = sum(p.numel() for p in net.trunk.parameters())
    per_session = P * C + sum(p.numel() for p in net.out[names[0]].parameters())
    return predict, {"val_mean": best[0], "best_epoch": best[2], "shared_params": shared,
                     "per_session_params": per_session}


# ============================================================== 6. utils
class Timer:
    def __enter__(self):
        self.t = time.time(); return self

    def __exit__(self, *a):
        self.s = time.time() - self.t


RESULTS = REPO / "results"


def save_result(name, per_session, extra=None):
    """Store {session: {'val':..,'test':..}} plus means in results/<name>.json, for the comparison notebook."""
    RESULTS.mkdir(exist_ok=True)
    rec = {"name": name, "sessions": per_session,
           "val_mean": float(np.mean([v["val"] for v in per_session.values()])),
           "test_mean": float(np.mean([v["test"] for v in per_session.values()]))}
    if extra:
        rec.update(extra)
    (RESULTS / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return rec


def load_results():
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json"))]
