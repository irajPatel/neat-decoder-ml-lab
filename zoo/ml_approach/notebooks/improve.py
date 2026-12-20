"""improve.py: code for the error analysis and the improvement experiments (notebooks 06-09).

Memory-lean on purpose (WSL has 7.5 GB): filter-bank features are stored as float16 arrays (T x K x 96) and turned
into float32 one batch at a time. Every experiment is saved at once in results/improve/<name>.json, so a crash later
in a notebook loses nothing.

Contents
  features : drift_track (new idea 2), bank16, build, raw, stats16
  models   : train_gamam2 (GamAM-style, + recent weighting (idea 1) and electrode dropout (idea 7)),
             train_gru2 (GRU that also returns its hidden states, for the joint read-out (idea 3))
  read-out : smooth_norm, multi_speed (idea 4), highpass (idea 4), fit_readout, Kalman (idea 5)
  bookkeeping : run_config (2 seeds), report (gain vs reference + keep/drop rule), save, load_all
"""
from __future__ import annotations

import contextlib
import ctypes
import gc
import io
import json
import time
import warnings
from pathlib import Path

import numpy as np

import neatlib as nl

C = 96
KS = (3, 4, 5, 6, 8)
OUT = Path(__file__).resolve().parents[1] / "results" / "improve"


# ================================================================== PyTorch <-> NumPy bridge
# Found 2026-12-09: installing matplotlib upgraded NumPy to 2.5.5, but this PyTorch (2.2.2) was built for NumPy 1.x,
# so torch.from_numpy() and tensor.numpy() failed ("Numpy is not available"). Fixed the same day: the .venv is back
# on the pinned numpy 1.26.4, so to_t / to_np take the normal path. If NumPy ever gets ahead of PyTorch again, they
# fall back to moving the bytes through the Python buffer protocol: same numbers, nothing to install.
_TORCH, _NATIVE = None, True


def get_torch():
    """Import PyTorch once, without the NumPy-version warning text."""
    global _TORCH, _NATIVE
    if _TORCH is None:
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            import torch
        try:
            torch.from_numpy(np.zeros(1, np.float32))
        except RuntimeError:
            _NATIVE = False
        _TORCH = torch
    return _TORCH


def to_t(a):
    """NumPy array -> new PyTorch tensor (a copy)."""
    torch = get_torch()
    a = np.ascontiguousarray(a)
    if _NATIVE:
        return torch.from_numpy(a).clone()
    dt = {np.float16: torch.float16, np.float32: torch.float32, np.float64: torch.float64,
          np.int64: torch.int64, np.int32: torch.int32}[a.dtype.type]
    if a.size == 0:
        return torch.empty(a.shape, dtype=dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                 # "buffer is not writable": harmless, we copy at once
        return torch.frombuffer(a, dtype=dt).reshape(a.shape).clone()


def to_np(t):
    """PyTorch tensor -> new NumPy array (a copy)."""
    t = t.detach().contiguous()
    if _NATIVE:
        return t.numpy().copy()
    torch = get_torch()
    dt = {torch.float16: np.float16, torch.float32: np.float32, torch.float64: np.float64,
          torch.int64: np.int64, torch.int32: np.int32}[t.dtype]
    n = t.numel()
    if n == 0:
        return np.empty(tuple(t.shape), dt)
    buf = (ctypes.c_char * (n * np.dtype(dt).itemsize)).from_address(t.data_ptr())
    return np.frombuffer(buf, dtype=dt, count=n).reshape(tuple(t.shape)).copy()


# ================================================================== features
def drift_track(x, ks_slow, m0):
    """Drift-tracking input (idea 2): x~_t = x_t - m_{t-1}, m = a very slow running average of each electrode.

    m_t = m_{t-1} + 2^-ks_slow (x_t - m_{t-1}); time constant about 2^ks_slow bins (ks 11: 8 s, ks 13: 33 s).
    m starts at m0 = the electrode's mean activity in the fitting data: a number the circuit loads per session.
    In hardware (after the 96->20 projection): one slow integrator and one subtractor per projected channel.
    """
    g = np.float32(2.0 ** -ks_slow)
    m = np.asarray(m0, np.float32).copy()
    x = np.asarray(x, np.float32)
    out = np.empty_like(x)
    for t in range(len(x)):
        out[t] = x[t] - m
        m += g * (x[t] - m)
    return out


def bank16(x, kind="leaky"):
    """Filter bank of one block as float16, shape (T, K, 96). leaky: K=3,4,5,6,8. cascade: stages 3,4,5,6 + slow 8."""
    if kind == "leaky":
        F = nl.leaky_bank(x, KS)
    elif kind == "cascade":
        F = nl.cascade_bank(x, (3, 4, 5, 6), slow_k=8)
    else:
        raise ValueError(kind)
    B = F.astype(np.float16).reshape(len(F), -1, C)
    del F
    return B


def build(kind="leaky", drift=None, blocks=("train", "val")):
    """{session: {block: (B16, y)}}. Blocks: train, val, test, trval (= train + val, contiguous in time).

    drift: ks_slow of the drift-tracking input, or None. Its start value comes from the fitting block
    ('trval' if requested, else 'train'). Every block is processed from reset, as the evaluation does.
    """
    out = {}
    fit_blk = "trval" if "trval" in blocks else "train"
    for s in nl.SESSIONS:
        sp, v, b = nl.load_session(s)
        idx = dict(b)
        idx["trval"] = np.concatenate([b["train"], b["val"]])
        m0 = sp[idx[fit_blk]].mean(0)
        out[s] = {}
        for blk in blocks:
            x = sp[idx[blk]]
            if drift is not None:
                x = drift_track(x, drift, m0)
            out[s][blk] = (bank16(x, kind), v[idx[blk]])
        del sp
        gc.collect()
    return out


def raw(blocks=("train", "val")):
    """{session: {block: (spikes float32 (T, 96), y)}}: the input of the GRU."""
    out = {}
    for s in nl.SESSIONS:
        sp, v, b = nl.load_session(s)
        idx = dict(b)
        idx["trval"] = np.concatenate([b["train"], b["val"]])
        out[s] = {blk: (np.ascontiguousarray(sp[idx[blk]]), v[idx[blk]]) for blk in blocks}
    return out


def stats16(B, chunk=65536):
    """Mean and standard deviation of every feature, accumulated in float64 chunk by chunk (no big temporaries)."""
    n, s1, s2 = 0, np.zeros(B.shape[1:]), np.zeros(B.shape[1:])
    for i in range(0, len(B), chunk):
        b = B[i:i + chunk].astype(np.float64)
        s1 += b.sum(0)
        s2 += (b * b).sum(0)
        n += len(b)
    m = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - m * m, 1e-12))
    return m.astype(np.float32), (sd + 1e-6).astype(np.float32)


# ================================================================== models
class Model:
    """What a training function returns: predict(session, X) -> velocities, hidden(session, X) -> features, info."""

    def __init__(self, predict, hidden, info):
        self.predict, self.hidden, self.info = predict, hidden, info


def train_gamam2(data, fit="train", evalb="val", P=20, hidden=(96, 48), epochs=10, lr=2e-3, batch=1024, wd=1e-5,
                 dropout=0.1, recent=1.0, elec_drop=0.0, seed=0, threads=8, verbose=True):
    """GamAM-style network (per-session projection P_s and read-out, shared MLP trunk), memory-lean.

    recent    (idea 1): weight of the last training bin relative to the first (linear ramp in time); 1 = none.
    elec_drop (idea 7): probability of silencing an electrode (all its filter taps) for a training sample.
    The weights of the LAST epoch are kept, as in the final recipe where no validation block is left over.
    """
    torch = get_torch()
    import torch.nn as nn
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    names = list(data)
    K = data[names[0]][fit][0].shape[1]
    st = {s: tuple(to_t(a) for a in stats16(data[s][fit][0])) for s in names}
    ys = {s: (data[s][fit][1].mean(0), data[s][fit][1].std(0)) for s in names}
    Y = {s: to_t(((data[s][fit][1] - ys[s][0]) / ys[s][1]).astype(np.float32)) for s in names}
    W = {s: to_t(np.linspace(1.0, recent, len(Y[s]), dtype=np.float32)) for s in names}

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

        def hidden(self, s, x):
            return self.trunk(torch.einsum("pc,nkc->nkp", self.proj[s], x).reshape(len(x), -1))

        def forward(self, s, x):
            return self.out[s](self.hidden(s, x))

    net = Net()

    def prep(s, B, drop=0.0):
        x = to_t(np.asarray(B, dtype=np.float32))
        if drop > 0:
            x = x * (torch.rand(len(x), 1, C) >= drop).float()
        return (x - st[s][0]) / st[s][1]

    def apply(fn, s, B, chunk=65536):
        net.eval()
        with torch.no_grad():
            return np.vstack([to_np(fn(s, prep(s, B[i:i + chunk]))) for i in range(0, len(B), chunk)])

    def predict(s, B):
        return apply(net, s, B) * ys[s][1] + ys[s][0]

    def hid(s, B):
        return apply(net.hidden, s, B)

    nb = {s: len(Y[s]) // batch for s in names}
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * sum(nb.values()))
    curve, t0 = [], time.time()
    for ep in range(epochs):
        net.train()
        order = rng.permutation(np.concatenate([np.full(nb[s], i) for i, s in enumerate(names)]))
        perm = {s: rng.permutation(len(Y[s])) for s in names}
        ptr = dict.fromkeys(names, 0)
        for i in order:
            s = names[i]
            j = np.sort(perm[s][ptr[s]:ptr[s] + batch])
            ptr[s] += batch
            jt = to_t(j.astype(np.int64))
            err = ((net(s, prep(s, data[s][fit][0][j], elec_drop)) - Y[s][jt]) ** 2).sum(1)
            w = W[s][jt]
            loss = (err * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if evalb:
            vals = {s: nl.r2(predict(s, data[s][evalb][0]), data[s][evalb][1]) for s in names}
            curve.append(vals)
            if verbose:
                print(f"    epoch {ep + 1:2d}: val R² mean {np.mean(list(vals.values())):.4f}  "
                      + " ".join(f"{v:.3f}" for v in vals.values()) + f"  ({time.time() - t0:.0f} s)")
        elif verbose and (ep + 1) % 5 == 0:
            print(f"    epoch {ep + 1:2d}  ({time.time() - t0:.0f} s)")
    info = {"curve": curve, "val": curve[-1] if curve else None, "seconds": round(time.time() - t0),
            "shared_params": sum(p.numel() for p in net.trunk.parameters()),
            "per_session_params": P * C + sum(p.numel() for p in net.out[names[0]].parameters())}
    return Model(predict, hid, info)


def train_gru2(data, fit="train", evalb="val", hidden=96, seq=256, warm=64, steps=6000, batch=32, lr=3e-3,
               eval_every=1000, seed=0, threads=8, verbose=True):
    """Shared GRU with per-session input layer (96x96) and read-out; also returns its hidden states.

    Trains on random windows of `seq` bins (the first `warm` only warm up the state). Keeps the LAST weights.
    data: {session: {block: (spikes float32, y)}} (see raw()).
    """
    torch = get_torch()
    import torch.nn as nn
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    names = list(data)
    ys = {s: (data[s][fit][1].mean(0), data[s][fit][1].std(0)) for s in names}
    X = {s: to_t(np.asarray(data[s][fit][0], np.float32)) for s in names}
    Y = {s: to_t(((data[s][fit][1] - ys[s][0]) / ys[s][1]).astype(np.float32)) for s in names}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.ModuleDict({s: nn.Linear(C, C) for s in names})
            self.gru = nn.GRU(C, hidden, batch_first=True)
            self.out = nn.ModuleDict({s: nn.Linear(hidden, 2) for s in names})

        def states(self, s, x):
            return self.gru(torch.relu(self.inp[s](x)))[0]

        def forward(self, s, x):
            return self.out[s](self.states(s, x))

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    def hid(s, Xb):
        net.eval()
        with torch.no_grad():
            return to_np(net.states(s, to_t(np.asarray(Xb, np.float32))[None])[0])

    def predict(s, Xb):
        net.eval()
        with torch.no_grad():
            y = to_np(net(s, to_t(np.asarray(Xb, np.float32))[None])[0])
        return y * ys[s][1] + ys[s][0]

    curve, t0 = [], time.time()
    for step in range(1, steps + 1):
        net.train()
        s = names[step % len(names)]
        starts = rng.integers(0, len(X[s]) - seq, size=batch)
        xb = torch.stack([X[s][a:a + seq] for a in starts])
        yb = torch.stack([Y[s][a:a + seq] for a in starts])
        loss = ((net(s, xb)[:, warm:] - yb[:, warm:]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            if evalb:
                vals = {n: nl.r2(predict(n, data[n][evalb][0]), data[n][evalb][1]) for n in names}
                curve.append((step, vals))
                if verbose:
                    print(f"    step {step:5d}: val R² mean {np.mean(list(vals.values())):.4f}  "
                          + " ".join(f"{v:.3f}" for v in vals.values()) + f"  ({time.time() - t0:.0f} s)")
            elif verbose:
                print(f"    step {step:5d}  ({time.time() - t0:.0f} s)")
    info = {"curve": curve, "val": curve[-1][1] if curve else None, "seconds": round(time.time() - t0),
            "params": sum(p.numel() for p in net.parameters()),
            "shared_params": sum(p.numel() for p in net.gru.parameters())}
    return Model(predict, hid, info)


# ================================================================== read-out tools
def smooth_norm(h, k):
    """Unit-gain leaky integrator s += 2^-k (h - s) on every column: a slower copy of each signal."""
    g = np.float32(2.0 ** -k)
    h = np.asarray(h, np.float32)
    out = np.empty_like(h)
    s = np.zeros(h.shape[1], np.float32)
    for t in range(len(h)):
        s += g * (h[t] - s)
        out[t] = s
    return out


def multi_speed(h, ks=(3, 5)):
    """Idea 4: the read-out sees each signal at several speeds: itself and slower copies (as the baselines do)."""
    return np.hstack([np.asarray(h, np.float32)] + [smooth_norm(h, k) for k in ks])


def highpass(v, k):
    """Idea 4: remove slow offsets from the output: v - (slow average of v), time constant about 2^k bins."""
    return v if not k else v - smooth_norm(v, k)


def fit_readout(Htr, ytr, Hva, yva, alphas=(1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100), chunk=50000):
    """Ridge read-out on given features; alpha chosen on validation. Returns (ridge, alpha, val R²).
    The Gram matrices are summed in chunks of rows, so wide feature sets need no big float64 copy."""
    rg = nl.Ridge()
    for i in range(0, len(Htr), chunk):
        rg.add(Htr[i:i + chunk], ytr[i:i + chunk])
    best = None
    for a in alphas:
        rg.solve(a)
        r = nl.r2(rg.predict(Hva), yva)
        if best is None or r > best[1]:
            best = (a, r)
    rg.solve(best[0])
    return rg, best[0], best[1]


def kalman_fit(v):
    """Velocity dynamics from the labels: v_t = A v_{t-1} + w, w ~ N(0, Q)."""
    Xp, Yn = v[:-1], v[1:]
    A = np.linalg.lstsq(Xp, Yn, rcond=None)[0].T
    return A, np.cov((Yn - Xp @ A.T).T)


def kalman_gain(A, Q, R, iters=20000, tol=1e-13):
    """Steady-state Kalman gain for the observation z_t = v_t + noise(R) (Riccati iteration)."""
    P, I = Q.copy(), np.eye(len(A))
    K = np.zeros_like(A)
    for _ in range(iters):
        Pp = A @ P @ A.T + Q
        K_new = Pp @ np.linalg.inv(Pp + R)
        P = (I - K_new) @ Pp
        if np.abs(K_new - K).max() < tol:
            return K_new
        K = K_new
    return K


def kalman_run(z, A, K):
    """Idea 5: v_t = (I-K) A v_{t-1} + K z_t. In hardware: a fixed 2x2 recurrence (8 multiplies per bin)."""
    M = (np.eye(len(A)) - K) @ A
    out = np.empty_like(z)
    v = np.zeros(z.shape[1])
    for t in range(len(z)):
        v = M @ v + K @ z[t]
        out[t] = v
    return out


# ================================================================== bookkeeping
def save(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1, default=float))


def load_all():
    return {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}


def summarise(name, per_seed, note="", extra=None, key="val"):
    """Average the per-seed R² of each session (validation, or key='test' in notebook 09) and save the record."""
    mean = {s: float(np.mean([p[s] for p in per_seed])) for s in nl.SESSIONS}
    rec = {"name": name, "note": note, f"{key}_per_seed": per_seed, key: mean,
           f"{key}_mean": float(np.mean(list(mean.values())))}
    if extra:
        rec.update(extra)
    save(name, rec)
    return rec


def run_config(name, data, seeds=(0, 1), keep=False, note="", **cfg):
    """Train a GamAM configuration with several seeds (train block), score validation, save. Returns (rec, models)."""
    per_seed, models, t0 = [], [], time.time()
    for sd in seeds:
        print(f"  {name}, seed {sd}")
        m = train_gamam2(data, seed=sd, **cfg)
        per_seed.append(m.info["val"])
        if keep:
            models.append(m)
    rec = summarise(name, per_seed, note, {"cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                                          "shared_params": m.info["shared_params"],
                                          "per_session_params": m.info["per_session_params"],
                                          "minutes": round((time.time() - t0) / 60, 1)})
    print(f"  => {name}: mean val R² {rec['val_mean']:.4f}  ("
          + " ".join(f"{v:.3f}" for v in rec["val"].values()) + f")  {rec['minutes']} min")
    return rec, models


def report(rec, ref, save_it=True, key="val"):
    """Gain of an experiment over the reference, and the keep/drop rule told to IrajPatel:
    keep if the mean gain >= 0.01, or if it is >= 0.005 and positive in all 3 sessions.
    save_it=False only prints (for side comparisons); key='test' compares test scores (notebook 09)."""
    gains = {s: rec[key][s] - ref[key][s] for s in nl.SESSIONS}
    g = float(np.mean(list(gains.values())))
    keep = g >= 0.01 or (g >= 0.005 and all(v > 0 for v in gains.values()))
    print(f"  {rec['name']:24s} gain {g:+.4f}  per session " + " ".join(f"{v:+.3f}" for v in gains.values())
          + f"  -> {'KEEP' if keep else 'drop'}" + ("" if save_it else f"   (vs {ref['name']})"))
    if save_it:
        rec["gain"], rec["gains"], rec["keep"], rec["ref"] = g, gains, keep, ref["name"]
        save(rec["name"], rec)
    return keep
