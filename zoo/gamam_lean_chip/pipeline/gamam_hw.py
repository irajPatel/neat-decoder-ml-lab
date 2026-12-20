"""gamam_hw.py: the hardware-shaped GamAM decoder in Python, the core of this pipeline (LEAN version).

LEAN (ravi_gamam_lean/, a copy of ravi_gamam/ with two changes to cut the power): the trunk's layers keep their sums
from bin to bin and take only the inputs that CHANGED, and only when the change is larger than a dead-band TH:
  Fu[j]  = F[j]  if |F[j]  - Fu[j]|  > TH[0] (the value is sent to layer 1), else Fu[j]  is kept       (Fu = 0 after reset)
  H1u[i] = H1[i] if |H1[i] - H1u[i]| > TH[1] (the value is sent to layer 2), else H1u[i] is kept     (H1u = 0 after reset)
Layer 1 sees Fu instead of F and layer 2 sees H1u instead of H1 (below). The circuit adds C1[i][j] (F[j] - Fu[j])
for the sent j only, so its sums are always exactly D1 + C1 Fu (and D2 + C2 H1u). TH = (0, 0) gives the original
outputs. The thresholds are shared constants of the circuit: shared["TH"], from LEAN_TH.

The network (step 0 of the RTL plan; explained in ML_APPROACH/notebooks/10_hw_model.ipynb):
  per session  a projection of the 96 channels onto P = 20, applied to the events (before any filter)
  shared       5 leaky filters on each of the 20 projections (100 features), an MLP 100 -> 96 -> 48 with ReLU
  per session  a linear read-out 48 -> 2
Three versions of the same network live in this file:
  float    float_net(): trained in floating point, inputs centred and scaled per channel as the circuit can
  QAT      qat_net(): every number rounded as the circuit rounds it, trained with straight-through gradients
  integer  golden(): the circuit's arithmetic, bit for bit. This is the specification of the Verilog.

THE INTEGER MODEL, per 4 ms bin, for one session; every state is 0 after reset:
  acc[p]  = sum of Pq[p, c] over the channels c active in the bin                p = 0..19       (the events)
  z[p]    = acc[p] * 2^FZ - beta[p]                                                              (at the tick)
  S[k][p] = S[k][p] - (S[k][p] >> k) + z[p]                   for each k in KS = 3, 4, 5, 6, 8
  F[j]    = clamp(S[k][p] >> SH[k], -2^(f_bits-1), 2^(f_bits-1) - 1)    j = 20 * (index of k) + p, j = 0..99
  Fu[j]   = F[j] where |F[j] - Fu[j]| > TH[0], else unchanged (LEAN: the dead-band of layer 1)
  A1[i]   = sum_j C1[i, j] Fu[j] + D1[i];  H1[i] = clamp(A1[i] >> E1[i], 0, 2^h_bits - 1)       i = 0..95
  H1u[i]  = H1[i] where |H1[i] - H1u[i]| > TH[1], else unchanged (LEAN: the dead-band of layer 2)
  A2[m]   = sum_i C2[m, i] H1u[i] + D2[m]; H2[m] = clamp(A2[m] >> E2[m], 0, 2^h_bits - 1)       m = 0..47
  out[a]  = sum_m R[a, m] H2[m]                                a = x, y: the two outputs of the circuit
  velocity[a] = affine[a][0] * out[a] + affine[a][1]           (the read-out constants of submission.json)
'>>' shifts right and rounds down (Verilog >>> on a signed number). widths() gives the register widths for which
no sum can overflow, so the circuit needs no wrap-around and no saturation except the clamps above.
Loaded per session through the configuration port (the image): Pq (20 x 96), beta (20), R (2 x 48).
Fixed in the circuit, the same for the three sessions: SH, C1, D1, E1, C2, D2, E2, TH.
FZ = 8 fractional bits in z: with 4, rounding down in the filters and the rounded centring beta moved every
feature by up to half a step, always the same way (found in the smoke test); with 8 it is below 1/30 of a step.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
C, P, KS, FZ = 96, 20, (3, 4, 5, 6, 8), 8
K = len(KS)
H1N, H2N = 96, 48
SIG_MIN = 0.05                    # smallest per-channel scale (for channels that hardly fire)
SEED = 0
FMT = {"p_bits": 6, "f_bits": 8, "trunk": "pot3", "h_bits": 8, "r_bits": 8}      # chosen in notebook 10, step 0.2
# LEAN: dead-bands (layer 1, layer 2), chosen in ML_APPROACH/research/lean_deadband.py on 6 trained seeds: (2, 1)
# sends about 40 of the 100 features and 36 of the 96 layer-1 values per bin, for -0.002 R² alone and -0.0002 in
# the triad. Training does not see them; only the integer model and the read-out constants do.
LEAN_TH = (2, 1)
LEVELS = {"pot4": (0, 1, 2, 4, 8), "pot3": (0, 1, 2, 4), "int4": (0, 1, 2, 3, 4, 5, 6, 7)}
TRAIN = {"epochs": 10, "lr": 2e-3, "batch": 1024, "wd": 1e-5, "dropout": 0.1, "qat_epochs": 5, "qat_lr": 2e-4}   # qat_lr: notebook 10
MODEL = Path(__file__).resolve().parent.parent / "models" / "gamam_hw.json"


def limits(fmt):
    """Largest magnitudes of the formats: projection, feature (min, max), hidden, read-out, trunk weight."""
    return {"PMAX": 2 ** (fmt["p_bits"] - 1) - 1, "FMIN": -2 ** (fmt["f_bits"] - 1), "FMAX": 2 ** (fmt["f_bits"] - 1) - 1,
            "HMAX": 2 ** fmt["h_bits"] - 1, "RMAX": 2 ** (fmt["r_bits"] - 1) - 1, "CMAX": LEVELS[fmt["trunk"]][-1]}


# ===================================================================================================== data
def load(npz):
    """Spikes (bins x 96, True where the channel was active), velocity (bins x 2) and the bins of each block."""
    d = np.load(npz)
    return d["spikes"] > 0, d["vel"].astype(np.float64), {b: d["ind_" + b] for b in ("train", "val", "test")}


def bank(x):
    """The 5 leaky integrators s = (1 - 2^-k) s + x of every channel, from reset: float16 (T, K, 96), gain 2^k."""
    r = np.array([1.0 - 2.0 ** -k for k in KS], dtype=np.float32)[:, None]
    x = np.asarray(x, dtype=np.float32)
    out = np.empty((len(x), K, x.shape[1]), dtype=np.float16)
    s = np.zeros((K, x.shape[1]), dtype=np.float32)
    for t in range(len(x)):
        s = r * s + x[t]
        out[t] = s
    return out


def step_response(n):
    """The integrators' output for a constant input 1 from reset: (n, K) float32, 2^k (1 - (1 - 2^-k)^(t+1))."""
    t = np.arange(1, n + 1, dtype=np.float64)[:, None]
    k = np.array(KS, dtype=np.float64)[None, :]
    return (2.0 ** k * (1.0 - (1.0 - 2.0 ** -k) ** t)).astype(np.float32)


def prepare(data_dir, blocks=("train", "val"), sessions=SESSIONS, verbose=True):
    """{session: {"x"|"B"|"L"|"y": {block: array}}}: spikes, filter bank, step response and labels of each block.
    Blocks: train, val, test and trval (train + val, back to back). Each block is processed from reset."""
    D, t0 = {}, time.time()
    for s in sessions:
        spikes, vel, b = load(Path(data_dir) / f"{s}.npz")
        idx = dict(b, trval=np.concatenate([b["train"], b["val"]]))
        D[s] = {"x": {}, "B": {}, "L": {}, "y": {}}
        for blk in blocks:
            x = spikes[idx[blk]]
            D[s]["x"][blk], D[s]["B"][blk] = x, bank(x)
            D[s]["L"][blk], D[s]["y"][blk] = step_response(len(x)), vel[idx[blk]]
        if verbose:
            print(f"  prepared {s}: " + ", ".join(f"{blk} {len(D[s]['x'][blk])}" for blk in blocks)
                  + f" bins ({time.time() - t0:.0f} s)", flush=True)
    return D


def context(D, fit):
    """Statistics of the fitting block, in float64: the rate r and scale sig of every channel per session, the
    power-of-two feature scales a_k (pooled over sessions), and mean and spread of the labels per session."""
    ctx = {"fit": fit, "r": {}, "sig": {}, "ym": {}, "ysd": {}}
    for s in D:
        r = D[s]["x"][fit].mean(0, dtype=np.float64)
        ctx["r"][s], ctx["sig"][s] = r, np.maximum(np.sqrt(r * (1.0 - r)), SIG_MIN)
        y = D[s]["y"][fit]
        ctx["ym"][s], ctx["ysd"][s] = y.mean(0), y.std(0)
    s1, s2, n = np.zeros(K), np.zeros(K), 0
    unit = 2.0 ** -np.array(KS, dtype=np.float64)
    for s in D:
        B, L, r, sig = D[s]["B"][fit], D[s]["L"][fit], ctx["r"][s], ctx["sig"][s]
        for i in range(0, len(B), 16384):
            u = (B[i:i + 16384].astype(np.float64) - r * L[i:i + 16384, :, None]) * unit[:, None] / sig
            s1 += u.sum((0, 2))
            s2 += (u * u).sum((0, 2))
            n += u.shape[0] * u.shape[2]
    ctx["a"] = np.round(-np.log2(np.sqrt(s2 / n - (s1 / n) ** 2))).astype(int)
    return ctx


def feats_float(D, ctx, s, blk, j):
    """Input of the float network for bins j: the bank of (x - r), unit gain, times 2^a_k, divided by sig."""
    g = D[s]["B"][blk][j].astype(np.float32) - ctx["r"][s].astype(np.float32) * D[s]["L"][blk][j][:, :, None]
    sc = (2.0 ** (ctx["a"] - np.array(KS))).astype(np.float32)
    return g * sc[:, None] / ctx["sig"][s].astype(np.float32)


def feats_int(D, ctx, s, blk, j):
    """Input of the QAT network for bins j: the bank of (x - r) with gain 2^k, what the circuit's filters hold."""
    return D[s]["B"][blk][j].astype(np.float32) - ctx["r"][s].astype(np.float32) * D[s]["L"][blk][j][:, :, None]


def r2(pred, label):
    """NeuroBench R²: the mean over the two axes of 1 - SSres / (N var(label))."""
    pred, label = np.asarray(pred, dtype=np.float64), np.asarray(label, dtype=np.float64)
    return float(np.mean([1.0 - np.sum((label[:, i] - pred[:, i]) ** 2) / (label[:, i].var() * len(label))
                          for i in range(2)]))


# ===================================================================================================== networks
def _torch(threads=None, seed=None):
    import torch
    if threads:
        torch.set_num_threads(threads)
    if seed is not None:
        torch.manual_seed(seed)
    return torch


def float_net(names, dropout=0.1):
    """GamAM in floating point: per-session projection P_s (20 x 96), shared trunk, per-session read-out.
    Built in the same order as the GamAM of notebooks 03-09, so one seed gives the same starting weights."""
    torch = _torch()
    nn = torch.nn

    class FloatNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.ParameterDict({s: nn.Parameter(torch.randn(P, C) / C ** 0.5) for s in names})
            layers, d = [], K * P
            for h in (H1N, H2N):
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
                d = h
            self.trunk = nn.Sequential(*layers)
            self.out = nn.ModuleDict({s: nn.Linear(d, 2) for s in names})

        def forward(self, s, g):
            return self.out[s](self.trunk(torch.einsum("pc,nkc->nkp", self.proj[s], g).reshape(len(g), -1)))

    return FloatNet()


def _quantizers(torch):
    """Rounding functions whose gradient passes straight through (zero outside the clamp range)."""
    def rnd(x):
        return x + (torch.round(x) - x).detach()

    def int_(x, m):
        return torch.clamp(rnd(x), -m, m)

    def floor_clamp(x, lo, hi):
        return torch.clamp(x + (torch.floor(x) - x).detach(), lo, hi)

    def levels(x, lev, thr):
        xc = torch.clamp(x, -float(lev[-1]), float(lev[-1]))
        return xc + (torch.sign(xc) * lev[torch.bucketize(xc.abs(), thr)] - xc).detach()

    return rnd, int_, floor_clamp, levels


def qat_net(names, conv, fmt):
    """The network with the circuit's rounding. Latent float parameters, scaled to about 1; the forward pass uses
    their rounded values, so it computes the integer model exactly, except the filters (float here)."""
    torch = _torch()
    nn = torch.nn
    rnd, int_, floor_clamp, q_levels = _quantizers(torch)
    lim = limits(fmt)
    lev = torch.tensor(LEVELS[fmt["trunk"]], dtype=torch.float32)
    thr = (lev[1:] + lev[:-1]) / 2

    def T(a):
        return torch.tensor(np.asarray(a, dtype=np.float32))

    class QATNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.uP = nn.ParameterDict({s: nn.Parameter(T(conv["P_lat"][s] / lim["PMAX"])) for s in names})
            self.uC1, self.v1 = nn.Parameter(T(conv["C1_lat"] / lim["CMAX"])), nn.Parameter(T(conv["D1_lat"] / conv["D1S"]))
            self.uC2, self.v2 = nn.Parameter(T(conv["C2_lat"] / lim["CMAX"])), nn.Parameter(T(conv["D2_lat"] / conv["D2S"]))
            self.uR = nn.ParameterDict({s: nn.Parameter(T(conv["R_lat"][s] / lim["RMAX"])) for s in names})
            self.bo = nn.ParameterDict({s: nn.Parameter(T(conv["bo"][s])) for s in names})
            for name, v in (("fsc", 2.0 ** -conv["shp"]), ("e1", 2.0 ** -conv["E1"]), ("e2", 2.0 ** -conv["E2"]),
                            ("d1s", conv["D1S"]), ("d2s", conv["D2S"])):
                self.register_buffer(name, T(v))
            self.tau = {s: T(conv["tau"][s]) for s in names}

        def ints(self, s):
            """The integer parameters as the forward pass uses them (float tensors holding integers)."""
            return {"Pq": int_(self.uP[s] * lim["PMAX"], lim["PMAX"]),
                    "C1": q_levels(self.uC1 * lim["CMAX"], lev, thr), "D1": rnd(self.v1 * self.d1s),
                    "C2": q_levels(self.uC2 * lim["CMAX"], lev, thr), "D2": rnd(self.v2 * self.d2s),
                    "R": int_(self.uR[s] * lim["RMAX"], lim["RMAX"])}

        def out_int(self, s, gz):
            q = self.ints(s)
            Sz = torch.einsum("pc,nkc->nkp", q["Pq"], gz)
            F = floor_clamp(Sz * self.fsc[:, None], lim["FMIN"], lim["FMAX"]).reshape(len(gz), -1)
            H1 = floor_clamp((F @ q["C1"].T + q["D1"]) * self.e1, 0, lim["HMAX"])
            H2 = floor_clamp((H1 @ q["C2"].T + q["D2"]) * self.e2, 0, lim["HMAX"])
            return H2 @ q["R"].T

        def forward(self, s, gz):
            return self.out_int(s, gz) / self.tau[s] + self.bo[s]

    return QATNet()


# ===================================================================================================== training
def fit_net(net, D, ctx, prep, epochs, lr, wd=0.0, batch=1024, seed=0, evalb=None, verbose=True, tag=""):
    """The training loop of notebooks 07-09: AdamW, one-cycle schedule, batches of one session at a time in a
    shuffled order, the weights of the last epoch. Returns the validation R² after each epoch (if evalb)."""
    torch = _torch()
    rng = np.random.default_rng(seed)
    fit, names = ctx["fit"], list(D)
    Y = {s: torch.from_numpy(((D[s]["y"][fit] - ctx["ym"][s]) / ctx["ysd"][s]).astype(np.float32)) for s in names}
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
            loss = ((net(s, torch.from_numpy(prep(D, ctx, s, fit, j))) - Y[s][torch.from_numpy(j)]) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if evalb:
            vals = {s: r2(predict(net, D, ctx, s, evalb, prep), D[s]["y"][evalb]) for s in names}
            curve.append(vals)
            if verbose:
                print(f"    {tag}epoch {ep + 1:2d}: val R² {np.mean(list(vals.values())):.4f}  "
                      + " ".join(f"{v:.3f}" for v in vals.values()) + f"  ({time.time() - t0:.0f} s)", flush=True)
        elif verbose and (ep + 1) % 5 == 0:
            print(f"    {tag}epoch {ep + 1:2d}  ({time.time() - t0:.0f} s)", flush=True)
    return curve


def predict(net, D, ctx, s, blk, prep, chunk=32768):
    """Velocity predicted by a network (float or QAT) for a whole block, in the units of the labels."""
    torch = _torch()
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(D[s]["B"][blk]), chunk):
            out.append(net(s, torch.from_numpy(prep(D, ctx, s, blk, slice(i, i + chunk)))).numpy())
    return np.vstack(out) * ctx["ysd"][s] + ctx["ym"][s]


def train_float(D, ctx, seed=0, evalb=None, threads=None, verbose=True, **kw):
    cfg = {**TRAIN, **kw}
    _torch(threads, seed)
    net = float_net(list(D), cfg["dropout"])
    curve = fit_net(net, D, ctx, feats_float, cfg["epochs"], cfg["lr"], cfg["wd"], cfg["batch"], seed, evalb, verbose,
                    "float ")
    return net, curve


def convert(fnet, D, ctx, fmt=FMT, stride=8, q=0.999):
    """From the float network to the integer domain: one scale for the projection (the same for every session),
    a right shift per filter speed, and per neuron a weight scale and a right shift, chosen so that 99.9 % of the
    values of the fitting block (every stride-th bin) fit the formats. Deterministic: float64, fixed bins."""
    torch = _torch()
    lim, names, fit = limits(fmt), list(D), ctx["fit"]
    sd = {k: v.detach().numpy().astype(np.float64) for k, v in fnet.state_dict().items()}
    Pf = {s: sd[f"proj.{s}"] / ctx["sig"][s] for s in names}               # per unit of (x - r)
    kP = lim["PMAX"] / np.quantile(np.abs(np.concatenate([Pf[s].ravel() for s in names])), q)
    P_lat = {s: kP * Pf[s] for s in names}
    Pq = {s: np.clip(np.rint(P_lat[s]), -lim["PMAX"], lim["PMAX"]) for s in names}
    sz, a1 = [[] for _ in KS], []
    for s in names:
        j = np.arange(0, len(D[s]["B"][fit]), stride)
        Sz = np.einsum("pc,nkc->nkp", Pq[s], feats_int(D, ctx, s, fit, j).astype(np.float64))
        for ki in range(K):
            sz[ki].append(np.abs(Sz[:, ki]).ravel())
        with torch.no_grad():
            f = torch.einsum("pc,nkc->nkp", fnet.proj[s], torch.from_numpy(feats_float(D, ctx, s, fit, j)))
        a1.append(f.reshape(len(j), -1).numpy().astype(np.float64) @ sd["trunk.0.weight"].T + sd["trunk.0.bias"])
    shp = np.array([int(np.ceil(np.log2(np.quantile(np.concatenate(v), q) / lim["FMAX"]))) for v in sz])
    if np.any(shp + FZ < 0):
        raise ValueError(f"feature shifts {shp + FZ} below 0: raise FZ")
    kF = np.repeat(kP * 2.0 ** (np.array(KS) - ctx["a"] - shp), P)          # F = kF * (float feature), per input
    a1 = np.vstack(a1)

    def layer(W, b, k_in, a):
        """Integer weights (latent), bias, right shift and output scale of one layer; a: its float pre-activation."""
        Wn = W / k_in
        lam = lim["CMAX"] / np.maximum(np.abs(Wn).max(1), 1e-12)
        top = np.quantile(np.maximum(lam * a, 0.0), q, axis=0)
        E = np.maximum(0, np.ceil(np.log2(np.maximum(top, 1.0) / lim["HMAX"]))).astype(int)
        return lam[:, None] * Wn, lam * b, E, lam / 2.0 ** E

    C1_lat, D1_lat, E1, kH1 = layer(sd["trunk.0.weight"], sd["trunk.0.bias"], kF, a1)
    a2 = np.maximum(a1, 0.0) @ sd["trunk.3.weight"].T + sd["trunk.3.bias"]
    C2_lat, D2_lat, E2, kH2 = layer(sd["trunk.3.weight"], sd["trunk.3.bias"], kH1, a2)
    R_lat, tau, bo = {}, {}, {}
    for s in names:
        Wn = sd[f"out.{s}.weight"] / kH2
        tau[s] = lim["RMAX"] / np.maximum(np.abs(Wn).max(1), 1e-12)
        R_lat[s], bo[s] = tau[s][:, None] * Wn, sd[f"out.{s}.bias"]
    half = 2 ** (fmt["h_bits"] - 1)
    return {"fmt": dict(fmt), "kP": kP, "shp": shp, "P_lat": P_lat, "C1_lat": C1_lat, "D1_lat": D1_lat, "E1": E1,
            "D1S": 2.0 ** E1 * half, "C2_lat": C2_lat, "D2_lat": D2_lat, "E2": E2, "D2S": 2.0 ** E2 * half,
            "R_lat": R_lat, "tau": tau, "bo": bo}


def train_qat(D, ctx, conv, seed=0, evalb=None, verbose=True, **kw):
    cfg = {**TRAIN, **kw}
    _torch(None, seed)
    net = qat_net(list(D), conv, conv["fmt"])
    curve = []
    if cfg["qat_epochs"] > 0:
        curve = fit_net(net, D, ctx, feats_int, cfg["qat_epochs"], cfg["qat_lr"], 0.0, cfg["batch"], seed, evalb,
                        verbose, "QAT ")
    return net, curve


def export(qnet, conv, ctx):
    """The integer parameters of the trained QAT network, and the centring beta of each session."""
    torch = _torch()
    fmt, names = conv["fmt"], list(qnet.uP.keys())
    with torch.no_grad():
        q = {s: {k: np.rint(v.numpy()).astype(np.int64) for k, v in qnet.ints(s).items()} for s in names}
    s0 = names[0]
    shared = {"SH": (conv["shp"] + FZ).astype(np.int64), "C1": q[s0]["C1"], "D1": q[s0]["D1"], "E1": conv["E1"],
              "C2": q[s0]["C2"], "D2": q[s0]["D2"], "E2": conv["E2"], "TH": np.array(LEAN_TH, dtype=np.int64)}
    sessions = {s: {"Pq": q[s]["Pq"], "R": q[s]["R"],
                    "beta": np.rint(2.0 ** FZ * (q[s]["Pq"].astype(np.float64) @ ctx["r"][s])).astype(np.int64)}
                for s in names}
    return {"fmt": dict(fmt), "shared": shared, "sessions": sessions}


# ===================================================================================================== integer model
def deadband(V, th, held):
    """The dead-band of a LEAN layer: each column keeps the value last sent until the new value differs from it by
    more than th. V (T, E) int64; held (E,): the values held before V. Returns (held values per bin, last row)."""
    if th == 0:                      # every change is sent: the held values are V itself
        return V.copy(), (V[-1].copy() if len(V) else held.copy())
    out, cur = np.empty_like(V), held.copy()
    for t in range(len(V)):
        u = np.abs(V[t] - cur) > th
        cur[u] = V[t][u]
        out[t] = cur
    return out, cur


def golden(x, sp, sh, fmt, keep=False, chunk=32768):
    """The circuit's two outputs for a block of bins from reset, bit for bit: (T, 2) int64.
    x: active channels (T, 96) bool; sp: Pq, beta, R of the session; sh: the shared constants (TH: the dead-bands,
    (0, 0) when absent). keep=True also returns every intermediate value (for the tests of the Verilog; short blocks
    only)."""
    lim = limits(fmt)
    Pq, beta, R = (np.asarray(sp[k], dtype=np.int64) for k in ("Pq", "beta", "R"))
    SH, C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("SH", "C1", "D1", "E1", "C2", "D2", "E2"))
    th_f, th_h = (int(v) for v in sh.get("TH", (0, 0)))
    ks = np.array(KS, dtype=np.int64)[:, None]
    S = np.zeros((K, P), dtype=np.int64)
    Fu, H1u = np.zeros(K * P, dtype=np.int64), np.zeros(H1N, dtype=np.int64)      # the held values: 0 after reset
    out = np.empty((len(x), 2), dtype=np.int64)
    trace = {k: [] for k in ("acc", "z", "S", "F", "Fu", "H1", "H1u", "H2")}

    def mm(a, b):            # exact: every product and sum is an integer far below 2^53
        return np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)

    for i0 in range(0, len(x), chunk):
        acc = mm(np.asarray(x[i0:i0 + chunk]), Pq)
        z = (acc << FZ) - beta
        Sall = np.empty((len(acc), K, P), dtype=np.int64)
        for t in range(len(acc)):
            S = S - (S >> ks) + z[t]
            Sall[t] = S
        F = np.clip(Sall >> SH[:, None], lim["FMIN"], lim["FMAX"]).reshape(len(acc), K * P)
        Fb, Fu = deadband(F, th_f, Fu)
        H1 = np.clip((mm(Fb, C1) + D1) >> E1, 0, lim["HMAX"])
        H1b, H1u = deadband(H1, th_h, H1u)
        H2 = np.clip((mm(H1b, C2) + D2) >> E2, 0, lim["HMAX"])
        out[i0:i0 + len(acc)] = mm(H2, R)
        if keep:
            for k, v in (("acc", acc), ("z", z), ("S", Sall), ("F", F), ("Fu", Fb), ("H1", H1), ("H1u", H1b),
                         ("H2", H2)):
                trace[k].append(v)
    if keep:
        return out, {k: np.concatenate(v) for k, v in trace.items()}
    return out


def golden_stream(path, sp, sh, fmt, n_bins=None):
    """The same integer model written the way the circuit works, event by event, and fed by a testbench stream
    (one hex byte per line: 00..5f an active channel, ff the tick). Plain Python integers, whose >> always
    rounds down. An independent check of golden() and of the stream format. Returns a list of (out_x, out_y)."""
    lim = limits(fmt)
    Pq = [[int(v) for v in row] for row in sp["Pq"]]
    beta, R = [int(v) for v in sp["beta"]], [[int(v) for v in row] for row in sp["R"]]
    SH, D1, E1, D2, E2 = ([int(v) for v in sh[k]] for k in ("SH", "D1", "E1", "D2", "E2"))
    nz1 = [[(j, int(w)) for j, w in enumerate(row) if w] for row in sh["C1"]]     # zero weights: no work, no logic
    nz2 = [[(j, int(w)) for j, w in enumerate(row) if w] for row in sh["C2"]]
    th_f, th_h = (int(v) for v in sh.get("TH", (0, 0)))
    S, acc, outs = [[0] * P for _ in KS], [0] * P, []
    Fu, H1u = [0] * (K * P), [0] * H1N                   # LEAN: the values last sent to layer 1 and layer 2
    with open(path) as fh:
        for line in fh:
            tok = line.split("//")[0].strip()
            if not tok:
                continue
            v = int(tok, 16)
            if v != 0xFF:                                   # an event: add the 20 weights of channel v
                for p in range(P):
                    acc[p] += Pq[p][v]
                continue
            F = []                                          # the tick: filters, trunk, read-out
            for ki, k in enumerate(KS):
                row = S[ki]
                for p in range(P):
                    row[p] = row[p] - (row[p] >> k) + ((acc[p] << FZ) - beta[p])
                    F.append(min(lim["FMAX"], max(lim["FMIN"], row[p] >> SH[ki])))
            Fu = [f if abs(f - u) > th_f else u for f, u in zip(F, Fu)]
            H1 = [min(lim["HMAX"], max(0, (sum(w * Fu[j] for j, w in nz1[i]) + D1[i]) >> E1[i])) for i in range(H1N)]
            H1u = [h if abs(h - u) > th_h else u for h, u in zip(H1, H1u)]
            H2 = [min(lim["HMAX"], max(0, (sum(w * H1u[j] for j, w in nz2[m]) + D2[m]) >> E2[m])) for m in range(H2N)]
            outs.append(tuple(sum(R[a][m] * H2[m] for m in range(H2N)) for a in range(2)))
            acc = [0] * P
            if n_bins and len(outs) >= n_bins:
                break
    return outs


def fit_affine(out, y):
    """Read-out constants (a, b) per axis: least squares of the labels on the circuit's outputs."""
    aff = {}
    for i, a in enumerate("xy"):
        A = np.stack([out[:, i].astype(np.float64), np.ones(len(out))], axis=1)
        coef = np.linalg.lstsq(A, np.asarray(y[:, i], dtype=np.float64), rcond=None)[0]
        aff[a] = [float(coef[0]), float(coef[1])]
    return aff


def apply_affine(out, aff):
    return np.stack([aff[a][0] * out[:, i] + aff[a][1] for i, a in enumerate("xy")], axis=1)


def finish(model, D, ctx):
    """Run the integer model on the fitting block of every session and fit the read-out constants to it."""
    fit = ctx["fit"]
    for s in model["sessions"]:
        out = golden(D[s]["x"][fit], model["sessions"][s], model["shared"], model["fmt"])
        model["sessions"][s]["affine"] = fit_affine(out, D[s]["y"][fit])
        model["sessions"][s]["fit_r2"] = r2(apply_affine(out, model["sessions"][s]["affine"]), D[s]["y"][fit])
    return model


def score(model, D, blk):
    """R² of the integer model on a block of every session in D (from reset)."""
    return {s: r2(apply_affine(golden(D[s]["x"][blk], model["sessions"][s], model["shared"], model["fmt"]),
                               model["sessions"][s]["affine"]), D[s]["y"][blk]) for s in D}


def widths(model):
    """Signed register widths (bits) for which no value of the integer model can overflow, from the weights."""
    fmt, sh = model["fmt"], model["shared"]
    lim = limits(fmt)

    def bits(lo, hi):                                       # two's complement bits holding [lo, hi]
        return int(max(int(hi).bit_length(), int(-lo - 1).bit_length() if lo < 0 else 0)) + 1

    acc_lo = min(int(np.minimum(np.asarray(sp["Pq"]), 0).sum(1).min()) for sp in model["sessions"].values())
    acc_hi = max(int(np.maximum(np.asarray(sp["Pq"]), 0).sum(1).max()) for sp in model["sessions"].values())
    bmax = max(int(np.abs(np.asarray(sp["beta"])).max()) for sp in model["sessions"].values())
    zmax = max(-acc_lo, acc_hi) * 2 ** FZ + bmax
    C1, C2 = np.abs(np.asarray(sh["C1"])), np.abs(np.asarray(sh["C2"]))
    a1 = int((C1.sum(1) * -lim["FMIN"] + np.abs(np.asarray(sh["D1"]))).max())
    a2 = int((C2.sum(1) * lim["HMAX"] + np.abs(np.asarray(sh["D2"]))).max())
    o = max(int(np.abs(np.asarray(sp["R"])).sum(1).max()) for sp in model["sessions"].values()) * lim["HMAX"]
    return {"acc": bits(acc_lo, acc_hi), "z": bits(-zmax, zmax),
            "S": {str(k): bits(-(2 ** k) * (zmax + 1), 2 ** k * (zmax + 1)) for k in KS},
            "F": fmt["f_bits"], "A1": bits(-a1, a1), "H": fmt["h_bits"], "A2": bits(-a2, a2), "out": bits(-o, o)}


# ===================================================================================================== whole recipe
def train_all(D, fit="trval", fmt=FMT, seed=SEED, evalb=None, threads=None, verbose=True, **kw):
    """Float training, conversion, rounding-aware training, export, read-out constants: the trained model."""
    t0 = time.time()
    ctx = context(D, fit)
    fnet, fcurve = train_float(D, ctx, seed, evalb, threads, verbose, **kw)
    conv = convert(fnet, D, ctx, fmt)
    qnet, qcurve = train_qat(D, ctx, conv, seed, evalb, verbose, **kw)
    model = finish(export(qnet, conv, ctx), D, ctx)
    model["info"] = {"seed": seed, "fit": fit, "train": {**TRAIN, **kw}, "minutes": round((time.time() - t0) / 60, 1),
                     "a": ctx["a"], "kP": conv["kP"], "float_curve": fcurve, "qat_curve": qcurve}
    model["widths"] = widths(model)
    return model


def to_json(model):
    """The model as JSON text: numpy arrays become lists of Python numbers."""
    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return o
    return json.dumps(conv(model), indent=1)


def load_model(path=MODEL):
    return json.loads(Path(path).read_text())
