"""gamam_np.py: the training of GamAM-HW in NumPy only, so that a run gives the same weights on every computer.

FAQ.md of the challenge: training with PyTorch on an AMD processor ends with other weights than on the organisers'
Intel processor, while the starter design, which trains with NumPy only, gave the same files on both. This module is
the recipe of gamam_hw.train_all (float network, conversion to the integer formats, rounding-aware training, export,
read-out constants) with the two networks, their gradients, AdamW and the one-cycle schedule written in NumPy:
  - every product of matrices goes through BLAS (OpenBLAS, one thread, held to the Haswell kernels by the pipeline's
    OPENBLAS_CORETYPE=Haswell), in float32; no einsum, no exp or log, nothing that depends on the number of threads;
  - random numbers from numpy.random.default_rng(seed) only.
The data preparation, the conversion arithmetic, golden() and finish() are those of gamam_hw. A NumPy run does not
give the weights of a PyTorch run with the same seed (another initialisation and other rounding): it is another
seed of the same recipe.
"""
from __future__ import annotations

import math
import time

import numpy as np

import gamam_hw as g

F32 = np.float32


# ===================================================================================================== optimiser
class AdamW1C:
    """torch.optim.AdamW (betas 0.9/0.999, eps 1e-8) under torch's OneCycleLR defaults (30 % warm-up, cosine, lr from
    max_lr/25 to max_lr/25/1e4, beta1 cycled 0.95 -> 0.85 -> 0.95). A parameter without a gradient in a step is left
    alone, as torch does for a gradient of None (the other sessions' parameters)."""

    def __init__(self, params, lr, wd, total):
        self.p, self.lr, self.wd, self.total, self.k = params, lr, wd, total, 0
        self.m = {n: np.zeros_like(v) for n, v in params.items()}
        self.v = {n: np.zeros_like(v) for n, v in params.items()}
        self.t = dict.fromkeys(params, 0)

    def sched(self, k):
        lo, hi = self.lr / 25.0, self.lr
        end1, end2 = 0.3 * self.total - 1, self.total - 1
        cos = lambda a, b, pct: b + (a - b) / 2.0 * (1.0 + math.cos(math.pi * pct))
        if k <= end1:
            pct = k / end1
            return cos(lo, hi, pct), cos(0.95, 0.85, pct)
        pct = (k - end1) / (end2 - end1)
        return cos(hi, lo / 1e4, pct), cos(0.85, 0.95, pct)

    def step(self, grads):
        lr, b1 = self.sched(self.k)
        b2, eps = 0.999, 1e-8
        for n, gr in grads.items():
            p, m, v = self.p[n], self.m[n], self.v[n]
            self.t[n] += 1
            t = self.t[n]
            if self.wd:
                p *= F32(1.0 - lr * self.wd)
            m *= F32(b1)
            m += F32(1.0 - b1) * gr
            v *= F32(b2)
            v += F32(1.0 - b2) * (gr * gr)
            denom = np.sqrt(v) / F32(math.sqrt(1.0 - b2 ** t)) + F32(eps)
            p -= F32(lr / (1.0 - b1 ** t)) * (m / denom)
        self.k += 1


def _uniform(rng, shape, fan_in):
    b = 1.0 / math.sqrt(fan_in)
    return rng.uniform(-b, b, size=shape).astype(F32)


# ===================================================================================================== float network
class FloatNet:
    """GamAM in floating point, as gamam_hw.float_net: per-session projection (20 x 96), shared trunk with ReLU and
    dropout, per-session read-out. Initialised like PyTorch's defaults (Linear: uniform +-1/sqrt(fan_in))."""

    def __init__(self, names, seed, dropout=0.1):
        rng = np.random.default_rng([seed, 11])
        self.names, self.p_drop = list(names), dropout
        self.w = {}
        for s in self.names:
            self.w[f"proj.{s}"] = (rng.standard_normal((g.P, g.C)) / g.C ** 0.5).astype(F32)
        d = g.K * g.P
        for i, h in ((0, g.H1N), (3, g.H2N)):
            self.w[f"trunk.{i}.weight"] = _uniform(rng, (h, d), d)
            self.w[f"trunk.{i}.bias"] = _uniform(rng, (h,), d)
            d = h
        for s in self.names:
            self.w[f"out.{s}.weight"] = _uniform(rng, (2, d), d)
            self.w[f"out.{s}.bias"] = _uniform(rng, (2,), d)
        self.drop_rng = np.random.default_rng([seed, 12])

    def forward(self, s, gb, train=False):
        w, n = self.w, len(gb)
        G = gb.reshape(n * g.K, g.C)
        z = (G @ w[f"proj.{s}"].T).reshape(n, g.K * g.P)
        a1 = z @ w["trunk.0.weight"].T + w["trunk.0.bias"]
        h1 = np.maximum(a1, F32(0))
        m1 = m2 = None
        if train and self.p_drop > 0:
            m1 = (self.drop_rng.random(h1.shape, dtype=F32) >= self.p_drop).astype(F32) / F32(1 - self.p_drop)
            h1 = h1 * m1
        a2 = h1 @ w["trunk.3.weight"].T + w["trunk.3.bias"]
        h2 = np.maximum(a2, F32(0))
        if train and self.p_drop > 0:
            m2 = (self.drop_rng.random(h2.shape, dtype=F32) >= self.p_drop).astype(F32) / F32(1 - self.p_drop)
            h2 = h2 * m2
        out = h2 @ w[f"out.{s}.weight"].T + w[f"out.{s}.bias"]
        return out, (G, z, a1, h1, m1, a2, h2, m2)

    def grads(self, s, cache, dout):
        w = self.w
        G, z, a1, h1, m1, a2, h2, m2 = cache
        gr = {f"out.{s}.weight": dout.T @ h2, f"out.{s}.bias": dout.sum(0)}
        d = (dout @ w[f"out.{s}.weight"])
        if m2 is not None:
            d = d * m2
        d = d * (a2 > 0)
        gr["trunk.3.weight"], gr["trunk.3.bias"] = d.T @ h1, d.sum(0)
        d = d @ w["trunk.3.weight"]
        if m1 is not None:
            d = d * m1
        d = d * (a1 > 0)
        gr["trunk.0.weight"], gr["trunk.0.bias"] = d.T @ z, d.sum(0)
        dz = (d @ w["trunk.0.weight"]).reshape(len(d) * g.K, g.P)
        gr[f"proj.{s}"] = dz.T @ G
        return gr


# ===================================================================================================== QAT network
class QATNet:
    """The network with the circuit's rounding, as gamam_hw.qat_net: latent float parameters scaled to about 1; the
    forward pass uses their rounded values (straight-through gradients, zero outside the clamp ranges)."""

    def __init__(self, names, conv, fmt):
        lim = g.limits(fmt)
        self.lim, self.names = lim, list(names)
        self.lev = np.asarray(g.LEVELS[fmt["trunk"]], dtype=F32)
        self.thr = (self.lev[1:] + self.lev[:-1]) / 2
        T = lambda a: np.asarray(a, dtype=F32).copy()
        self.w = {}
        for s in self.names:
            self.w[f"uP.{s}"] = T(conv["P_lat"][s] / lim["PMAX"])
            self.w[f"uR.{s}"] = T(conv["R_lat"][s] / lim["RMAX"])
            self.w[f"bo.{s}"] = T(conv["bo"][s])
        self.w["uC1"], self.w["v1"] = T(conv["C1_lat"] / lim["CMAX"]), T(conv["D1_lat"] / conv["D1S"])
        self.w["uC2"], self.w["v2"] = T(conv["C2_lat"] / lim["CMAX"]), T(conv["D2_lat"] / conv["D2S"])
        self.fsc, self.e1, self.e2 = T(2.0 ** -conv["shp"]), T(2.0 ** -conv["E1"]), T(2.0 ** -conv["E2"])
        self.d1s, self.d2s = T(conv["D1S"]), T(conv["D2S"])
        self.tau = {s: T(conv["tau"][s]) for s in self.names}
        self.mask = {}                                    # optional fixed masks of C1, C2 (pruning experiments)

    def _int(self, x, m):
        r = np.round(x)
        return np.clip(r, -m, m), (np.abs(r) <= m)

    def _levels(self, x):
        top = float(self.lev[-1])
        xc = np.clip(x, -top, top)
        q = np.sign(xc) * self.lev[np.searchsorted(self.thr, np.abs(xc), side="left")]
        return q.astype(F32), ((x >= -top) & (x <= top))

    def ints(self, s, masks=False):
        lim, w = self.lim, self.w
        Pq, mP = self._int(w[f"uP.{s}"] * F32(lim["PMAX"]), lim["PMAX"])
        C1, mC1 = self._levels(w["uC1"] * F32(lim["CMAX"]))
        C2, mC2 = self._levels(w["uC2"] * F32(lim["CMAX"]))
        if "C1" in self.mask:
            C1, mC1 = C1 * self.mask["C1"], mC1 * (self.mask["C1"] > 0)
        if "C2" in self.mask:
            C2, mC2 = C2 * self.mask["C2"], mC2 * (self.mask["C2"] > 0)
        R, mR = self._int(w[f"uR.{s}"] * F32(lim["RMAX"]), lim["RMAX"])
        q = {"Pq": Pq, "C1": C1, "D1": np.round(w["v1"] * self.d1s), "C2": C2, "D2": np.round(w["v2"] * self.d2s),
             "R": R}
        return (q, {"Pq": mP, "C1": mC1, "C2": mC2, "R": mR}) if masks else q

    def forward(self, s, gz, train=False):
        lim = self.lim
        q, mk = self.ints(s, masks=True)
        n = len(gz)
        G = gz.reshape(n * g.K, g.C)
        xF = (G @ q["Pq"].T).reshape(n, g.K, g.P) * self.fsc[:, None]
        fl = np.floor(xF)
        mF = ((fl >= lim["FMIN"]) & (fl <= lim["FMAX"])).reshape(n, g.K * g.P)
        F = np.clip(fl, lim["FMIN"], lim["FMAX"]).reshape(n, g.K * g.P)
        y1 = (F @ q["C1"].T + q["D1"]) * self.e1
        f1 = np.floor(y1)
        m1, H1 = (f1 >= 0) & (f1 <= lim["HMAX"]), np.clip(f1, 0, lim["HMAX"])
        y2 = (H1 @ q["C2"].T + q["D2"]) * self.e2
        f2 = np.floor(y2)
        m2, H2 = (f2 >= 0) & (f2 <= lim["HMAX"]), np.clip(f2, 0, lim["HMAX"])
        out = (H2 @ q["R"].T) / self.tau[s] + self.w[f"bo.{s}"]
        return out, (q, mk, G, F, mF, H1, m1, H2, m2)

    def grads(self, s, cache, dout):
        lim = self.lim
        q, mk, G, F, mF, H1, m1, H2, m2 = cache
        gr = {f"bo.{s}": dout.sum(0)}
        do = dout / self.tau[s]
        gr[f"uR.{s}"] = (do.T @ H2) * mk["R"] * F32(lim["RMAX"])
        d = (do @ q["R"]) * m2 * self.e2
        gr["uC2"], gr["v2"] = (d.T @ H1) * mk["C2"] * F32(lim["CMAX"]), d.sum(0) * self.d2s
        d = (d @ q["C2"]) * m1 * self.e1
        gr["uC1"], gr["v1"] = (d.T @ F) * mk["C1"] * F32(lim["CMAX"]), d.sum(0) * self.d1s
        dF = ((d @ q["C1"]) * mF).reshape(len(d), g.K, g.P) * self.fsc[:, None]
        gr[f"uP.{s}"] = (dF.reshape(len(d) * g.K, g.P).T @ G) * mP_scale(mk["Pq"], lim["PMAX"])
        return gr


def mP_scale(mask, pmax):
    return mask * F32(pmax)


# ===================================================================================================== training
def fit(net, D, ctx, prep, epochs, lr, wd=0.0, batch=1024, seed=0, verbose=True, tag=""):
    """gamam_hw.fit_net in NumPy: batches of one session at a time in a shuffled order, mean over the batch of the
    squared error summed over the two axes, AdamW under the one-cycle schedule, the weights of the last epoch."""
    rng = np.random.default_rng(seed)
    fit_b, names = ctx["fit"], list(D)
    Y = {s: ((D[s]["y"][fit_b] - ctx["ym"][s]) / ctx["ysd"][s]).astype(F32) for s in names}
    nb = {s: len(Y[s]) // batch for s in names}
    opt = AdamW1C(net.w, lr, wd, epochs * sum(nb.values()))
    t0 = time.time()
    for ep in range(epochs):
        order = rng.permutation(np.concatenate([np.full(nb[s], i) for i, s in enumerate(names)]))
        perm = {s: rng.permutation(len(Y[s])) for s in names}
        ptr = dict.fromkeys(names, 0)
        for i in order:
            s = names[i]
            j = np.sort(perm[s][ptr[s]:ptr[s] + batch])
            ptr[s] += batch
            out, cache = net.forward(s, prep(D, ctx, s, fit_b, j).astype(F32), train=True)
            dout = (F32(2.0 / len(j)) * (out - Y[s][j])).astype(F32)
            opt.step(net.grads(s, cache, dout))
        if verbose:
            print(f"    {tag}epoch {ep + 1:2d}  ({time.time() - t0:.0f} s)", flush=True)


def convert(net, D, ctx, fmt=g.FMT, stride=8, q=0.999):
    """gamam_hw.convert for a FloatNet: the same arithmetic (float64), the float features through NumPy."""
    lim, names, fit_b = g.limits(fmt), list(D), ctx["fit"]
    sd = {k: v.astype(np.float64) for k, v in net.w.items()}
    Pf = {s: sd[f"proj.{s}"] / ctx["sig"][s] for s in names}
    kP = lim["PMAX"] / np.quantile(np.abs(np.concatenate([Pf[s].ravel() for s in names])), q)
    P_lat = {s: kP * Pf[s] for s in names}
    Pq = {s: np.clip(np.rint(P_lat[s]), -lim["PMAX"], lim["PMAX"]) for s in names}
    sz, a1 = [[] for _ in g.KS], []
    for s in names:
        j = np.arange(0, len(D[s]["B"][fit_b]), stride)
        gi = g.feats_int(D, ctx, s, fit_b, j).astype(np.float64)
        Sz = (gi.reshape(len(j) * g.K, g.C) @ Pq[s].T).reshape(len(j), g.K, g.P)
        for ki in range(g.K):
            sz[ki].append(np.abs(Sz[:, ki]).ravel())
        gf = g.feats_float(D, ctx, s, fit_b, j).astype(F32)
        f = (gf.reshape(len(j) * g.K, g.C) @ net.w[f"proj.{s}"].T).reshape(len(j), -1)
        a1.append(f.astype(np.float64) @ sd["trunk.0.weight"].T + sd["trunk.0.bias"])
    shp = np.array([int(np.ceil(np.log2(np.quantile(np.concatenate(v), q) / lim["FMAX"]))) for v in sz])
    if np.any(shp + g.FZ < 0):
        raise ValueError(f"feature shifts {shp + g.FZ} below 0: raise FZ")
    kF = np.repeat(kP * 2.0 ** (np.array(g.KS) - ctx["a"] - shp), g.P)
    a1 = np.vstack(a1)

    def layer(W, b, k_in, a):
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


def export(qnet, conv, ctx):
    """gamam_hw.export for a QATNet."""
    names = qnet.names
    q = {s: {k: np.rint(v).astype(np.int64) for k, v in qnet.ints(s).items()} for s in names}
    s0 = names[0]
    shared = {"SH": (conv["shp"] + g.FZ).astype(np.int64), "C1": q[s0]["C1"], "D1": q[s0]["D1"], "E1": conv["E1"],
              "C2": q[s0]["C2"], "D2": q[s0]["D2"], "E2": conv["E2"]}
    sessions = {s: {"Pq": q[s]["Pq"], "R": q[s]["R"],
                    "beta": np.rint(2.0 ** g.FZ * (q[s]["Pq"].astype(np.float64) @ ctx["r"][s])).astype(np.int64)}
                for s in names}
    return {"fmt": dict(conv["fmt"]), "shared": shared, "sessions": sessions}


def train_all(D, fit_b="trval", fmt=g.FMT, seed=g.SEED, verbose=True, **kw):
    """gamam_hw.train_all in NumPy: float training, conversion, rounding-aware training, export, read-out constants."""
    cfg = {**g.TRAIN, **kw}
    t0 = time.time()
    ctx = g.context(D, fit_b)
    fnet = FloatNet(list(D), seed, cfg["dropout"])
    fit(fnet, D, ctx, g.feats_float, cfg["epochs"], cfg["lr"], cfg["wd"], cfg["batch"], seed, verbose, "float ")
    conv = convert(fnet, D, ctx, fmt)
    qnet = QATNet(list(D), conv, fmt)
    if cfg["qat_epochs"] > 0:
        fit(qnet, D, ctx, g.feats_int, cfg["qat_epochs"], cfg["qat_lr"], 0.0, cfg["batch"], seed, verbose, "QAT ")
    model = g.finish(export(qnet, conv, ctx), D, ctx)
    model["info"] = {"trainer": "numpy (gamam_np.py)", "seed": seed, "fit": fit_b, "train": cfg,
                     "minutes": round((time.time() - t0) / 60, 1), "a": ctx["a"], "kP": conv["kP"]}
    model["widths"] = g.widths(model)
    return model
