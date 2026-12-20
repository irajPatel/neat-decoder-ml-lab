#!/usr/bin/env python3
"""Drift, step 3: two remedies trained in from the start (NumPy trainer, so every run repeats bit for bit).
  aug=<sigma>   drift augmentation: during training only, each sample's filter-bank input of each channel is
                multiplied by a random gain exp(sigma * N(0,1)) (a channel that fires more or less than usual, without
                the centring knowing it). The circuit is unchanged.
  ac=<ka>       adaptive centring IN THE CIRCUIT: the fixed centring beta = Pq r is replaced by a slow running mean of
                the event sums, per projection, leak 2^-ka per bin, started at beta (a trained constant). Trained with
                the same tracker (per channel, in float) so the network learns to use it. Costs 20 accumulators.
Honest protocol: network and read-out constants from the TRAINING block only; R² on the validation block (choose
here) and on the test block (look only at the end). Integer model with the tracker = golden() with z from the tracker.
Usage: drift/exp.py <seed> [aug=s] [ac=ka] [recipe key=value ...]        appends to drift/exp.tsv"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "research"))
import gamam_hw as g, gamam_np as gn, hybrid_rate as hr
seed = int(sys.argv[1]); opt = dict(a.split("=") for a in sys.argv[2:])
aug = float(opt.pop("aug", 0)); ac = int(opt.pop("ac", 0))
drop = float(opt.pop("drop", 0)); rec = float(opt.pop("rec", 0)); smooth = float(opt.pop("smooth", 0)); ae = float(opt.pop("ae", 0))
kw = {k: (int(v) if k in ("epochs", "qat_epochs", "batch") else float(v)) for k, v in opt.items()}
tag = f"s{seed}_aug{aug}_ac{ac}" + (f"_drop{drop}" if drop else "") + (f"_rec{rec:g}" if rec else "") + (f"_sm{smooth:g}" if smooth else "") + (f"_ae{ae:g}" if ae else "") + "".join(f"_{k}{v}" for k, v in kw.items())

def tracker(x, r0, ka):
    """per-channel running mean of the spikes, the value BEFORE each bin's update (causal), started at r0"""
    m = np.empty(x.shape, np.float32); cur = r0.astype(np.float64).copy(); a = 2.0 ** -ka
    xf = x.astype(np.float64)
    for t in range(len(x)):
        m[t] = cur; cur += (xf[t] - cur) * a
    return m

D = g.prepare(ROOT.parent / "data" / "prepared", blocks=("train",), verbose=False)
if ac:
    for s in D:
        x = D[s]["x"]["train"]
        D[s]["Bm"] = {"train": g.bank(tracker(x, x.mean(0, dtype=np.float64), ac))}
    _ff, _fi = g.feats_float, g.feats_int
    def feats_int(D, ctx, s, blk, j):
        return D[s]["B"][blk][j].astype(np.float32) - D[s]["Bm"][blk][j].astype(np.float32)
    def feats_float(D, ctx, s, blk, j):
        sc = (2.0 ** (ctx["a"] - np.array(g.KS))).astype(np.float32)
        return feats_int(D, ctx, s, blk, j) * sc[:, None] / ctx["sig"][s].astype(np.float32)
    g.feats_float, g.feats_int = feats_float, feats_int
if aug:
    # a random gain per sample and channel on the spikes. Without the tracker only the bank part scales
    # (gain*B - r L); with it the tracker follows the scaled rate too, so the whole feature scales.
    rng = np.random.default_rng([seed, 21]); _fit = gn.fit
    def fit(net, D, ctx, prep, *a, **k):
        def prep_aug(D, ctx, s, blk, j):
            f = prep(D, ctx, s, blk, j)
            gain = np.exp(aug * rng.standard_normal((f.shape[0], 1, f.shape[2]))).astype(np.float32)
            if ac:
                return f * gain
            bank = D[s]["B"][blk][j].astype(np.float32)
            if prep.__name__ == "feats_float":
                bank = bank * (2.0 ** (ctx["a"] - np.array(g.KS))).astype(np.float32)[:, None] / ctx["sig"][s].astype(np.float32)
            return f + (gain - 1) * bank
        prep_aug.__name__ = prep.__name__
        return _fit(net, D, ctx, prep_aug, *a, **k)
    gn.fit = fit


# ---- the four training ideas (2026-12-19). All act on training only; the circuit is unchanged.
if smooth:      # smoothed targets: zero-phase Gaussian (sigma in bins) of the TRAINING labels only
    k = np.arange(-int(4 * smooth), int(4 * smooth) + 1); ker = np.exp(-0.5 * (k / smooth) ** 2); ker /= ker.sum()
    for s in D:
        y = D[s]["y"]["train"]; D[s]["y"]["train"] = np.stack([np.convolve(y[:, i], ker, mode="same") for i in range(2)], 1)
if drop:        # event dropping (Hyper Grey's form): each sample and channel keeps a fraction U(1-drop, 1) of its
    rngd = np.random.default_rng([seed, 22]); _fitd = gn.fit      # events, rescaled by 1/(1-drop/2)
    def fit_drop(net, D, ctx, prep, *a, **k):
        def prep_d(D, ctx, s, blk, j):
            f = prep(D, ctx, s, blk, j)
            gain = ((1 - drop * rngd.random((f.shape[0], 1, f.shape[2]))) / (1 - drop / 2)).astype(np.float32)
            bank = D[s]["B"][blk][j].astype(np.float32)
            if prep.__name__ == "feats_float":
                bank = bank * (2.0 ** (ctx["a"] - np.array(g.KS))).astype(np.float32)[:, None] / ctx["sig"][s].astype(np.float32)
            return f + (gain - 1) * bank
        prep_d.__name__ = prep.__name__
        return _fitd(net, D, ctx, prep_d, *a, **k)
    gn.fit = fit_drop
if rec:         # recent data first: training samples drawn with weight 0.5^(age / rec), age in bins from the end
    _REAL_RNG = np.random.default_rng
    class RecGen:
        def __init__(self, seed): self.r = _REAL_RNG(seed)
        def permutation(self, x):
            if isinstance(x, (int, np.integer)) and int(x) in NBINS:
                w = 0.5 ** ((x - 1 - np.arange(x)) / rec); return self.r.choice(x, size=x, replace=True, p=w / w.sum())
            return self.r.permutation(x)
    NBINS = {len(D[s]["y"]["train"]) for s in D}
    _orig_fit = gn.fit
    def fit_rec(net, D, ctx, prep, epochs, lr, wd=0.0, batch=1024, seed=0, verbose=True, tag=""):
        real = _REAL_RNG
        gn.np.random.default_rng = lambda s=None: RecGen(s) if s == seed else real(s)
        try: return _orig_fit(net, D, ctx, prep, epochs, lr, wd, batch, seed, verbose, tag)
        finally: gn.np.random.default_rng = real
    gn.fit = fit_rec
if ae:          # side task: a per-session head reconstructs the k=5 filter of the 96 channels from the last hidden
    class AENet(gn.FloatNet):                       # layer; float training only, the head is thrown away
        def __init__(self, names, seed, dropout=0.1):
            super().__init__(names, seed, dropout); r = np.random.default_rng([seed, 31])
            for s in self.names:
                self.w[f"ae.{s}.weight"] = gn._uniform(r, (g.C, g.H2N), g.H2N); self.w[f"ae.{s}.bias"] = gn._uniform(r, (g.C,), g.H2N)
        def forward(self, s, gb, train=False):
            out, c = super().forward(s, gb, train)
            if not train: return out, c
            tgt = gb[:, g.KS.index(5), :]; rec_ = c[6] @ self.w[f"ae.{s}.weight"].T + self.w[f"ae.{s}.bias"]
            return out, c + (rec_, tgt)
        def grads(self, s, cache, dout):
            if len(cache) == 8: return super().grads(s, cache, dout)
            rec_, tgt = cache[8], cache[9]; n = len(rec_)
            dr = (np.float32(ae * 2.0 * 2.0 / (n * g.C)) * (rec_ - tgt)).astype(np.float32)
            Wo = self.w[f"out.{s}.weight"]; Wa = self.w[f"ae.{s}.weight"]
            # fold the head into the read-out: d h2 = dout Wo + dr Wa, by extending dout and Wo
            self.w[f"out.{s}.weight"] = np.concatenate([Wo, Wa]); gr = super().grads(s, cache[:8], np.concatenate([dout, dr], 1))
            self.w[f"out.{s}.weight"] = Wo
            G = gr.pop(f"out.{s}.weight"); gr[f"out.{s}.weight"], gr[f"ae.{s}.weight"] = G[:2], G[2:]
            gr[f"out.{s}.bias"] = dout.sum(0); gr[f"ae.{s}.bias"] = dr.sum(0)
            return gr
    gn.FloatNet = AENet

t0 = time.time()
model = gn.train_all(D, fit_b="train", seed=seed, verbose=False, **kw)
model["drift"] = {"aug": aug, "ac": ac}
(ROOT / "research" / "models" / f"gamam_drift_{tag}.json").write_text(g.to_json(model) + "\n")

mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
def integer(x, sp, sh, fmt):
    """golden() with the optional tracker: z = (acc << FZ) - (mu >> ka), mu += (acc << FZ) - (mu >> ka)"""
    lim = g.limits(fmt)
    Pq, beta, R = (np.asarray(sp[k], dtype=np.int64) for k in ("Pq", "beta", "R"))
    SH, C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("SH", "C1", "D1", "E1", "C2", "D2", "E2"))
    A = mm(np.asarray(x), Pq) << g.FZ
    if ac:
        mu = beta << ac; z = np.empty_like(A)
        for t in range(len(A)):
            z[t] = A[t] - (mu >> ac); mu += A[t] - (mu >> ac)
    else:
        z = A - beta
    ks = np.array(g.KS)[:, None]; S = np.zeros((g.K, g.P), np.int64); Sall = np.empty((len(z), g.K, g.P), np.int64)
    for t in range(len(z)):
        S = S - (S >> ks) + z[t]; Sall[t] = S
    F = np.clip(Sall >> SH[:, None], lim["FMIN"], lim["FMAX"]).reshape(len(z), -1)
    H1 = np.clip((mm(F, C1) + D1) >> E1, 0, lim["HMAX"]); H2 = np.clip((mm(H1, C2) + D2) >> E2, 0, lim["HMAX"])
    return mm(H2, R)

res = {"val": [], "test": []}
for s in hr.SESSIONS:
    spk, vel, b = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz")
    sp = model["sessions"][s]
    aff = g.fit_affine(integer(spk[b["train"]], sp, model["shared"], model["fmt"]), vel[b["train"]])   # train block only
    for blk in ("val", "test"):
        res[blk].append(g.r2(g.apply_affine(integer(spk[b[blk]], sp, model["shared"], model["fmt"]), aff), vel[b[blk]]))
import os
if os.environ.get("HIDE_TEST") == "1": res["test"] = [float("nan")] * 3
line = (f"{tag}\tval {np.mean(res['val']):.4f} ({' '.join(f'{v:.3f}' for v in res['val'])})\t"
        f"test {np.mean(res['test']):.4f} ({' '.join(f'{v:.3f}' for v in res['test'])})\t{time.time() - t0:.0f} s")
print(line, flush=True)
with open(Path(__file__).parent / "exp.tsv", "a") as f: f.write(line + "\n")
