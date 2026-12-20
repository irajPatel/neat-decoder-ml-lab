#!/usr/bin/env python3
"""Hyper Grey's accuracy ideas on our members: one read-out over the INSIDE of every network (traces of the hidden
units) instead of an average of the networks' outputs, and recency weighting of the fitting bins.
Members: our GamAM nets (last hidden layer, 48 units, lean dead-band (2,1); traces with leak shifts 0 (direct), 4, 7)
and the published spiking decoder masiha_1 (3 networks; spike traces with leak shifts 3, 5).
Read-outs compared (per session and axis):
  avg     equal average of the members' calibrated outputs (what we used so far)
  stack   ridge on the members' outputs
  inside  ridge on all traces (standardised), recency weights 1 + r * window/11 over 12 windows of the fitting data
Each block is replayed from reset; fitting uses every 4th bin.
Stage 'val' (choose settings): members trained on the TRAINING block only (ours: drift models; the spiking net is
  the published one, trained by its team on train + val, so its part is in-sample here), fit on train, score val.
Stage 'test': members trained on train + val, fit on train + val, score test once with the settings given.
Usage: hg.py val <ours.json> ...            hg.py test <lam> <r> <ours.json> ...      appends to hgideas/hg.tsv"""
import importlib.util, json, re, sys, time
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1]; ROOT = RES.parent; REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(RES))
import gamam_hw as g, hybrid_rate as hr, snn_rebuild as sr
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
stage = sys.argv[1]
if stage == "val":
    grid = [(lam, r) for lam in [float(v) for v in __import__("os").environ.get("LAMS", "0.01,0.1,1,10").split(",")] for r in (0.0, 1.0, 3.0)]; paths = sys.argv[2:]
    fit_blocks, ev_block = ("train",), "val"
else:
    grid = [(float(sys.argv[2]), float(sys.argv[3]))]; paths = sys.argv[4:]
    fit_blocks, ev_block = ("train", "val"), "test"
models = [json.loads(Path(p).read_text()) for p in paths]

def snn_model(s):
    sub = REPO / "submissions" / "masiha_1"
    spec = importlib.util.spec_from_file_location("m2", sub / "pipeline" / "snn_m2.py")
    m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2)
    gen = sub / "rtl" / "gen" / s
    aff = json.loads((gen / "affine.json").read_text()); cfg = (gen / "neat_config.vh").read_text()
    H = aff["H"] if "H" in aff else int(re.search(r"`define NEAT_H (\d+)", cfg).group(1))
    G = int(re.search(r"`define NEAT_GROUP (\d+)", cfg).group(1)); R = len(aff["k2"]); wb = int(aff.get("w_bits", 8))
    W1, Wr = sr.rom(gen / "neat_weights.vh", H, G); B, W2 = sr.image(gen / "neat_weights.hex", H, R, wb)
    kw = dict(k1=sr.k1_of(cfg, H), k2=aff["k2"], s2=aff["s2"], theta=256, v_bits=aff["v_bits"], hp=aff["hp"])
    if "w_bits" in aff: kw["w_bits"] = wb
    if "frac" in aff: kw["frac"] = aff["frac"]
    return m2.M2(W1, Wr, B, W2, **kw)

def db(V, t):
    o, cur = np.empty_like(V), np.zeros(V.shape[1], V.dtype)
    for i in range(len(V)):
        u = np.abs(V[i] - cur) > t; cur[u] = V[i][u]; o[i] = cur
    return o

def gamam(m, x, s):
    """(output, H2) of the lean integer model"""
    sh, fmt = m["shared"], m["fmt"]; lim = g.limits(fmt); sp = m["sessions"][s]
    C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "E1", "C2", "D2", "E2"))
    _, tr = g.golden(x, sp, sh, fmt, keep=True)
    H1 = np.clip((mm(db(tr["F"], 2), C1) + D1) >> E1, 0, lim["HMAX"]); H2 = np.clip((mm(db(H1, 1), C2) + D2) >> E2, 0, lim["HMAX"])
    return mm(H2, np.asarray(sp["R"], dtype=np.int64)).astype(np.float64), H2

def traces(V, shifts):
    """leaky traces tr = (1 - 2^-k) tr + v (k = 0: v itself), float32, all shifts side by side"""
    V = V.astype(np.float32); out = []
    for k in shifts:
        if k == 0: out.append(V); continue
        a = np.float32(1 - 2.0 ** -k); t = np.zeros(V.shape[1], np.float32); o = np.empty_like(V)
        for i in range(len(V)):
            t = a * t + V[i]; o[i] = t
        out.append(o)
    return np.concatenate(out, 1)

def members(s, x):
    """outputs (list of (T,2)) and inside traces (T, n) of all members on one block from reset"""
    outs, ins = [], []
    for m in models:
        o, H2 = gamam(m, x, s); outs.append(o); ins.append(traces(H2, (0, 4, 7)))
    Y, _, raster = snn_model(s).run(x, return_spikes=True)
    outs.append(Y.astype(np.float64)); ins.append(traces(raster, (3, 5)))
    return outs, np.concatenate(ins, 1)

def ridge(X, y, w, lam):
    """weighted ridge on standardised columns + intercept; lam relative to the weighted bin count"""
    mu = np.average(X, 0, w); sd = np.sqrt(np.average((X - mu) ** 2, 0, w)) + 1e-6
    Z = (X - mu) / sd; Zw = Z * w[:, None]; ym = np.average(y, 0, w)
    A = Z.T @ Zw + lam * w.sum() * np.eye(Z.shape[1]) / 1000.0
    coef = np.linalg.solve(A, Zw.T @ (y - ym))
    return lambda Xn: ((Xn - mu) / sd) @ coef + ym

res = {}
t0 = time.time()
for s in hr.SESSIONS:
    spk, vel, b = g.load(REPO / "data" / "prepared" / f"{s}.npz")
    Of, If, Yf, Wpos = [], [], [], []
    for blk in fit_blocks:                       # each block from reset, every 4th bin kept
        o, I = members(s, spk[b[blk]]); sel = slice(0, None, 4)
        Of.append([v[sel] for v in o]); If.append(I[sel]); Yf.append(vel[b[blk]][sel])
    Of = [np.concatenate([o[k] for o in Of]) for k in range(len(Of[0]))]; If = np.concatenate(If).astype(np.float64); Yf = np.concatenate(Yf)
    win = np.minimum((np.arange(len(Yf)) * 12) // len(Yf), 11)
    Oe, Ie = members(s, spk[b[ev_block]]); Ye = vel[b[ev_block]]
    cal = [ridge(o, Yf, np.ones(len(Yf)), 0.0) for o in Of]           # each member's own calibration
    pe = [c(o) for c, o in zip(cal, Oe)]
    res.setdefault(("avg", 0, 0), []).append(hr.r2(np.mean(pe, 0), Ye))
    for lam, r in grid:
        w = 1.0 + r * win / 11.0
        St = np.concatenate(Of, 1); res.setdefault(("stack", lam, r), []).append(hr.r2(ridge(St, Yf, w, lam)(np.concatenate(Oe, 1)), Ye))
        res.setdefault(("inside", lam, r), []).append(hr.r2(ridge(If, Yf, w, lam)(Ie.astype(np.float64)), Ye))
    print(f"  {s} done ({time.time() - t0:.0f} s, {If.shape[1]} inside signals)", flush=True)
lines = [f"{stage}\t{' + '.join(Path(p).stem for p in paths)} + masiha_1"]
for (kind, lam, r), v in res.items():
    lines.append(f"  {kind:6s} lam {lam:<5} recency {r:<3}  {np.mean(v):.4f}  ({' '.join(f'{x:.3f}' for x in v)})")
print("\n".join(lines))
with open(Path(__file__).parent / "hg.tsv", "a") as f: f.write("\n".join(lines) + "\n")
