#!/usr/bin/env python3
"""Score thrifty GamAM variants: per dead-band setting (th_f, th_h), with the read-out constants refitted on train +
validation through the dead-banded integer model (as ravi_gamam_lean): test R² alone, R² in the mix J.d'Arc + 2
spiking nets + this model (equal average, mean over the 15 re-trained spiking pairs), values sent per bin to layer 1
and layer 2 (and nonzero H2), and a power estimate before place and route: the per-block formula of
lean_deadband.py (it predicted 4.58 µW for the lean chip, measured 4.48). Writes lean/thrifty_<tag>.json.
Usage: thrifty_eval.py <model.json> <tag> [th_f,th_h ...]   (default 0,0 2,1 4,2)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "research"))
import gamam_hw as g, hybrid_rate as hr
model = json.loads(Path(sys.argv[1]).read_text()); tag = sys.argv[2]
g.KS = tuple(model.get("KS", g.KS)); g.K = len(g.KS)
settings = [tuple(int(v) for v in a.split(",")) for a in sys.argv[3:]] or [(0, 0), (2, 1), (4, 2)]
sh, fmt = model["shared"], model["fmt"]; lim = g.limits(fmt)
SH, C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("SH", "C1", "D1", "E1", "C2", "D2", "E2"))
NF = g.K * g.P
BLOCKS = {"L1": (6.44, 0.07), "L2": (1.62, 0.03), "glue": (2.79, 0.14), "filters": (0.20, 0.08), "cfg": (0.01, 0.0)}
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)

def feats(x, sp):
    Pq, beta = np.asarray(sp["Pq"], dtype=np.int64), np.asarray(sp["beta"], dtype=np.int64)
    z = (mm(np.asarray(x), Pq) << g.FZ) - beta
    ks = np.array(g.KS)[:, None]; S = np.zeros((g.K, g.P), np.int64); out = np.empty((len(z), g.K, g.P), np.int64)
    for t in range(len(z)):
        S = S - (S >> ks) + z[t]; out[t] = S
    return np.clip(out >> SH[:, None], lim["FMIN"], lim["FMAX"]).reshape(len(z), NF)

def deadband(V, th):
    if th == 0: return V
    out, cur = np.empty_like(V), np.zeros(V.shape[1], V.dtype)
    for t in range(len(V)):
        u = np.abs(V[t] - cur) > th; cur[u] = V[t][u]; out[t] = cur
    return out

def net(F, sp, st):
    Fu = deadband(F, st[0]); H1 = np.clip((mm(Fu, C1) + D1) >> E1, 0, lim["HMAX"])
    H1u = deadband(H1, st[1]); H2 = np.clip((mm(H1u, C2) + D2) >> E2, 0, lim["HMAX"])
    return mm(H2, np.asarray(sp["R"], dtype=np.int64)), Fu, H1u, H2

data = {}
for s in hr.SESSIONS:
    spk, vel, b = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz")
    tv = np.concatenate([b["train"], b["val"]])
    sp = model["sessions"][s]
    data[s] = (feats(spk[tv], sp), vel[tv], feats(spk[b["test"]], sp), vel[b["test"]].astype(float), int(spk[b["test"]].sum()))
jd = hr.preds("jdarc_1"); snn = {}
for i, s in enumerate(hr.SESSIONS):
    z = np.load(ROOT / "research" / "snn_retrain" / f"test_{s}.npz")
    for k, n in enumerate(z["sets"]):
        if str(n).count(",") == 1: snn.setdefault(str(n), [None] * 3)[i] = z["Y"][:, k] * z["a"][k] + z["b"][k]
nch = lambda V: float((np.diff(np.vstack([np.zeros((1, V.shape[1]), V.dtype), V]), axis=0) != 0).sum(1).mean())
rep = {}
print(f"{tag}: features {NF} (KS {g.KS}, f_bits {fmt['f_bits']}); F changes per bin "
      f"{np.mean([nch(d[2]) for d in data.values()]):.1f}", flush=True)
for st in settings:
    preds, w = [], {"f": 0.0, "h1": 0.0, "h2": 0.0, "ev": 0.0, "n": 0}
    for i, (s, (Ftv, ytv, Fte, yte, ev)) in enumerate(data.items()):
        sp = model["sessions"][s]
        aff = g.fit_affine(net(Ftv, sp, st)[0], ytv)
        out, Fu, H1u, H2 = net(Fte, sp, st)
        preds.append(g.apply_affine(out, aff))
        T = len(Fte); w["f"] += nch(Fu) * T; w["h1"] += nch(H1u) * T; w["h2"] += float((H2 != 0).sum(1).mean()) * T
        w["ev"] += ev; w["n"] += T
    wm = {k: w[k] / w["n"] for k in ("f", "h1", "h2", "ev")}
    alone = [hr.r2(preds[i], data[s][3]) for i, s in enumerate(data)]
    mix = [np.mean([hr.r2((jd[i] + snn[n][i] + preds[i]) / 3, data[s][3]) for i, s in enumerate(data)]) for n in snn]
    cyc_now = 253 + 2 * wm["ev"]; cyc = 9 + wm["f"] + wm["h1"] + wm["h2"] + 2 * wm["ev"]
    n1, n2 = C1.shape[0], C2.shape[0]   # hidden sizes: each send updates n1 (L1) or n2 (L2) neurons
    ratio = {"L1": wm["f"] / 100 * NF / 100 * n1 / 96, "L2": wm["h1"] / 96 * n2 / 48, "glue": cyc / cyc_now, "filters": g.K / 5, "cfg": 1.0}
    pw = sum(l + (t - l) * ratio[b] for b, (t, l) in BLOCKS.items())
    rep[f"{st[0]},{st[1]}"] = {"alone": alone, "mix_mean": float(np.mean(mix)), "mix_min": float(np.min(mix)),
                              "mix_pass": float(np.mean(np.array(mix) >= hr.TARGET)), "work": wm, "cycles": cyc, "power_est_uW": pw}
    print(f"  dead-band {st}: alone {np.mean(alone):.4f} | mix {np.mean(mix):.4f} (min {np.min(mix):.4f}, pass "
          f"{np.mean(np.array(mix) >= hr.TARGET)*100:.0f} %) | sent L1 {wm['f']:.1f} L2 {wm['h1']:.1f} RO {wm['h2']:.1f} | "
          f"cycles {cyc:.0f} | power est. {pw:.2f} µW before layout", flush=True)
(ROOT / "research" / "lean").mkdir(exist_ok=True)
(ROOT / "research" / "lean" / f"thrifty_{tag}.json").write_text(json.dumps(rep, indent=1))
