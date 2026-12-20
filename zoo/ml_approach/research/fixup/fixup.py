#!/usr/bin/env python3
"""Fix-up chain: the spiking net (published masiha_1, rebuilt bit for bit from its RTL) makes the main guess; a small
GamAM (NumPy trainer, filter bank on the same spikes) is trained on what the spiking net gets wrong: target
y - (a out_snn + b) on train + validation. Final guess: c1 out_snn + c2 out_fix + c0 per axis, constants fitted on
train + validation. Test blocks are only scored. Lean dead-band (2,1) on the GamAM.
Controls in the same table: the spiking net alone; the spiking net + a normal GamAM (trained on y), same joint fit.
Usage: fixup.py fix <seed> [h1=96] [h2=48] [aug=0.35] [recipe key=value]     train + score a fix-up net
       fixup.py pair <model.json> ...                                       score normal GamAMs as the control
Appends to fixup/fixup.tsv."""
import json, sys, time, importlib.util
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1]; ROOT = RES.parent; REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(RES))
import gamam_hw as g, gamam_np as gn, hybrid_rate as hr, snn_rebuild as sr
TH = (2, 1)
mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)

def snn_outputs():
    """masiha_1 integer outputs on trval (one stream from reset) and test, cached; plus its affine."""
    out = {}
    sub = REPO / "submissions" / "masiha_1"
    for s in hr.SESSIONS:
        f = Path(__file__).parent / f"snn_{s}.npz"
        if not f.exists():
            spec = importlib.util.spec_from_file_location("m2", sub / "pipeline" / "snn_m2.py")
            m2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m2)
            import re
            gen = sub / "rtl" / "gen" / s
            aff = json.loads((gen / "affine.json").read_text()); cfg = (gen / "neat_config.vh").read_text()
            H = aff["H"] if "H" in aff else int(re.search(r"`define NEAT_H (\d+)", cfg).group(1))
            G = int(re.search(r"`define NEAT_GROUP (\d+)", cfg).group(1)); R = len(aff["k2"]); wb = int(aff.get("w_bits", 8))
            W1, Wr = sr.rom(gen / "neat_weights.vh", H, G); B, W2 = sr.image(gen / "neat_weights.hex", H, R, wb)
            kw = dict(k1=sr.k1_of(cfg, H), k2=aff["k2"], s2=aff["s2"], theta=256, v_bits=aff["v_bits"], hp=aff["hp"])
            if "w_bits" in aff: kw["w_bits"] = wb
            if "frac" in aff: kw["frac"] = aff["frac"]
            model = m2.M2(W1, Wr, B, W2, **kw)
            d = np.load(REPO / "data" / "prepared" / f"{s}.npz")
            tv = np.concatenate([d["ind_train"], d["ind_val"]])
            Ytv, _ = model.run(d["spikes"][tv] > 0); Yte, _ = model.run(d["spikes"][d["ind_test"]] > 0)
            a = np.array([aff["affine"]["x"][0], aff["affine"]["y"][0]]); b = np.array([aff["affine"]["x"][1], aff["affine"]["y"][1]])
            np.savez(f, trval=Ytv, test=Yte, a=a, b=b)
        z = np.load(f); out[s] = {k: z[k] for k in z}
    return out

def gamam_run(m, x, s):
    sh, fmt = m["shared"], m["fmt"]; lim = g.limits(fmt); sp = m["sessions"][s]
    C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "E1", "C2", "D2", "E2"))
    def db(V, t):
        o, cur = np.empty_like(V), np.zeros(V.shape[1], V.dtype)
        for i in range(len(V)):
            u = np.abs(V[i] - cur) > t; cur[u] = V[i][u]; o[i] = cur
        return o
    _, tr = g.golden(x, sp, sh, fmt, keep=True)
    H1 = np.clip((mm(db(tr["F"], TH[0]), C1) + D1) >> E1, 0, lim["HMAX"])
    H2 = np.clip((mm(db(H1, TH[1]), C2) + D2) >> E2, 0, lim["HMAX"])
    return mm(H2, np.asarray(sp["R"], dtype=np.int64)).astype(np.float64)

def joint(fit_cols, y, test_cols):
    """per axis: least squares y_i ~ sum_c w_c col_c[:, i] + w0 on trval; applied to test"""
    out = np.empty((len(test_cols[0]), 2))
    for i in range(2):
        A = np.column_stack([c[:, i] for c in fit_cols] + [np.ones(len(y))])
        w = np.linalg.lstsq(A, y[:, i], rcond=None)[0]
        out[:, i] = np.column_stack([c[:, i] for c in test_cols] + [np.ones(len(test_cols[0]))]) @ w
    return out

def score(name, m, S, data):
    """R² test of: chain/pair joint fit, equal average with the snn (each calibrated on trval), the GamAM part alone"""
    r_joint, r_eq, r_alone, r_snn = [], [], [], []
    for s in hr.SESSIONS:
        xtv, ytv, xte, yte = data[s]
        ftv, fte = gamam_run(m, xtv, s), gamam_run(m, xte, s)
        stv, ste = S[s]["trval"].astype(np.float64), S[s]["test"].astype(np.float64)
        r_joint.append(hr.r2(joint([stv, ftv], ytv, [ste, fte]), yte))
        scal_te = joint([stv], ytv, [ste]); fcal_te = joint([ftv], ytv, [fte])
        r_eq.append(hr.r2((scal_te + fcal_te) / 2, yte)); r_alone.append(hr.r2(fcal_te, yte)); r_snn.append(hr.r2(scal_te, yte))
    line = (f"{name}\tjoint {np.mean(r_joint):.4f} ({' '.join(f'{v:.3f}' for v in r_joint)})\tequal-avg {np.mean(r_eq):.4f}"
            f"\tgamam-part alone {np.mean(r_alone):.4f}\tsnn alone {np.mean(r_snn):.4f}")
    print(line, flush=True)
    with open(Path(__file__).parent / "fixup.tsv", "a") as f: f.write(line + "\n")

S = snn_outputs()
data = {}
for s in hr.SESSIONS:
    spk, vel, b = g.load(REPO / "data" / "prepared" / f"{s}.npz"); tv = np.concatenate([b["train"], b["val"]])
    data[s] = (spk[tv], vel[tv], spk[b["test"]], vel[b["test"]])
if sys.argv[1] == "pair":
    for p in sys.argv[2:]:
        score("pair:" + Path(p).stem, json.loads(Path(p).read_text()), S, data)
    sys.exit()
seed = int(sys.argv[2]); opt = dict(a.split("=") for a in sys.argv[3:])
g.H1N, g.H2N = int(opt.pop("h1", 96)), int(opt.pop("h2", 48)); aug = float(opt.pop("aug", 0))
kw = {k: (int(v) if k in ("epochs", "qat_epochs", "batch") else float(v)) for k, v in opt.items()}
tag = f"fix_h{g.H1N}x{g.H2N}_aug{aug}_s{seed}" + "".join(f"_{k}{v}" for k, v in kw.items())
D = g.prepare(REPO / "data" / "prepared", blocks=("trval",), verbose=False)
for s in D:   # the target: what the spiking net gets wrong
    D[s]["y"]["trval"] = D[s]["y"]["trval"] - (S[s]["trval"] * S[s]["a"] + S[s]["b"])
if aug:
    rng = np.random.default_rng([seed, 21]); _fit = gn.fit
    def fit(net, D, ctx, prep, *a, **k):
        def prep_aug(D, ctx, s, blk, j):
            f = prep(D, ctx, s, blk, j)
            gain = np.exp(aug * rng.standard_normal((f.shape[0], 1, f.shape[2]))).astype(np.float32)
            bank = D[s]["B"][blk][j].astype(np.float32)
            if prep.__name__ == "feats_float":
                bank = bank * (2.0 ** (ctx["a"] - np.array(g.KS))).astype(np.float32)[:, None] / ctx["sig"][s].astype(np.float32)
            return f + (gain - 1) * bank
        prep_aug.__name__ = prep.__name__
        return _fit(net, D, ctx, prep_aug, *a, **k)
    gn.fit = fit
t0 = time.time()
model = gn.train_all(D, fit_b="trval", seed=seed, verbose=False, **kw)
del D
(RES / "models" / f"gamam_{tag}.json").write_text(g.to_json(model) + "\n")
print(f"{tag}: trained in {time.time() - t0:.0f} s; fit R² on the error " + " ".join(f"{v['fit_r2']:.3f}" for v in model["sessions"].values()), flush=True)
score(tag, model, S, data)
