#!/usr/bin/env python3
"""Thrifty GamAM variants: the chip's recipe (as src/train.py: train + validation, deterministic, one thread) with
coarser features (f_bits), other filter speeds (KS) and optionally PRUNED trunk weights: after the float training,
each neuron of both layers keeps only its largest weights (a share 1 - zero), the others are 0 and stay 0 through
the rounding-aware training (a fixed mask). Writes models/gamam_<tag>_s<seed>.json (with "KS", "zero").
Usage: train_thrifty.py <tag> <seed> <f_bits> <KS, e.g. 3,4,5,6,8> [zero share, e.g. 0.75] [qat epochs]"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gamam_hw as g
tag, seed, fb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
g.KS = tuple(int(k) for k in sys.argv[4].split(",")); g.K = len(g.KS)      # module globals, read at call time
zero = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
kw = {"qat_epochs": int(sys.argv[6])} if len(sys.argv) > 6 else {}
fmt = dict(g.FMT, f_bits=fb)

if zero > 0:
    def keep_mask(W):                      # per row: the largest (1 - zero) share of |W| stays
        n = max(1, int(round(W.shape[1] * (1 - zero))))
        idx = np.argsort(-np.abs(W), axis=1)[:, :n]
        m = np.zeros_like(W); np.put_along_axis(m, idx, 1.0, axis=1)
        return m
    _convert, _qat = g.convert, g.qat_net
    def convert(*a, **k):
        conv = _convert(*a, **k)
        conv["M1"], conv["M2"] = keep_mask(conv["C1_lat"]), keep_mask(conv["C2_lat"])
        conv["C1_lat"] = conv["C1_lat"] * conv["M1"]; conv["C2_lat"] = conv["C2_lat"] * conv["M2"]
        return conv
    def qat_net(names, conv, fmt_):
        torch = g._torch()
        net = _qat(names, conv, fmt_)
        m1, m2 = (torch.tensor(conv[k], dtype=torch.float32) for k in ("M1", "M2"))
        base = net.ints
        def ints(s):
            q = base(s); q["C1"] = q["C1"] * m1; q["C2"] = q["C2"] * m2
            return q
        net.ints = ints
        return net
    g.convert, g.qat_net = convert, qat_net

t0 = time.time()
torch = g._torch(threads=1, seed=seed); torch.use_deterministic_algorithms(True)
D = g.prepare(ROOT / "data" / "prepared", blocks=("trval",), verbose=False)
model = g.train_all(D, fit="trval", fmt=fmt, seed=seed, threads=1, verbose=False, **kw)
model["KS"], model["zero"] = list(g.KS), zero
C1, C2 = np.asarray(model["shared"]["C1"]), np.asarray(model["shared"]["C2"])
out = ROOT / "research" / "models"; out.mkdir(parents=True, exist_ok=True)
(out / f"gamam_{tag}_s{seed}.json").write_text(g.to_json(model) + "\n")
print(f"{tag} seed {seed} (f_bits {fb}, KS {g.KS}, zero {zero}): nonzero weights L1 {np.mean(C1 != 0):.2f} "
      f"L2 {np.mean(C2 != 0):.2f}; fit R² " + " ".join(f"{m['fit_r2']:.4f}" for m in model["sessions"].values())
      + f" ({time.time() - t0:.0f} s)", flush=True)
