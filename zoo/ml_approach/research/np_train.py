#!/usr/bin/env python3
"""Train GamAM-HW with the NumPy trainer (src/gamam_np.py) on train + validation, as src/train.py does with PyTorch.
Writes models/gamam_<tag>_s<seed>.json. Usage: np_train.py <tag> <seed> [f_bits] [key=value ...]
(recipe settings of gamam_hw.TRAIN, e.g. epochs=20 qat_epochs=10 dropout=0.25 wd=1e-4)
aug=<sigma>: drift augmentation, training only: each sample's filter-bank input of each channel is scaled by a
random gain exp(sigma N(0,1)) (a channel firing more or less than in training). The circuit is unchanged."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gamam_hw as g, gamam_np as gn
tag, seed = sys.argv[1], int(sys.argv[2])
fmt = dict(g.FMT, f_bits=int(sys.argv[3])) if len(sys.argv) > 3 else g.FMT
opt = dict(a.split("=") for a in sys.argv[4:]); aug = float(opt.pop("aug", 0))
g.H1N, g.H2N = int(opt.pop("h1", g.H1N)), int(opt.pop("h2", g.H2N))   # hidden sizes (default 96, 48)
kw = {k: (int(v) if k in ("epochs", "qat_epochs", "batch") else float(v)) for k, v in opt.items()}
if aug:
    import numpy as np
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
D = g.prepare(ROOT / "data" / "prepared", blocks=("trval",), verbose=False)
model = gn.train_all(D, fit_b="trval", fmt=fmt, seed=seed, verbose=False, **kw)
out = ROOT / "research" / "models"; out.mkdir(parents=True, exist_ok=True)
(out / f"gamam_{tag}_s{seed}.json").write_text(g.to_json(model) + "\n")
print(f"{tag} seed {seed} (numpy, {kw}, aug {aug}, size {g.H1N}x{g.H2N}): fit R² " + " ".join(f"{m['fit_r2']:.4f}" for m in model["sessions"].values())
      + f" ({time.time() - t0:.0f} s)", flush=True)
