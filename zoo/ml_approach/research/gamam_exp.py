#!/usr/bin/env python3
"""Fast experiments on the GamAM recipe (float, the structure of the chip): train on TRAIN, score on VALIDATION.
Variants (the same compute: the same number of batches per epoch as the reference):
  ref       the recipe of src/gamam_hw.py (batches in proportion to each session's size)
  balanced  every session gets the same number of batches per epoch (small sessions oversampled, 0622 undersampled):
            the score averages the sessions equally, the reference training does not
  reg       stronger regularisation against the overfitting (in-sample R² 0.90 vs test 0.73): dropout 0.3, wd 1e-3
  ema       the weights averaged over the last steps (exponential moving average, decay 0.9995): less variance
  Variants combine with '+', e.g. balanced+reg.
Usage: gamam_exp.py <variant> <seed> [--epochs N]      Writes results/research/gamam_<variant>_s<seed>.json and the
validation predictions (val_pred) for ensembles."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gamam_hw as g  # noqa: E402


def fit_net(net, D, ctx, prep, epochs, lr, wd, batch, seed, balanced, ema=False):
    torch = g._torch()
    rng = np.random.default_rng(seed)
    fit, names = ctx["fit"], list(D)
    Y = {s: torch.from_numpy(((D[s]["y"][fit] - ctx["ym"][s]) / ctx["ysd"][s]).astype(np.float32)) for s in names}
    nb = {s: len(Y[s]) // batch for s in names}
    total = sum(nb.values())
    per = {s: (total // len(names) if balanced else nb[s]) for s in names}
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * sum(per.values()))
    avg = {k: v.detach().clone() for k, v in net.state_dict().items()} if ema else None
    for ep in range(epochs):
        net.train()
        order = rng.permutation(np.concatenate([np.full(per[s], i) for i, s in enumerate(names)]))
        reps = {s: -(-per[s] * batch // len(Y[s])) for s in names}
        perm = {s: np.concatenate([rng.permutation(len(Y[s])) for _ in range(reps[s])]) for s in names}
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
            if ema:
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if v.dtype.is_floating_point:
                            avg[k].mul_(0.9995).add_(v, alpha=0.0005)
    if ema:
        net.load_state_dict(avg)


def main():
    variant, seed = sys.argv[1], int(sys.argv[2])
    parts = set(variant.split("+"))
    dropout, wd = (0.3, 1e-3) if "reg" in parts else (g.TRAIN["dropout"], g.TRAIN["wd"])
    epochs = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else g.TRAIN["epochs"]
    t0 = time.time()
    D = g.prepare(ROOT / "data" / "prepared", blocks=("train", "val"), verbose=False)
    ctx = g.context(D, "train")
    g._torch(1, seed)
    net = g.float_net(list(D), dropout)
    fit_net(net, D, ctx, g.feats_float, epochs, g.TRAIN["lr"], wd, g.TRAIN["batch"], seed, "balanced" in parts,
            "ema" in parts)
    res, preds = {}, {}
    for s in D:
        p = g.predict(net, D, ctx, s, "val", g.feats_float)
        res[s], preds[s] = g.r2(p, D[s]["y"]["val"]), p
    out = ROOT / "results" / "research"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"gamam_{variant}_s{seed}_valpred.npz", **preds)
    rep = {"variant": variant, "seed": seed, "epochs": epochs, "val_r2": res, "mean": float(np.mean(list(res.values()))),
           "minutes": round((time.time() - t0) / 60, 1)}
    (out / f"gamam_{variant}_s{seed}.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"{variant} seed {seed}: val R² {rep['mean']:.4f}  " + " ".join(f"{v:.4f}" for v in res.values())
          + f"  ({rep['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
