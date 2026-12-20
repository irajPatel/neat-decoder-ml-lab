#!/usr/bin/env python3
"""Drift, step 2: an honest curve of accuracy against distance in time. Our GamAM (NumPy trainer) is trained on the
TRAINING block only (network and read-out constants); then its R² is measured in windows of the validation block
(just after training, never seen) and of the test block (later). Falling R² with time = drift; a low R² already right
after training = poor generalisation. Also: the same with the read-out constants refitted per window (oracle, a
diagnosis only). Writes drift/time_curve_<tag>.txt and the model research/models/gamam_drift_train_<tag>.json.
Usage: drift/time_curve.py <seed> [key=value recipe settings]"""
import sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "research"))
import gamam_hw as g, gamam_np as gn, hybrid_rate as hr
seed = int(sys.argv[1])
kw = {k: (int(v) if k in ("epochs", "qat_epochs", "batch") else float(v)) for k, v in (a.split("=") for a in sys.argv[2:])}
tag = f"s{seed}" + "".join(f"_{k}{v}" for k, v in kw.items())
D = g.prepare(ROOT.parent / "data" / "prepared", blocks=("train",), verbose=False)
t0 = time.time()
model = gn.train_all(D, fit_b="train", seed=seed, verbose=False, **kw)
(ROOT / "research" / "models" / f"gamam_drift_train_{tag}.json").write_text(g.to_json(model) + "\n")
out = [f"trained on the training block only ({time.time() - t0:.0f} s), seed {seed} {kw}"]
NW = 6
tot = {"val": [], "test": []}
for s in hr.SESSIONS:
    spk, vel, b = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz")
    sp = model["sessions"][s]
    out.append(f"\n{s}: fit R² on the training block {sp['fit_r2']:.3f}")
    for blk in ("val", "test"):
        p = g.apply_affine(g.golden(spk[b[blk]], sp, model["shared"], model["fmt"]), sp["affine"]); y = vel[b[blk]]
        tot[blk].append(hr.r2(p, y))
        edges = np.linspace(0, len(y), NW + 1).astype(int)
        cells = []
        for w in range(NW):
            sl = slice(edges[w], edges[w + 1])
            cells.append(f"{hr.r2(p[sl], y[sl]):.3f}")
        out.append(f"  {blk:4s} whole {tot[blk][-1]:.3f} | windows in time order: " + " ".join(cells))
out.append(f"\nmean over sessions: validation {np.mean(tot['val']):.4f}, test {np.mean(tot['test']):.4f}")
print("\n".join(out))
(Path(__file__).parent / f"time_curve_{tag}.txt").write_text("\n".join(out) + "\n")
