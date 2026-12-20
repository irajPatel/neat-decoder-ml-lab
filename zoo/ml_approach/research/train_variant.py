#!/usr/bin/env python3
"""src/train.py with other training settings, writing to research/models/ (models/gamam_hw.json is not touched).
The full recipe of the chip (float, conversion, rounding-aware training, read-out constants) on train + validation.
Usage: train_variant.py <tag> <seed> [dropout] [wd]"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gamam_hw as g
tag, seed = sys.argv[1], int(sys.argv[2])
kw = {}
if len(sys.argv) > 3: kw["dropout"] = float(sys.argv[3])
if len(sys.argv) > 4: kw["wd"] = float(sys.argv[4])
t0 = time.time()
torch = g._torch(threads=1, seed=seed); torch.use_deterministic_algorithms(True)
D = g.prepare(ROOT / "data" / "prepared", blocks=("trval",), verbose=False)
model = g.train_all(D, fit="trval", seed=seed, threads=1, verbose=False, **kw)
out = ROOT / "research" / "models"; out.mkdir(parents=True, exist_ok=True)
(out / f"gamam_{tag}_s{seed}.json").write_text(g.to_json(model) + "\n")
print(f"{tag} seed {seed}: fit R² " + " ".join(f"{m['fit_r2']:.4f}" for m in model["sessions"].values())
      + f" ({time.time() - t0:.0f} s)", flush=True)
