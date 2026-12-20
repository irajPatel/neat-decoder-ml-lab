#!/usr/bin/env python3
"""The chip's recipe (as src/train.py: train + validation, deterministic, one thread) with other layer sizes: a
smaller GamAM brain. Writes models/gamam_h<H1>x<H2>_s<seed>.json; models/gamam_hw.json is not touched.
Usage: train_small.py <H1> <H2> <seed>"""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gamam_hw as g
h1, h2, seed = (int(x) for x in sys.argv[1:4])
g.H1N, g.H2N = h1, h2                     # read by float_net when the network is built
t0 = time.time()
torch = g._torch(threads=1, seed=seed); torch.use_deterministic_algorithms(True)
D = g.prepare(ROOT / "data" / "prepared", blocks=("trval",), verbose=False)
model = g.train_all(D, fit="trval", seed=seed, threads=1, verbose=False)
out = ROOT / "research" / "models"; out.mkdir(parents=True, exist_ok=True)
(out / f"gamam_h{h1}x{h2}_s{seed}.json").write_text(g.to_json(model) + "\n")
print(f"h{h1}x{h2} seed {seed}: fit R² " + " ".join(f"{m['fit_r2']:.4f}" for m in model["sessions"].values())
      + f" ({time.time() - t0:.0f} s)", flush=True)
