#!/usr/bin/env python3
"""Our GamAM-HW integer model (golden() of src/gamam_hw.py) on the val and test blocks: outputs, H2, test R².
Usage: ours_outputs.py <model.json> <tag> <out dir>"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gamam_hw as g
model = json.loads(Path(sys.argv[1]).read_text()); tag = sys.argv[2]; out = Path(sys.argv[3]); out.mkdir(exist_ok=True)
for s, sp in model["sessions"].items():
    spikes, vel, blk = g.load(ROOT.parent / "data" / "prepared" / f"{s}.npz")
    res = {}
    for b in ("val", "test"):
        o, tr = g.golden(spikes[blk[b]], sp, model["shared"], model["fmt"], keep=True)
        res[b], res[b + "_h2"] = o, tr["H2"].astype(np.int16)
    pred = g.apply_affine(res["test"], sp["affine"])
    r2 = g.r2(pred, vel[blk["test"]])
    a = np.array([sp["affine"]["x"][0], sp["affine"]["y"][0]]); bb = np.array([sp["affine"]["x"][1], sp["affine"]["y"][1]])
    np.savez(out / f"{tag}_{s}.npz", val=res["val"], test=res["test"], val_h2=res["val_h2"], test_h2=res["test_h2"],
             a=a, b=bb, r2_test=r2)
    print(f"{tag} {s}: test R² {r2:.4f}", flush=True)
