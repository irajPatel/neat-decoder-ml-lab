#!/usr/bin/env python3
"""LEAN: turn a trained GamAM-HW model (the same weights) into the lean model, without training again.

Training does not depend on the dead-bands; only the integer model and the read-out constants do. So the lean model
of a trained model is: the same weights, shared["TH"] set, and the read-out constants fitted again on the training
and validation blocks through the lean golden(), exactly as gamam_hw.finish() does at the end of train_all().
Usage: refit_lean.py <trained model .json> <out .json> [th_f th_h]   (default gamam_hw.LEAN_TH)
Prints the R² of the fitting block and of the test block, per session.
"""
import json
import sys
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUB / "pipeline"))
import gamam_hw as g  # noqa: E402


def main():
    if len(sys.argv) not in (3, 5):
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    th = tuple(int(v) for v in sys.argv[3:5]) if len(sys.argv) == 5 else g.LEAN_TH
    model = g.load_model(src)
    model["shared"]["TH"] = list(th)
    data = SUB.parent / "data" / "prepared"
    D, test = {}, {}
    for s in model["sessions"]:
        spikes, vel, b = g.load(data / f"{s}.npz")
        idx = np.concatenate([b["train"], b["val"]])
        D[s] = {"x": {"trval": spikes[idx]}, "y": {"trval": vel[idx]}}
        test[s] = (spikes[b["test"]], vel[b["test"]])
    g.finish(model, D, {"fit": "trval"})
    model["widths"] = g.widths(model)
    model.setdefault("info", {})["lean"] = {"TH": list(th), "from": str(src)}
    Path(dst).write_text(g.to_json(model) + "\n")
    r = {}
    for s, (x, y) in test.items():
        sp = model["sessions"][s]
        r[s] = g.r2(g.apply_affine(g.golden(x, sp, model["shared"], model["fmt"]), sp["affine"]), y)
    print(f"TH {th}: fit R² " + ", ".join(f"{s} {m['fit_r2']:.4f}" for s, m in model["sessions"].items()))
    print(f"         test R² " + ", ".join(f"{s} {v:.4f}" for s, v in r.items()) + f"   mean {np.mean(list(r.values())):.4f}")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
