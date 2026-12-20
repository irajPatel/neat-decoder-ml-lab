#!/usr/bin/env python3
"""The R² of the integer model (bit for bit the circuit) on the validation block, or on the test block with --test.

Usage: score_model.py <data_dir> [--test]
Each block is decoded from reset, as the testbench does. The model was trained on train + validation, so the
validation score is an in-sample check; the test score is the one the circuit should reach.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gamam_hw as g  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if a != "--test"]
    if len(args) != 1:
        sys.exit(__doc__)
    blk = "test" if "--test" in sys.argv else "val"
    model = g.load_model()
    scores = {}
    for s, sp in model["sessions"].items():
        spikes, vel, blocks = g.load(Path(args[0]) / f"{s}.npz")
        out = g.golden(spikes[blocks[blk]], sp, model["shared"], model["fmt"])
        scores[s] = g.r2(g.apply_affine(out, sp["affine"]), vel[blocks[blk]])
        print(f"{s}: {blk} R² {scores[s]:.4f}")
    print(f"mean {blk} R² {np.mean(list(scores.values())):.4f}")


if __name__ == "__main__":
    main()
