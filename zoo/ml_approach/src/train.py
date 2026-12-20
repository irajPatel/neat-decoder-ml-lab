#!/usr/bin/env python3
"""Train the decoder of the three sessions on the training and validation blocks; write models/gamam_hw.json.

Usage: train.py <data_dir> <session> [<session> ...] [--seed N]
The recipe of gamam_hw.train_all: 10 epochs in floating point, conversion to the integer formats, 5 epochs of
rounding-aware training, then the read-out constants fitted to the integer model's outputs. One CPU thread and
deterministic PyTorch, so that every run gives the same file. Reads only the training and validation blocks.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gamam_hw as g  # noqa: E402


def main():
    args = sys.argv[1:]
    seed = g.SEED
    if "--seed" in args:
        i = args.index("--seed")
        seed = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 2:
        sys.exit(__doc__)
    data_dir, sessions = args[0], args[1:]
    t0 = time.time()
    torch = g._torch(threads=1, seed=seed)
    torch.use_deterministic_algorithms(True)
    D = g.prepare(data_dir, blocks=("trval",), sessions=sessions)
    model = g.train_all(D, fit="trval", seed=seed, threads=1)
    g.MODEL.parent.mkdir(parents=True, exist_ok=True)
    g.MODEL.write_text(g.to_json(model) + "\n")
    print("fit R² (train + validation, integer model): "
          + ", ".join(f"{s} {m['fit_r2']:.4f}" for s, m in model["sessions"].items()))
    print(f"wrote {g.MODEL} (seed {seed}, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
