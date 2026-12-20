#!/usr/bin/env python3
"""What changes from one bin to the next in the integer GamAM-HW (golden() of ravi_gamam/pipeline/gamam_hw.py).

For the first N test bins of each session (default 5000: the window in which the challenge measures the power):
  - how many of the 100 features F, the 96 units H1 and the 48 units H2 change per bin;
  - by how much the features change (a step of 1, 2, or 3 and more);
  - the work of a layer that processes only the changes ("delta" updates) against recomputing it in full ("dense"),
    counted as the non-zero weights touched per bin (one shift-and-add each).
Written for step 2 of the RTL plan (Tutorial/12_rtl_step2.md, section 4). It reads the model and the data, writes
nothing. Usage: change_stats.py [--bins 5000] [--data data/prepared]"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gamam_hw as g  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bins", type=int, default=5000)
    ap.add_argument("--data", default=str(REPO / "data" / "prepared"))
    a = ap.parse_args()
    model = g.load_model()
    sh, fmt = model["shared"], model["fmt"]
    C1, C2 = np.asarray(sh["C1"]), np.asarray(sh["C2"])
    nz1, nz2 = (C1 != 0).sum(0), (C2 != 0).sum(0)            # non-zero weights per input of layer 1, of layer 2
    print(f"first {a.bins} test bins; non-zero weights: layer 1 {nz1.sum()} of {C1.size}, "
          f"layer 2 {nz2.sum()} of {C2.size}, read-out {2 * C2.shape[0]}")
    print("| session | features changing (of 100) | by 1 | by 2 | by 3+ | H1 changing (of 96) | H2 changing (of 48)"
          " | layer 1: delta / dense | layer 2: delta / dense | read-out: delta / dense |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in g.SESSIONS:
        spikes, _, blocks = g.load(Path(a.data) / f"{s}.npz")
        _, tr = g.golden(spikes[blocks["test"]][:a.bins], model["sessions"][s], sh, fmt, keep=True)
        dF = np.diff(tr["F"], axis=0)
        step = np.abs(dF[dF != 0])
        cF, cH1, cH2 = dF != 0, np.diff(tr["H1"], axis=0) != 0, np.diff(tr["H2"], axis=0) != 0
        work = [((cF * nz1).sum(1).mean(), nz1.sum()),          # layer 1: per changed feature, its non-zero weights
                ((cH1 * nz2).sum(1).mean(), nz2.sum()),         # layer 2: per changed H1 unit
                (2 * cH2.sum(1).mean(), 2 * C2.shape[0])]       # read-out: 2 weights per changed H2 unit
        cells = " | ".join(f"{d:.0f} / {n} ({1 - d / n:.0%} saved)" for d, n in work)
        print(f"| {s} | {cF.sum(1).mean():.1f} | {np.mean(step == 1):.0%} | {np.mean(step == 2):.0%} | "
              f"{np.mean(step >= 3):.0%} | {cH1.sum(1).mean():.1f} | {cH2.sum(1).mean():.1f} | {cells} |")


if __name__ == "__main__":
    main()
