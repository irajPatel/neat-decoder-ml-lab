#!/usr/bin/env python3
"""Make the train-only data set for fair development.

Reads the challenge's sandbox files (<sandbox>/<session>.npz: the test block already blanked) and writes copies in
which the validation block is blanked too (labels NaN, spikes 0) and counted, with the test block, as ind_test. The
last 20 000 bins of the training block become the pipeline's validation block. A model trained on these files has
seen the training block only, so its score on the real validation block (data/prepared) is a fair estimate.

Usage: make_trainonly.py <sandbox dir> <output dir>
"""
import sys
from pathlib import Path

import numpy as np

SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
HOLD = 20000                                     # last training bins used as the pipeline's validation block


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for s in SESSIONS:
        d = dict(np.load(src / f"{s}.npz", allow_pickle=False))
        tr, va, te = d["ind_train"], d["ind_val"], d["ind_test"]
        hidden = np.concatenate([va, te])
        d["spikes"] = d["spikes"].copy(); d["spikes"][hidden] = 0
        d["vel"] = d["vel"].copy(); d["vel"][hidden] = np.nan
        d["ind_train"], d["ind_val"] = tr[:-HOLD], tr[-HOLD:]
        d["ind_test"] = np.sort(hidden)
        np.savez(dst / f"{s}.npz", **d)
        print(f"{s}: train {len(d['ind_train'])}, val {len(d['ind_val'])} (end of the training block), "
              f"hidden {len(hidden)}")


if __name__ == "__main__":
    main()
