"""The data: three recording sessions of one monkey (Indy), 96 electrodes, 4 ms bins, finger velocity (x, y).

Folders (made by setup/get_data.sh):
  prepared   all blocks with labels                      -> for scoring
  sandbox    test block hidden (spikes 0, labels NaN)    -> final training, exactly as the judges train
  trainonly  validation and test hidden                  -> fair experiments: fit here, score validation from prepared

Every block is a contiguous stretch of time and is run from reset (state zero at its first bin), as the chip is.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
BIN_S = 0.004                                    # one bin = 4 ms; 250 bins per second
ROOT = Path(os.environ.get("NEAT_DATA", Path(__file__).resolve().parents[1] / "data"))


def load(session: str, folder: str = "prepared"):
    """Return spikes (T x 96, uint8 0/1), velocity (T x 2, float64) and {"train"|"val"|"test": bin indices}."""
    path = ROOT / folder / f"{session}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run setup/get_data.sh first")
    d = np.load(path)
    spikes = (d["spikes"] > 0).astype(np.uint8)
    vel = d["vel"].astype(np.float64)
    return spikes, vel, {b: d["ind_" + b] for b in ("train", "val", "test")}


def fair(session: str):
    """The honest development split: fit on (x_fit, y_fit), choose settings by (x_val, y_val).

    x_fit, y_fit: the training block only (from trainonly, so nothing else can leak in);
    x_val, y_val: the real validation block (labels from prepared). Never look at the test block while developing.
    """
    xs, ys, bs = load(session, "trainonly")
    xp, yp, bp = load(session, "prepared")
    tr = np.sort(np.concatenate([bs["train"], bs["val"]]))   # trainonly keeps the training block as train + inner val
    return xs[tr], ys[tr], xp[bp["val"]], yp[bp["val"]]


def final(session: str):
    """The final split: fit on training + validation (sandbox, as the judges do), score the test block ONCE."""
    xs, ys, bs = load(session, "sandbox")
    xp, yp, bp = load(session, "prepared")
    tv = np.sort(np.concatenate([bs["train"], bs["val"]]))
    return xs[tv], ys[tv], xp[bp["test"]], yp[bp["test"]]
