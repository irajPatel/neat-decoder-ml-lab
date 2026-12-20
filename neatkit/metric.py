"""The challenge's score: NeuroBench R², the mean over x and y of 1 - SS_res / SS_tot on a whole block,
then the mean of the three sessions. 1 is perfect; 0 is as good as always predicting the mean."""
from __future__ import annotations

import numpy as np


def r2(pred, label) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    label = np.asarray(label, dtype=np.float64)
    return float(np.mean([1.0 - np.sum((label[:, i] - pred[:, i]) ** 2) / (label[:, i].var() * len(label))
                          for i in range(2)]))


def report(per_session: dict, name: str = "") -> float:
    """Print 'name: 0.xxxx (a / b / c)' for {session: R²} and return the mean."""
    vals = [per_session[s] for s in sorted(per_session)]
    mean = float(np.mean(vals))
    print(f"{name}: R² {mean:.4f} (" + " / ".join(f"{v:.4f}" for v in vals) + ")")
    return mean
