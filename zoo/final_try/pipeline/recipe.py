"""Readout settings selected from frozen training experiments."""
import numpy as np

ALTERNATE_SEED = 17
WARM = True


def SETTINGS(n):
    """Set regularization from the number of permitted fitting bins."""
    rel = 260000 / n
    f, s = (rel**3, rel)
    return .3 * np.clip(f, .5, 4), .97, .3 * np.clip(s, .5, 4), .97, 0.03
