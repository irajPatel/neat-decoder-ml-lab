"""Causal features a chip can make cheaply, and a ridge read-out.

A leaky integrator s = s - (s >> k) + x is one shift and two additions per channel and bin, no multiplier:
the cheapest memory a chip has. Its time constant is about 2^k bins (k = 3: 32 ms, k = 8: 1 s).
"""
from __future__ import annotations

import numpy as np


def leaky_bank(x, ks=(3, 5, 7)):
    """Leaky integrators of every channel at the shifts ks, run from reset. Output T x (len(ks) * channels), float32."""
    x = np.asarray(x, dtype=np.float32)
    r = np.array([1.0 - 2.0 ** -k for k in ks], dtype=np.float32)[:, None]
    s = np.zeros((len(ks), x.shape[1]), dtype=np.float32)
    out = np.empty((len(x), len(ks) * x.shape[1]), dtype=np.float32)
    for t in range(len(x)):
        s = r * s + x[t]
        out[t] = s.ravel()
    return out


class Ridge:
    """y = X W + b with standardised X and an L2 penalty alpha; closed form."""

    def fit(self, X, y, alpha=1.0):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mx) / self.sx
        self.my = y.mean(0)
        self.W = np.linalg.solve(Z.T @ Z / len(Z) + alpha * np.eye(Z.shape[1]), Z.T @ (y - self.my) / len(Z))
        return self

    def predict(self, X):
        return ((np.asarray(X, dtype=np.float64) - self.mx) / self.sx) @ self.W + self.my
