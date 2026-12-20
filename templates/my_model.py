#!/usr/bin/env python3
"""TEMPLATE for a new decoder: copy this file, change build_and_fit() and chip_work(), run it.

    python templates/my_model.py --name my_first_try            (full data, a few minutes on a laptop or in Colab)
    python templates/my_model.py --name smoke --quick           (first 30 000 bins per block: seconds, checks the code)

What it does, for each of the three sessions:
  1. fit your model on the TRAINING block only (data/trainonly: nothing else can leak in);
  2. score it on the real VALIDATION block (the challenge's R²);
  3. count the work a chip would do for it per 4 ms bin, and turn that into a rough power ESTIMATE;
  4. write results_local/<name>.json, so runs can be compared (python templates/compare.py).
The example model is the simplest chip-friendly decoder: leaky integrators of the 96 electrodes at three time scales
plus a linear read-out. It scores about 0.5; the bar is D2 (about 0.789 on validation, 0.772 on test, 2.7 µW).

Rules of the lab (docs/HANDOFF.md): causal only (bin t may use bins <= t), integers on the chip, one shared network for
the three sessions with small per-session parts, test block only once at the very end (neatkit.data.final).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neatkit import data, features, metric, power, work          # noqa: E402

KS = (3, 5, 7)                       # leaky integrator shifts: about 32 ms, 128 ms, 512 ms


def build_and_fit(x_fit, y_fit):
    """Fit the model on one session's training block. Return an object with .predict(spikes) -> T x 2."""
    class Model:
        def fit(self):
            F = features.leaky_bank(x_fit, KS)
            self.ridge = features.Ridge().fit(F, y_fit, alpha=1e-2)
            return self

        def predict(self, x):
            return self.ridge.predict(features.leaky_bank(x, KS))
    return Model().fit()


def chip_work(model, x_val):
    """What this model costs as a chip, in neatkit.power's terms. Replace with your own circuit's counts."""
    F = features.leaky_bank(x_val, KS)
    # a chip would hold the features as integers: here 8 fractional bits, read-out weights as 8-bit integers
    Fi = np.rint(F * 256).astype(np.int64)
    W = np.rint(model.ridge.W.T / np.abs(model.ridge.W).max() * 127)
    ro = work.layer_adds(Fi, W, mode="every")                        # every feature is sent every bin
    n_filters = len(KS) * x_val.shape[1]
    return {"mac": {"weight_adds": ro["weight_adds"], "cycles": ro["values_sent"] + 9, "filters": n_filters},
            "flip_flops": n_filters * 16 + W.size * 8,               # filter states + per-session read-out weights
            "hardwired_weights": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", required=True, help="a short name for this run")
    ap.add_argument("--quick", action="store_true", help="first 30 000 bins of each block, to check the code")
    a = ap.parse_args()
    t0 = time.time()
    scores, specs = {}, []
    for s in data.SESSIONS:
        x_fit, y_fit, x_val, y_val = data.fair(s)
        if a.quick:
            x_fit, y_fit, x_val, y_val = x_fit[:30000], y_fit[:30000], x_val[:30000], y_val[:30000]
        model = build_and_fit(x_fit, y_fit)
        scores[s] = metric.r2(model.predict(x_val), y_val)
        specs.append(chip_work(model, x_val))
    mean = metric.report(scores, f"{a.name} (validation)")
    spec = specs[0]                                                    # the work of the busiest session (0622)
    est = power.estimate(spec)
    power.show(est, a.name)
    out = Path(__file__).resolve().parents[1] / "results_local" / f"{a.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"name": a.name, "val_mean": mean, "val": scores, "quick": a.quick,
                               "power_estimate_uW": {"before_layout": est["before_layout"],
                                                     "after_layout": est["after_layout"], "parts": est["parts"]},
                               "chip_work_0622": spec, "minutes": (time.time() - t0) / 60}, indent=1))
    print(f"written {out}")


if __name__ == "__main__":
    main()
