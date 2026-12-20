#!/usr/bin/env python3
"""The whole chip's R² on one block, with the exact integer models of the pipeline.

The spiking groups (pipeline/snn_m2.py M2), both filter networks (pipeline/fbs_int.py) and the joint read-out
(pipeline/dual_refit.exact_outputs) are run bit for bit as the circuit computes them, from reset at the start of
the block, as the testbench does. On the test block this score equals the Verilog simulation's (checked on D2:
0.77168 both ways).

Usage: chip_score.py <models dir> <data dir with real labels, e.g. data/prepared> [val|test]
  <models dir> is what `pipeline/run_pipeline.sh train` writes: fb.npz and <session>/model.npz.
  Score val for models trained on data/trainonly (fair); score test only once, for a final candidate.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import fbs_int as filter_model                           # noqa: E402
from dual_refit import exact_outputs                      # noqa: E402
from export import SESSIONS                               # noqa: E402
from fit import FILTER_SCALES, SPIKE_SCALES               # noqa: E402
from snn_m2 import M2                                     # noqa: E402


def r2(labels, pred):
    return float(np.mean([1 - ((labels[:, c] - pred[:, c]) ** 2).sum() / ((labels[:, c] - labels[:, c].mean()) ** 2).sum()
                          for c in range(2)]))


def main():
    M, D = Path(sys.argv[1]), Path(sys.argv[2])
    block = sys.argv[3] if len(sys.argv) > 3 else "val"
    fb = np.load(M / "fb.npz", allow_pickle=False)
    res = {"models": str(M), "block": block, "sessions": {}}
    for s in SESSIONS:
        m = np.load(M / s / "model.npz")
        d = np.load(D / f"{s}.npz")
        idx = d["ind_" + block]
        events = d["spikes"][idx] > 0
        labels = d["vel"][idx].astype(np.float64)
        if np.isnan(labels).any():
            raise SystemExit(f"{D}/{s}.npz has no labels on the {block} block: use the data with real labels")
        net = M2(m["W1"], m["Wr"], m["B"], np.zeros((2, m["W1"].shape[1], 2)), m["k1"], m["k2"], m["s2"], 256, 14, 0, 12)
        net.reset()
        raster = np.empty((len(events), net.H), dtype=np.uint8)
        for t, e in enumerate(events):
            raster[t] = net.hidden_step(np.flatnonzero(e))
        hidden = np.column_stack([filter_model.replay(events, fb[f"{s}__{w}"], fb[k1], fb[k2]).astype(np.uint8)
                                  for w, k1, k2 in (("Win", "W1", "W2"), ("Win_alt", "W1_alt", "W2_alt"))])
        raw, _ = exact_outputs([(np.packbits(raster, axis=1), hidden, labels)], (m["W2"], fb[f"{s}__V"], fb[f"{s}__Q"]),
                               SPIKE_SCALES, FILTER_SCALES)
        pred = m["a"] * raw + m["b"]
        score = r2(labels, pred)
        live = int((np.abs(m["W1"]).sum(0) > 0).sum())
        res["sessions"][s] = {"r2": score, "spikes_per_bin": float(raster.sum(1).mean()), "live_neurons": live}
        print(f"{s}: {block} R² {score:.5f}, spikes per bin {raster.sum(1).mean():.2f}, live neurons {live}", flush=True)
    res["r2"] = float(np.mean([v["r2"] for v in res["sessions"].values()]))
    per = " ".join("%.5f" % v["r2"] for v in res["sessions"].values())
    print(f"CHIP {block} R² {res['r2']:.5f} ({per})  [{M}]")
    (M / f"score_{block}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
