#!/usr/bin/env python3
"""Does a narrower neuron membrane cost accuracy? The exact integer model of the spiking circuit (pipeline/snn_m2.py,
as in pipeline/export.py) with the membrane width v_bits (the floor is -2^(v_bits-1)): read-out fitted on the training
block only, scored on the validation block (the test block is never read).
Usage: floor_check.py <model.pt of snn_train.py (trained on train only)> <v_bits> [<v_bits> ...]"""
import sys
from pathlib import Path

import numpy as np
import torch

F = Path(__file__).resolve().parent
sys.path.insert(0, str(F / "pipeline"))
from export import joint_network  # noqa: E402
from snn_m2 import M2, fit_readout, output_shifts, quantise_readout, r2_neurobench, readout_only  # noqa: E402

SESSIONS = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]
DATA = F.parent / "data" / "prepared"
K2, LAM, HP, WB, NULL_BINS, NULL_W = [4, 6, 8], 1.0, 11, 12, 5000, 10.0


def main():
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    W1, Wr, k1, Bs = joint_network({k: ck["params"][k] for k in ("w1", "wr", "bias")}, ck["k1"])
    H = W1.shape[1]
    for vb in (int(x) for x in sys.argv[2:]):
        floor = -(1 << (vb - 1))
        ras, labs, ntr, ws, atfloor = [], [], [], [], []
        for i, s in enumerate(SESSIONS):
            d = np.load(DATA / f"{s}.npz")
            tr, va = d["ind_train"], d["ind_val"]
            lo, hi = int(tr[0]), int(va[-1]) + 1
            net = M2(W1, Wr, Bs[i], np.zeros((len(K2), H, 2)), k1, K2, [0] * len(K2), 256, vb, 0, WB)
            # run bin by bin to count how often a membrane sits on the floor
            net.reset(); x = d["spikes"][lo:hi] > 0; T = hi - lo
            raster = np.zeros((T, H), dtype=bool); on_floor = 0
            for t in range(T):
                raster[t] = net.hidden_step(np.flatnonzero(x[t]))
                on_floor += int((net.v == floor).sum())
            _, _, null = net.run(np.zeros((NULL_BINS, 96), dtype=bool), return_spikes=True)
            n = len(tr)
            lab = d["vel"][lo:hi].astype(np.float64)
            ws.append(fit_readout(raster[:n], lab[:n], K2, LAM, null, NULL_W, HP))
            ras.append(raster); labs.append(lab); ntr.append(n); atfloor.append(on_floor / (T * H))
        s2 = output_shifts(ws, K2)
        scores = []
        for i, s in enumerate(SESSIONS):
            W2 = quantise_readout(ws[i], s2, WB)
            Y = readout_only(ras[i], W2, K2, s2, HP, WB).astype(np.float64)
            n, lab = ntr[i], labs[i]
            pred = np.zeros_like(Y)
            for c in range(2):
                A = np.stack([Y[:n, c], np.ones(n)], 1)
                a, b = np.linalg.lstsq(A, lab[:n, c], rcond=None)[0]
                pred[:, c] = a * Y[:, c] + b
            scores.append(r2_neurobench(pred[n:], lab[n:]))
        print(f"v_bits {vb} (floor {floor}): validation R² {np.mean(scores):.4f} "
              f"({' '.join(f'{x:.4f}' for x in scores)}); share of neuron-bins on the floor "
              f"{' '.join(f'{100 * x:.1f}%' for x in atfloor)}", flush=True)


if __name__ == "__main__":
    main()
