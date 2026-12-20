#!/usr/bin/env python3
"""Power ideas for the spiking part, checked in software: validation R² and the circuit's work per bin.

The exact integer model of the spiking circuit (pipeline/snn_m2.py) with counters of what costs power in the circuit
(rtl/neat_snn.v of Hyper Grey 3): a neuron's membrane is clocked in a row cycle only if its weight in that row is
nonzero (events: W1 rows; spikes: Wr rows), in the bias cycle if its bias is nonzero, and in the leak cycle if v < 0
or v >= 2^K1. Every event and every spike is one row cycle (ROM read, read-out update).
The read-out is fitted on the training block only and scored on the validation block; the test block is never read.
Hyper Grey's thinning (pipeline/thin.py: recurrent weights |w| <= 8 to zero, idle neurons removed) is the reference.

Usage: power_lab.py <model.pt> <name>=<options> ...   options, comma-separated:
  in=<t>       input weights |w| <= t to zero      rec=<t>  recurrent weights |w| <= t to zero (default 8)
  comp         add the mean drive of the removed weights to the bias (thin.py's compensate)
  bias=<t>     bias |b| <= t to zero               drop=<n> remove the n neurons of least read-out use
  th=<n>       firing threshold (default 256)      vb=<n>   membrane bits (default 14)
"""
import json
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
RANK = F / "runs" / "power_lab_rank.npy"
QUICK = int(__import__("os").environ.get("QUICK", "0"))


def parse(spec):
    o = {"in": 0, "rec": 8, "comp": False, "bias": 0, "drop": 0, "th": 256, "vb": 14}
    for item in filter(None, spec.split(",")):
        k, _, v = item.partition("=")
        o[k] = True if v == "" else int(v)
    return o


def run(W1, Wr, Bs, k1, o):
    H = W1.shape[1]
    vmax, th = (1 << (o["vb"] - 1)) - 1, o["th"]
    nz1, nzr = (W1 != 0).sum(1), (Wr != 0).sum(1)
    ras, labs, ntr, ws, work = [], [], [], [], []
    for i, s in enumerate(SESSIONS):
        d = np.load(DATA / f"{s}.npz")
        tr, va = d["ind_train"], d["ind_val"]
        lo, hi = int(tr[0]), int(va[-1]) + 1
        if QUICK:                             # smoke test only
            tr, va, lo, hi = tr[-QUICK:], va[:QUICK], int(tr[-QUICK]), int(va[QUICK - 1]) + 1
        x = d["spikes"][lo:hi] > 0
        net = M2(W1, Wr, Bs[i], np.zeros((len(K2), H, 2)), k1, K2, [0] * len(K2), th, o["vb"], 0, WB)
        net.reset()
        T, n = hi - lo, len(tr)
        raster = np.zeros((T, H), dtype=bool)
        c = np.zeros(5)                       # event-row clocks, spike-row clocks, bias clocks, leak clocks, row cycles
        nb = int((Bs[i] != 0).sum())
        lim = (1 << k1)
        for t in range(T):
            act = np.flatnonzero(x[t])
            v = net.v
            for ch in act:
                v = np.clip(v + net.W1[ch], -vmax - 1, vmax)
            v = np.clip(v + net.B, -vmax - 1, vmax)
            leak_on = (v < 0) | (v >= lim)
            vl = v - (v >> net.k1)
            sp = vl >= th
            v = np.where(sp, 0, vl)
            ks = np.flatnonzero(sp)
            for k in ks:
                v = np.clip(v + net.Wr[k], -vmax - 1, vmax)
            net.v = v
            raster[t] = sp
            if t >= n:                        # the circuit's work, counted on the validation block
                c += (nz1[act].sum(), nzr[ks].sum(), nb, leak_on.sum(), len(act) + len(ks))
        _, _, null = net.run(np.zeros((NULL_BINS, 96), dtype=bool), return_spikes=True)
        lab = d["vel"][lo:hi].astype(np.float64)
        ws.append(fit_readout(raster[:n], lab[:n], K2, LAM, null, NULL_W, HP))
        ras.append(raster); labs.append(lab); ntr.append(n); work.append(c / (T - n))
        work[-1] = np.append(work[-1], raster[n:].sum() / (T - n))
    s2 = output_shifts(ws, K2)
    scores = []
    for i in range(3):
        W2 = quantise_readout(ws[i], s2, WB)
        Y = readout_only(ras[i], W2, K2, s2, HP, WB).astype(np.float64)
        n, lab = ntr[i], labs[i]
        pred = np.zeros_like(Y)
        for c in range(2):
            A = np.stack([Y[:n, c], np.ones(n)], 1)
            a, b = np.linalg.lstsq(A, lab[:n, c], rcond=None)[0]
            pred[:, c] = a * Y[:, c] + b
        scores.append(r2_neurobench(pred[n:], lab[n:]))
    use = np.zeros(H)                         # read-out use of each neuron: |weights| x spike rate, all sessions
    for i in range(3):
        use += np.abs(ws[i]).sum((0, 2)) * ras[i].mean(0)
    return scores, np.mean(work, 0), use


def main():
    ck = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    W1_0, Wr_0, k1, Bs_0 = joint_network({k: ck["params"][k] for k in ("w1", "wr", "bias")}, ck["k1"])
    for arg in sys.argv[2:]:
        name, _, spec = arg.partition("=")
        o = parse(spec)
        W1, Wr, Bs = W1_0.copy(), Wr_0.copy(), Bs_0.copy().astype(np.float64)
        rem1 = np.where(np.abs(W1) <= o["in"], W1, 0); W1[np.abs(W1) <= o["in"]] = 0
        remr = np.where(np.abs(Wr) <= o["rec"], Wr, 0); Wr[np.abs(Wr) <= o["rec"]] = 0
        if o["comp"]:                         # mean drive of the removed weights, from the training block only
            for i, s in enumerate(SESSIONS):
                d = np.load(DATA / f"{s}.npz")
                rate = (d["spikes"][d["ind_train"]] > 0).mean(0)
                Bs[i] = Bs[i] + rate @ rem1
        Bs = np.rint(Bs).clip(-127, 127)
        Bs[np.abs(Bs) <= o["bias"]] = 0
        if o["drop"]:
            rank = np.load(RANK)              # neurons by read-out use, least first (from the reference run)
            gone = rank[:o["drop"]]
            W1[:, gone] = 0; Wr[:, gone] = 0; Wr[gone, :] = 0; Bs[:, gone] = 0
        idle_w = int(((W1 != 0).sum(0) == 0).sum())
        scores, work, use = run(W1, Wr, Bs.astype(np.int64), k1, o)
        if name == "ref" and not QUICK and not RANK.exists():
            np.save(RANK, np.argsort(use))
        res = {"name": name, "spec": spec, "val": float(np.mean(scores)), "per": [float(x) for x in scores],
               **{k: float(v) for k, v in zip(("ev_clk", "sp_clk", "bias_clk", "leak_clk", "rows", "spikes"), work)}, "membrane_clk": float(work[:4].sum()), "nz_W1": int((W1 != 0).sum()),
               "nz_Wr": int((Wr != 0).sum()), "neurons_without_input": idle_w}
        print(json.dumps(res), flush=True)
        with open(F / "runs" / ("power_lab_quick.jsonl" if QUICK else "power_lab.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
