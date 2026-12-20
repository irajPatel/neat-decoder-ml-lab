"""Count the work a model would give a chip, per 4 ms bin. These counts feed neatkit.power.

Why counts: a chip spends energy when a register changes. A weight that is zero, an input that did not change, a
neuron that did not fire: if the circuit skips them, they cost (almost) nothing but leakage. So the questions are
"how many additions per bin" and "how many values had to be sent", not "how many parameters".

All functions take whole blocks (T bins) and return averages per bin.
"""
from __future__ import annotations

import numpy as np


def layer_adds(inputs, W, mode="nonzero", deadband=0):
    """Weight additions per bin of one integer layer out = W @ in, done column by column.

    inputs: T x N_in (the values entering the layer, as integers); W: N_out x N_in.
    mode "every":    every input value is sent every bin (a plain circuit)
         "nonzero":  only nonzero inputs are sent (an event-driven circuit; spikes are mostly zero)
         "change":   only inputs that changed by more than deadband since they were last sent (a delta circuit;
                     with deadband > 0 the outputs change slightly: score it)
    Returns {"values_sent": per bin, "weight_adds": per bin}; one weight add = one nonzero weight of a sent column.
    """
    x = np.asarray(inputs)
    fan = (np.asarray(W) != 0).sum(0)                        # nonzero weights fed by each input
    if mode == "every":
        sent = np.ones(x.shape, dtype=bool)
    elif mode == "nonzero":
        sent = x != 0
    elif mode == "change":
        sent = np.zeros(x.shape, dtype=bool)
        last = np.zeros(x.shape[1], dtype=x.dtype)
        for t in range(len(x)):
            u = np.abs(x[t] - last) > deadband
            last = np.where(u, x[t], last)
            sent[t] = u
    else:
        raise ValueError(mode)
    return {"values_sent": float(sent.sum(1).mean()), "weight_adds": float((sent * fan).sum(1).mean())}


def spiking_work(in_spikes, hid_spikes, W1, Wr, B=None):
    """Work of a layer of integrate-and-fire neurons on the MASIHA / Hyper Grey circuit (as in D2).

    in_spikes: T x 96 (0/1), hid_spikes: T x H (0/1), W1: 96 x H input weights, Wr: H x H recurrent weights.
    A neuron's register is clocked once per nonzero weight on an active row, once for a nonzero bias, once for the
    leak (counted for every live neuron: an upper bound). Returns per-bin averages and the live neuron count.
    """
    W1, Wr = np.asarray(W1) != 0, np.asarray(Wr) != 0
    live = W1.any(0) | Wr.any(0) | Wr.any(1)
    if B is not None:
        live |= np.asarray(B) != 0
    ev = np.asarray(in_spikes, dtype=np.float64) @ W1.sum(1)
    sp = np.asarray(hid_spikes, dtype=np.float64) @ Wr.sum(1)
    nb = int((np.asarray(B) != 0).sum()) if B is not None else int(live.sum())
    return {"membrane_clocks": float(ev.mean() + sp.mean() + nb + live.sum()),
            "row_cycles": float(np.asarray(in_spikes).sum(1).mean() + np.asarray(hid_spikes).sum(1).mean()),
            "spikes": float(np.asarray(hid_spikes).sum(1).mean()), "live_neurons": int(live.sum())}


def flip_flops(*shapes_and_bits):
    """Bits of storage: flip_flops(((96, 20), 4), ((2, 48), 12)) = 96*20*4 + 2*48*12."""
    return int(sum(np.prod(s) * b for s, b in shapes_and_bits))
