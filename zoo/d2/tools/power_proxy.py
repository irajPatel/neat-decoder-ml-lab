#!/usr/bin/env python3
"""A fast power proxy for the spiking groups: the circuit's work per 4 ms bin, counted in software.

The rules of the circuit (rtl/neat_snn.v of Hyper Grey's design): a neuron's membrane register is clocked
  * in an event row (an electrode fired) only if its input weight in that row is nonzero,
  * in a spike row (a neuron of its group fired) only if its recurrent weight in that row is nonzero,
  * in the bias cycle only if its bias is nonzero,
  * in the leak cycle only if v < 0 or v >= 2^k1 (otherwise the leak changes nothing).
Every event and every spike is one row cycle of the controller (one ROM read, one read-out update).

Fewer membrane clocks and fewer row cycles mean less dynamic power in the spiking groups (about 45 % of D2's chip
power). The filter networks (about 54 %) and leakage (about 31 % of the total) are not in this count. For a real
number, run the challenge's power estimate (see README, "Back to the RTL").

Reference, D2 (models trained on data/trainonly), validation block: 1307 membrane clocks and 18.5 row cycles
per bin.

Usage: power_proxy.py <models dir> <data dir with the block, e.g. data/prepared> [val|test]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from export import SESSIONS                               # noqa: E402

KEYS = ("event_clocks", "spike_clocks", "bias_clocks", "leak_clocks", "row_cycles", "spikes")


def count(m, events, v_bits=14, theta=256):
    W1, Wr = m["W1"].astype(np.int64), m["Wr"].astype(np.int64)
    B, k1 = m["B"].astype(np.int64), m["k1"].astype(np.int64)
    vmax = (1 << (v_bits - 1)) - 1
    nz1, nzr, nb, lim = (W1 != 0).sum(1), (Wr != 0).sum(1), int((B != 0).sum()), (1 << k1)
    v = np.zeros(W1.shape[1], dtype=np.int64)
    c = np.zeros(len(KEYS))
    for e in events:
        act = np.flatnonzero(e)
        for ch in act:
            v = np.clip(v + W1[ch], -vmax - 1, vmax)
        v = np.clip(v + B, -vmax - 1, vmax)
        leak_on = (v < 0) | (v >= lim)
        vl = v - (v >> k1)
        sp = vl >= theta
        v = np.where(sp, 0, vl)
        ks = np.flatnonzero(sp)
        for k in ks:
            v = np.clip(v + Wr[k], -vmax - 1, vmax)
        c += (nz1[act].sum(), nzr[ks].sum(), nb, leak_on.sum(), len(act) + len(ks), len(ks))
    return c / len(events)


def main():
    M, D = Path(sys.argv[1]), Path(sys.argv[2])
    block = sys.argv[3] if len(sys.argv) > 3 else "val"
    res = {"models": str(M), "block": block, "sessions": {}}
    for s in SESSIONS:
        m = np.load(M / s / "model.npz")
        d = np.load(D / f"{s}.npz")
        c = count(m, d["spikes"][d["ind_" + block]] > 0)
        res["sessions"][s] = dict(zip(KEYS, map(float, c)))
        res["sessions"][s]["membrane_clocks"] = float(c[:4].sum())
        print(f"{s}: membrane clocks {c[:4].sum():.0f} per bin (events {c[0]:.0f}, spikes {c[1]:.0f}, bias {c[2]:.0f}, "
              f"leak {c[3]:.0f}), row cycles {c[4]:.1f}, spikes {c[5]:.2f}", flush=True)
    mean = {k: float(np.mean([v[k] for v in res["sessions"].values()])) for k in (*KEYS, "membrane_clocks")}
    m0 = np.load(M / SESSIONS[0] / "model.npz")
    mean.update(nz_W1=int((m0["W1"] != 0).sum()), nz_Wr=int((m0["Wr"] != 0).sum()),
                live_neurons=int((np.abs(m0["W1"]).sum(0) > 0).sum()))
    res["mean"] = mean
    print(f"PROXY {block}: membrane clocks {mean['membrane_clocks']:.0f} per bin, row cycles {mean['row_cycles']:.1f}, "
          f"nonzero W1 {mean['nz_W1']}, nonzero Wr {mean['nz_Wr']}, live neurons {mean['live_neurons']}  [{M}]")
    (M / f"power_proxy_{block}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
