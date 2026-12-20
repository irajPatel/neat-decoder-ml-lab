# Modified by IrajPatel (D2 ML lab, December 2026) from Hyper Grey's Apache-2.0 release: setting NEAT_H (default 240).
"""Remove unused neurons and weak synapses after the temporal readout fit."""
import os
import numpy as np
SW = int(os.environ.get("NEAT_H", "240"))  # spiking neurons in all (3 members)


def statistics(data_path, blocks):
    """Count events and baseline spikes in each permitted block, starting from reset."""
    total = 0
    inputs = np.zeros(96, dtype=np.int64)
    spikes = np.zeros(SW, dtype=np.int64)
    with np.load(data_path, allow_pickle=False) as stream:
        events = stream["spikes"]
        for name, (packed, _, _) in zip(("train", "val"), blocks, strict=True):
            idx = stream["ind_" + name]
            if len(packed) != len(idx):
                raise ValueError("Unequal input and spike lengths")
            inputs += np.count_nonzero(events[idx] > 0, axis=0)
            spikes += np.unpackbits(packed, axis=1).sum(axis=0, dtype=np.int64)
            total += len(idx)
    return inputs / total, spikes / total


def prune(directory, sessions, rates, input_cut, recurrent_cut, compensate):
    """Apply a single group mask to the three recordings and correct the mean drive."""
    idle = np.sum([row[1] for row in rates], axis=0) == 0
    for name, (x, s) in zip(sessions, rates, strict=True):
        f = directory / name / "model.npz"
        with np.load(f, allow_pickle=False) as data:
            model = dict(data)
        w, r = model["W1"].astype(np.int32), model["Wr"].astype(np.int32)
        a, b = w.copy(), r.copy()
        a[np.abs(a) <= input_cut] = 0
        b[np.abs(b) <= recurrent_cut] = 0
        a[:, idle] = 0
        b[:, idle] = 0
        b[idle, :] = 0
        bias = model["B"].astype(np.float64)
        if compensate:
            bias = np.rint(bias + (x @ (w - a) + s @ (r - b))).clip(-127, 127)
        bias[idle] = 0
        model.update(W1=a.astype(np.int8), Wr=b.astype(np.int8), B=bias.astype(np.int8))
        np.savez(f, **model)
