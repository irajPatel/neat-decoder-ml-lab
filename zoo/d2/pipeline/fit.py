# Modified by IrajPatel (D2 ML lab, December 2026) from Hyper Grey's Apache-2.0 release: settings NEAT_H (spiking
# neurons in all, default 240) and PRUNE_WEAK (switch off the N neurons of least read-out use, default 0).
"""Fit the shared-timing dual readout with a per-neuron covariance penalty."""
import argparse
import json
from pathlib import Path

import os
import numpy as np
SW = int(os.environ.get("NEAT_H", "240"))  # spiking neurons in all (3 members)
import torch

from export import SESSIONS, joint_network
from forward_refit import (FILTER_TAPS, SPIKE_TAPS, HIGHPASS, WINDOWS, calibration,
                           feature_windows, quantize)
from snn_m2 import M2
from dual_refit import load_bank, session_blocks, exact_outputs
from thin import statistics, prune
from recipe import ALTERNATE_SEED, SETTINGS, WARM

FILTER_SCALES = np.array([0, 2, 4], dtype=np.int64)
SPIKE_SCALES = np.array([0, 0], dtype=np.int64)


def solve(windows, settings, n):
    """Treat all history taps of one cell as a group when regularizing its response."""
    sizes = np.array([m[0] for m in windows])
    center = (sizes.cumsum() - sizes / 2) / sizes.sum() - .5
    factors = np.exp(1.7 * center)
    count, gram, cross, xs, ys = (
        sum(weight * data for weight, data in zip(factors, column, strict=True))
        for column in zip(*(row[:5] for row in windows), strict=True)
    )
    if n > 350000:
        # Two loss functions share a covariance penalty fitted to the original training moments.
        unweighted = np.zeros_like(windows[0][5])
        unweighted[:-3, :-3] = gram
        unweighted[:-3, -3:-1] = cross
        unweighted[:-3, -1] = xs
        unweighted[-1, :-3] = xs
        unweighted[-1, -3:-1] = ys
        unweighted[-1, -1] = count
        tilted = sum(w * row[5] for w, row in zip(factors, windows, strict=True))
        tilted *= count / tilted[-1, -1]
    gram -= np.outer(xs, xs / count)
    cross -= np.outer(xs, ys / count)
    pressure_f, corr_f, pressure_s, corr_s, floor = settings
    diagonal = gram.diagonal().clip(1e-12)
    penalty = np.zeros_like(gram)
    # Feature order within a tap is 48 columns from A then 48 from B.
    taps = np.arange(288).reshape(3, 96)
    spike_ids = 288 + np.arange(2 * SW).reshape(2, SW)
    for group, pressure, corr in ((taps[:, :48], pressure_f, corr_f),
                                  (taps[:, 48:], pressure_f, corr_f),
                                  (spike_ids, pressure_s, corr_s)):
        for i, x in enumerate(group):
            live = diagonal[x][diagonal[x] > 1e-9]
            minimum = floor * np.median(live) if len(live) else 0.
            penalty[x, x] = pressure * np.maximum(diagonal[x], minimum)
            for j, y in enumerate(group):
                if i != j:
                    penalty[x, y] = pressure * corr * gram[x, y]
        # A cell and all its taps get the same multiplier. The new weights have mean one.
        strength = None
        if n > 350000:
            strength = np.repeat(np.diag(gram)[group[0], None], 2, axis=1)
            exponent = 0.7
        elif n > 160000 and len(group) == 2:
            strength = (cross[group] ** 2 / np.diag(gram)[group, None].clip(1e-9)).sum(0)
            exponent = 0.55
        if strength is not None:
            relative = strength / strength.mean(0).clip(1e-12)
            factors_by_cell = (0.25 + relative.mean(1)) ** (-exponent)
            factors_by_cell /= factors_by_cell.mean()
            for first in group:
                for second in group:
                    penalty[first, second] *= factors_by_cell
    if 160000 < n <= 350000:
        penalty *= 1.6
    if n > 350000:
        # Keep the raw mean and feature cross-moments for each coordinate separate.
        solution = []
        for j, sign in enumerate((1., -1.)):
            moment = unweighted + (0.35 * sign) * (tilted - unweighted)
            g = moment[:-3, :-3] - np.outer(moment[:-3, -1], moment[-1, :-3] / moment[-1, -1])
            c = moment[:-3, j - 3] - moment[:-3, -1] * (moment[-1, j - 3] / moment[-1, -1])
            solution.append(np.linalg.solve(g + penalty, c))
        coefficients = np.column_stack(solution)
    else:
        coefficients = np.linalg.solve(gram + penalty, cross)
    return coefficients[288:].reshape(2, SW, 2), coefficients[:288].reshape(3, 96, 2)


def check_bounds(weights):
    """Each filter activation lies in [0,127]. The two banks share 29-bit states."""
    factor = 1 << np.asarray(FILTER_TAPS)[:, None]
    lower = 127 * np.minimum(weights, 0).sum(1, dtype=np.int64) * factor
    upper = 127 * np.maximum(weights, 0).sum(1, dtype=np.int64) * factor + factor - 1
    for lo, hi in ((lower, upper), ((lower >> FILTER_SCALES[:, None]).sum(0),
                                   (upper >> FILTER_SCALES[:, None]).sum(0))):
        if np.any(lo < -(1 << 28)) or np.any(hi >= 1 << 28):
            raise ValueError("Exceeded the 29-bit output state bounds")


def main():
    parser = argparse.ArgumentParser()
    for arg in ("members", "primary", "alternate", "data", "out"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(a.members, weights_only=True, map_location="cpu")
    if WARM:
        # Match the grid used by the continuation including half-way rounding.
        for key in ("w1", "wr"):
            ck["params"][key] = (ck["params"][key].clamp(-120, 120) / 8).round() * 8
    w1, wr, leaks, biases = joint_network(ck["params"], ck["k1"])
    w1, wr = (np.clip(np.rint(x / 8) * 8, -120, 120).astype(np.int8) for x in (w1, wr))
    primary = load_bank(a.primary, 2)
    alternate = load_bank(a.alternate, ALTERNATE_SEED)
    banks = {k: primary[k] for k in ("W1", "W2", "meta_json")}
    banks.update({k + "_alt": alternate[k] for k in ("W1", "W2", "meta_json")})
    banks["S"] = FILTER_SCALES
    import os
    prune_n = int(os.environ.get('PRUNE_WEAK', '0'))

    def fit_all(w1, wr, biases, save):
        rates, used = [], np.zeros(SW)
        for i, name in enumerate(SESSIONS):
            net = M2(w1, wr, biases[i], np.zeros((2,SW,2)), leaks, SPIKE_TAPS, SPIKE_SCALES, 256, 14, 0, 12)
            blocks = session_blocks(a.data / (name + ".npz"), net, (primary, alternate), i)
            rates.append(statistics(a.data / (name + ".npz"), blocks))
            n_fit = sum(len(labels) for _, _, labels in blocks)
            sd = np.vstack([labels for _, _, labels in blocks]).std(0) if n_fit > 350000 else None
            moments = [m for (packed, hidden, labels), n in zip(blocks, WINDOWS, strict=True)
                       for m in feature_windows(np.unpackbits(packed, axis=1), hidden, labels, n, sd)]
            settings = SETTINGS(n_fit)
            ws, wf = solve(moments, settings, n_fit)
            q = quantize(ws, wf, SPIKE_SCALES, FILTER_SCALES)
            check_bounds(q[1])
            raw, targets = exact_outputs(blocks, q, SPIKE_SCALES, FILTER_SCALES)
            if np.any(raw.var(0) == 0):
                raise ValueError("Cannot calibrate a constant prediction")
            gain, offset = calibration(raw, targets)
            dst = a.out / name
            dst.mkdir(parents=True, exist_ok=True)
            if save: np.savez(dst/"model.npz", W1=w1, Wr=wr, B=biases[i].astype(np.int8), W2=q[0],
                     k1=leaks, k2=SPIKE_TAPS, s2=SPIKE_SCALES, hp=HIGHPASS, v_bits=14,
                     w_bits=12, a=gain, b=offset, Q=q[2])
            for tag, value in (("Win", primary["Win"][i]), ("Win_alt", alternate["Win"][i]),
                               ("V", q[1]), ("a", gain), ("Q", q[2])):
                banks[f"{name}__{tag}"] = value
            print(name, "fit", len(targets), "allowed bins", flush=True)
            del moments, blocks
            used += np.abs(ws).sum((0, 2)) * rates[-1][1]
        return rates, used

    if prune_n:
        _, used = fit_all(w1, wr, biases, False)
        live = np.flatnonzero(used > 0)
        gone = live[np.argsort(used[live])[:prune_n]]
        print('switched off', len(gone), 'neurons of least read-out use:', sorted(gone.tolist()), flush=True)
        w1 = w1.copy(); wr = wr.copy(); biases = biases.copy()
        w1[:, gone] = 0; wr[:, gone] = 0; wr[gone, :] = 0; biases[:, gone] = 0
    rates, _ = fit_all(w1, wr, biases, True)
    prune(a.out, SESSIONS, rates, 0, 8, False)
    np.savez(a.out/"fb.npz", **banks)


if __name__ == "__main__":
    main()
