#!/usr/bin/env python3
"""Fit the short-trace hybrid readout on the supplied training and validation recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

import fbs_int as filter_model
from export import SESSIONS, joint_network
from snn_m2 import M2, output_shifts, readout_only


SPIKE_TAPS = (3, 5)
FILTER_TAPS = (0, 4, 7)
HIGHPASS = 11
BLOCK = 4096
STRIDE = 4
WINDOWS = (8, 4)
FIT_SETTINGS = {
    "indy_20160622_01": (1.7, 0.1),
    "indy_20160630_01": (1.7, 0.3),
    "indy_20170131_02": (0.0, 0.3),
}


def trace(block, shift, level, integral):
    output = np.empty(block.shape, dtype=np.float64)
    decay = 1 - 2.0 ** (-shift) if shift else 0.0
    highpass = 2.0 ** -HIGHPASS
    for row, values in enumerate(block):
        level *= decay
        level += values
        value = level - highpass * integral
        integral += value
        output[row] = value
    return output


def feature_windows(raster, hidden, labels, windows, direction_sd=None):
    n_snn = raster.shape[1]
    n_filter = hidden.shape[1]
    n_features = len(SPIKE_TAPS) * n_snn + len(FILTER_TAPS) * n_filter
    filter_level = np.zeros((len(FILTER_TAPS), n_filter))
    filter_integral = np.zeros_like(filter_level)
    spike_level = np.zeros((len(SPIKE_TAPS), n_snn))
    spike_integral = np.zeros_like(spike_level)
    edges = np.linspace(0, len(labels), windows + 1, dtype=int)

    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        gram = np.zeros((n_features, n_features))
        cross = np.zeros((n_features, 2))
        features_sum = np.zeros(n_features)
        label_sum = np.zeros(2)
        tilted = np.zeros((n_features + 3, n_features + 3)) if direction_sd is not None else None
        bins = 0
        for lo in range(start, stop, BLOCK):
            hi = min(lo + BLOCK, stop)
            filter_block, spike_block = hidden[lo:hi], raster[lo:hi]
            groups = [trace(filter_block, tap, filter_level[i], filter_integral[i]) for i, tap in enumerate(FILTER_TAPS)]
            groups.extend(trace(spike_block, tap, spike_level[i], spike_integral[i]) for i, tap in enumerate(SPIKE_TAPS))
            sample = slice((-lo) % STRIDE, None, STRIDE)
            features = np.concatenate([group[sample] for group in groups], axis=1)
            labels_block = labels[lo:hi][sample]
            gram += features.T @ features
            cross += features.T @ labels_block
            features_sum += features.sum(0)
            label_sum += labels_block.sum(0)
            if tilted is not None:
                vx, vy = (labels_block / direction_sd).T
                ux, uy = vx * vx, vy * vy
                emphasis = 1.0 + (ux - uy) / (0.4 + ux + uy)
                augmented = np.column_stack((features, labels_block, np.ones(len(features))))
                weighted = augmented * np.sqrt(emphasis[:, None])
                tilted += weighted.T @ weighted
            bins += len(features)
        row = bins, gram, cross, features_sum, label_sum
        yield row if tilted is None else (*row, tilted)


def fit_windows(windows, filter_width, settings):
    age, penalty = settings
    counts = np.array([row[0] for row in windows])
    centers = (counts.cumsum() - counts / 2) / counts.sum() - 0.5
    factors = np.exp(age * centers)
    count, gram, cross, features_sum, label_sum = (
        sum(factor * value for factor, value in zip(factors, field, strict=True))
        for field in zip(*windows, strict=True)
    )
    gram -= np.outer(features_sum, features_sum / count)
    cross -= np.outer(features_sum, label_sum / count)
    weights = np.linalg.solve(gram + np.diag(penalty * np.maximum(gram.diagonal(), 1e-12)), cross)
    filter_size = len(FILTER_TAPS) * filter_width
    return weights[filter_size:].reshape(len(SPIKE_TAPS), -1, 2), weights[:filter_size].reshape(len(FILTER_TAPS), -1, 2)


def fit(session, blocks):
    windows = [moment for (spikes, hidden, labels), count in zip(blocks, WINDOWS, strict=True)
               for moment in feature_windows(spikes, hidden, labels, count)]
    return fit_windows(windows, blocks[0][1].shape[1], FIT_SETTINGS[session])


def quantize(spiking, filtered, spike_scales, filter_scales, mix=None):
    spike_weights = spiking * (2.0 ** spike_scales[:, None, None])
    filter_weights = filtered * (2.0 ** filter_scales[:, None, None])
    max_spike = np.abs(spike_weights).max(axis=(0, 1))
    max_filter = np.abs(filter_weights).max(axis=(0, 1))
    shifts = (np.rint(np.log2(max_filter / max_spike * 2047 / 127) + 2).clip(0, 15).astype(np.int64)
              if mix is None else mix)
    gain = np.maximum(max_filter / 127, max_spike * 2.0 ** (shifts - 2) / 2047)
    q_spike = np.rint(spike_weights * 2.0 ** (shifts - 2) / gain).clip(-2047, 2047).astype(np.int16)
    q_filter = np.rint(filter_weights / gain).clip(-127, 127).astype(np.int8)
    return q_spike, q_filter, shifts


def calibration(outputs, labels):
    raw = outputs.astype(np.float64)
    mean_raw, mean_labels = raw.mean(0), labels.mean(0)
    centered = raw - mean_raw
    gain = np.round((centered * (labels - mean_labels)).sum(0) / (centered ** 2).sum(0), 12)
    offset = np.round(mean_labels - mean_raw * gain, 12)
    return gain, offset


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("members")
    parser.add_argument("fb_net", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()

    checkpoints = [torch.load(path, map_location="cpu", weights_only=True) for path in args.members.split(",")]
    params = {key: torch.cat([checkpoint["params"][key] for checkpoint in checkpoints])
              for key in ("w1", "wr", "bias")}
    input_weights, recurrent, k1, biases = joint_network(params, torch.cat([part["k1"] for part in checkpoints]))
    # Match the published Akshobhya_2 export's signed weights at 8-unit resolution.
    input_weights, recurrent = (
        np.clip(np.rint(matrix / 8) * 8, -120, 120).astype(np.int64)
        for matrix in (input_weights, recurrent)
    )
    filt = np.load(args.fb_net, allow_pickle=False)
    meta = json.loads(str(filt["meta_json"]))
    assert tuple(meta["ks"]) == filter_model.K and tuple(meta["qs"]) == filter_model.QS
    assert meta["khp"] == HIGHPASS and np.abs(filt["Win"]).max() <= 7

    learned = {}
    for index, session in enumerate(SESSIONS):
        model = M2(input_weights, recurrent, biases[index], np.zeros((2, len(recurrent), 2)),
                   k1, SPIKE_TAPS, (0, 0), 256, 14, 0, 12)
        blocks = []
        with np.load(args.data / f"{session}.npz", allow_pickle=False) as recording:
            for split in ("train", "val"):
                indices = recording[f"ind_{split}"]
                events = recording["spikes"][indices] > 0
                labels = recording["vel"][indices].astype(np.float64)
                _, _, raster = model.run(events, return_spikes=True)
                hidden = filter_model.replay(events, filt["Win"][index], filt["W1"], filt["W2"])
                blocks.append((np.packbits(raster, axis=1), hidden.astype(np.uint8), labels))
        parts = [(np.unpackbits(packed, axis=1)[:, :len(recurrent)], hidden, labels)
                 for packed, hidden, labels in blocks]
        learned[session] = (fit(session, parts), blocks)
        print(f"{session}: fitted short-trace readout", flush=True)

    spike_scales = np.array(output_shifts([learned[s][0][0] for s in SESSIONS], SPIKE_TAPS))
    filter_peak = np.max([np.abs(learned[s][0][1]).max(axis=(1, 2)) for s in SESSIONS], axis=0)
    filter_scales = np.rint(np.log2(filter_peak[0] / filter_peak)).clip(0, 24).astype(np.int64)
    filter_bank = {key: filt[key] for key in ("W1", "W2", "meta_json")}
    filter_bank["S"] = filter_scales

    for index, session in enumerate(SESSIONS):
        (spiking, filtered), blocks = learned[session]
        spike_weights, filter_weights, shifts = quantize(spiking, filtered, spike_scales, filter_scales)
        outputs, labels = [], []
        for packed, hidden, velocity in blocks:
            raster = np.unpackbits(packed, axis=1)[:, :len(recurrent)]
            spiking_response = readout_only(raster, spike_weights, SPIKE_TAPS, spike_scales, HIGHPASS, 12)
            ranges = {}
            filtered_response = filter_model.readout(hidden, filter_weights, filter_scales, HIGHPASS, ranges)
            filter_model.check_widths(dict(drive=0, filt=0, a1=0, a2=0, f_clips=0, **ranges))
            outputs.append(filtered_response + ((spiking_response << 2) >> shifts))
            labels.append(velocity)
        gain, offset = calibration(np.concatenate(outputs), np.concatenate(labels))
        folder = args.out / session
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "model.npz", W1=input_weights.astype(np.int8), Wr=recurrent.astype(np.int8),
                 B=biases[index].astype(np.int8), W2=spike_weights, k1=k1, k2=SPIKE_TAPS,
                 s2=spike_scales, hp=HIGHPASS, v_bits=14, w_bits=12, a=gain, b=offset, Q=shifts)
        filter_bank[f"{session}__Win"] = filt["Win"][index]
        filter_bank[f"{session}__V"] = filter_weights
        filter_bank[f"{session}__a"] = gain
        filter_bank[f"{session}__Q"] = shifts
    np.savez(args.out / "fb.npz", **filter_bank)


if __name__ == "__main__":
    main()
