#!/usr/bin/env python3
"""Fit the bit-exact joint readout for two independently trained filter banks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import fbs_int as filter_model
from export import SESSIONS, joint_network
from forward_refit import (
    FILTER_TAPS, FIT_SETTINGS, HIGHPASS, SPIKE_TAPS, WINDOWS,
    calibration, feature_windows, fit_windows, quantize,
)
from snn_m2 import M2, output_shifts, readout_only


POOLED_SETTINGS = (1.7, 0.3)  # Shared recency and ridge; the same penalty for all branches.
FILTER_WIDTH = 48
SPIKING_WIDTH = 240


def load_bank(path, expected_seed):
    with np.load(path, allow_pickle=False) as source:
        bank = {key: source[key] for key in ("Win", "W1", "W2", "meta_json")}
        meta = json.loads(str(bank["meta_json"]))
        if tuple(source["sessions"]) != tuple(SESSIONS):
            raise ValueError(f"{path}: filter training session order does not match SNN training")
    shapes = {"Win": (len(SESSIONS), 96, 20), "W1": (80, 96), "W2": (96, FILTER_WIDTH)}
    for key, shape in shapes.items():
        if bank[key].shape != shape or not np.issubdtype(bank[key].dtype, np.signedinteger):
            raise ValueError(f"{path}: invalid {key} dimensions or dtype")
    if (tuple(meta["ks"]) != filter_model.K or tuple(meta["qs"]) != filter_model.QS
            or (meta["rk3"], meta["rk5"]) != (3, 5) or meta["khp"] != HIGHPASS
            or meta["seed"] != expected_seed):
        raise ValueError(f"{path}: inconsistent filter constants or seed")
    if np.any(np.abs(bank["Win"].astype(np.int64)) > 7):
        raise ValueError(f"{path}: projection coefficients must be in [-7, 7]")
    for key in ("W1", "W2"):
        if not np.isin(bank[key], (-4, -2, -1, 0, 1, 2, 4)).all():
            raise ValueError(f"{path}: {key} contains a coefficient outside the signed PoT grid")
    return bank


def session_blocks(data_path, model, banks, session_index):
    blocks = []
    with np.load(data_path, allow_pickle=False) as data:
        spikes, velocities = data["spikes"], data["vel"]
        if spikes.ndim != 2 or spikes.shape[1] != 96 or velocities.shape != (len(spikes), 2):
            raise ValueError(f"{data_path}: expected 96 spike channels and two velocity axes")
        first = 0
        for split, windows in zip(("train", "val"), WINDOWS, strict=True):
            indices = data[f"ind_{split}"]
            if (len(indices) < 4 * windows or not np.all(np.diff(indices) == 1)
                    or int(indices[0]) != first or int(indices[-1]) >= len(spikes)):
                raise ValueError(f"{data_path}: expected consecutive training and validation blocks")
            stop = int(indices[-1]) + 1
            allowed = slice(first, stop)
            events = spikes[allowed] > 0
            labels = velocities[allowed].astype(np.float64)
            if not np.isfinite(labels).all():
                raise ValueError(f"{data_path}: invalid velocity in {split} block")
            # Each block is an independent stream from reset, matching the earlier pooled fit.
            model.reset()
            raster = np.empty((len(events), model.H), dtype=np.uint8)
            for t, event in enumerate(events):
                raster[t] = model.hidden_step(np.flatnonzero(event))
            hidden = np.column_stack([filter_model.replay(events, bank["Win"][session_index], bank["W1"], bank["W2"])
                                      .astype(np.uint8) for bank in banks])
            blocks.append((np.packbits(raster, axis=1), hidden, labels))
            first = stop
    return blocks


def exact_outputs(blocks, weights, spike_scales, filter_scales):
    spike_weights, filter_weights, mix = weights
    raw, labels = [], []
    for packed, hidden, targets in blocks:
        raster = np.unpackbits(packed, axis=1)
        spikes = readout_only(raster, spike_weights, SPIKE_TAPS, spike_scales, HIGHPASS, 12)
        ranges = {}
        # Both H2 banks enter the same dot product before the shift and trace states.
        filtered = filter_model.readout(hidden, filter_weights, filter_scales, HIGHPASS, ranges)
        filter_model.check_widths(dict(drive=0, filt=0, a1=0, a2=0, f_clips=0, **ranges))
        raw.append(filtered + ((spikes << 2) >> mix))
        labels.append(targets)
    return np.concatenate(raw), np.concatenate(labels)
