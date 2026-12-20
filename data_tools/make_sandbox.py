#!/usr/bin/env python3
"""Organiser side: the sandbox copy of a prepared session, on which submitted pipelines are rerun.

The test block is blanked: its labels are set to NaN and its spikes to zero, so that the regenerated parameters
provably come from the training and validation blocks only (RULES.md, sections 5 and 8).
Usage: make_sandbox.py data/prepared/<session>.npz -o data/sandbox/<session>.npz
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", type=Path, help="a prepared session, data/prepared/<session>.npz")
    ap.add_argument("-o", "--out", type=Path, required=True, help="the sandbox copy, data/sandbox/<session>.npz")
    a = ap.parse_args()

    data = dict(np.load(a.npz))
    test = data["ind_test"]
    velocity = data["vel"].copy()
    velocity[test] = np.nan
    spikes = data["spikes"].copy()
    spikes[test] = 0
    data.update(vel=velocity, spikes=spikes, test_labels_hidden=np.array(True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    partial = a.out.with_name(a.out.stem + ".partial.npz")   # the file gets its name when it is complete
    np.savez_compressed(partial, **data)
    partial.replace(a.out)
    print(f"{a.out}: test block blanked ({len(test)} bins: labels NaN, spikes 0)")


if __name__ == "__main__":
    main()
