#!/usr/bin/env python3
"""Write a token stream for the testbench from a prepared session.

One hex byte per line: 00..5f = an active channel of the current bin (ascending order), ff = end of the bin (the tick).
The testbench reads tokens until the end of the file.

Usage: make_stream.py data/prepared/<session>.npz -o <file.hex> [--block test|val|train] [--start S] [--n_bins N]
                      [--empty]
  --start and --n_bins select bins inside the block (default: the whole block)
  --empty writes the ticks only (the empty-stream check of the evaluation)
"""
import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("npz", type=Path, help="a prepared session, data/prepared/<session>.npz")
    ap.add_argument("-o", "--out", type=Path, required=True, help="the stream file to write (.hex)")
    ap.add_argument("--block", default="test", choices=("train", "val", "test"), help="the block (default: test)")
    ap.add_argument("--start", type=int, default=0, help="the first bin, counted from the start of the block")
    ap.add_argument("--n_bins", type=int, default=0, help="the number of bins (default 0: to the end of the block)")
    ap.add_argument("--empty", action="store_true", help="ticks only, without events (the empty-stream check)")
    a = ap.parse_args()

    data = np.load(a.npz)
    block = data["ind_" + a.block]
    assert np.all(np.diff(block) == 1), "the block is not one contiguous range of bins"
    first = int(block[0]) + a.start
    last = int(block[-1]) + 1 if a.n_bins == 0 else first + a.n_bins
    last = min(last, int(block[-1]) + 1)
    spikes = data["spikes"][first:last] > 0

    lines = []
    for t in range(last - first):
        if not a.empty:
            lines += [f"{channel:02x}" for channel in np.flatnonzero(spikes[t])]
        lines.append("ff")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    partial = a.out.with_name(a.out.name + ".partial")       # the file gets its name when it is complete
    partial.write_text("\n".join(lines) + "\n")
    partial.replace(a.out)
    n_events = 0 if a.empty else int(spikes.sum())
    print(f"{a.out}: {last - first} bins, {n_events} events, {a.block} bins [{first}, {last}) of the session")


if __name__ == "__main__":
    main()
