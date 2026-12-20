#!/usr/bin/env python3
"""Compare a testbench output file with the integer model, bin by bin, and report the R² of both.

Usage: check_bitexact.py <session> <prepared .npz> <out.txt>
The output file of tb/run_rtl.sh has one line per bin, <bin> <x> <y> <latency_ns> <t_out_ns>, from the first test
bin. Exit status 1 when any bin differs.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gamam_hw as g  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    session, npz, out_txt = sys.argv[1:4]
    model = g.load_model()
    sp = model["sessions"][session]
    spikes, vel, blocks = g.load(npz)
    circuit = np.loadtxt(out_txt, dtype=np.int64, ndmin=2, usecols=(1, 2))
    bins = blocks["test"][: len(circuit)]
    reference = g.golden(spikes[bins], sp, model["shared"], model["fmt"])
    differ = np.flatnonzero((reference != circuit).any(axis=1))
    print(f"{len(circuit)} bins, {len(differ)} differ; R² of the integer model "
          f"{g.r2(g.apply_affine(reference, sp['affine']), vel[bins]):.4f}, "
          f"of the circuit {g.r2(g.apply_affine(circuit, sp['affine']), vel[bins]):.4f}")
    if len(differ):
        i = differ[0]
        sys.exit(f"first difference at bin {i}: circuit {circuit[i].tolist()}, integer model {reference[i].tolist()}")
    print("BIT-EXACT")


if __name__ == "__main__":
    main()
