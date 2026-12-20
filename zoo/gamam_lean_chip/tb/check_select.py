#!/usr/bin/env python3
"""Checks a simulation of a selected stream (select_tests.py) against golden(), bit for bit.
golden() is run from reset on exactly the bins of the stream (select_bins.npy, in order), as the circuit saw them.
Also compares the clock cycles of the run (the RT: line of sim.log) with the Python estimate 253 + 2 x events.
Usage: check_select.py <session> <select dir> <sim out dir>      (exit status 0 when every output matches)"""
import re
import sys
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(SUB / "pipeline"))
import gamam_hw as g  # noqa: E402


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        return 2
    session, sel_dir, sim_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    model = g.load_model()
    spikes, _, blocks = g.load(REPO / "data" / "prepared" / f"{session}.npz")
    sel = np.load(sel_dir / "select_bins.npy")
    x = spikes[blocks["test"]][sel]
    want = g.golden(x, model["sessions"][session], model["shared"], model["fmt"])
    res = np.loadtxt(sim_dir / "out.txt", ndmin=2)
    n = len(res)
    got = res[:, 1:3].astype(np.int64)
    ok = n == len(x) and np.array_equal(res[:, 0].astype(int), np.arange(n)) and np.array_equal(got, want[:n])
    bad = np.flatnonzero((got != want[:n]).any(1)) if n <= len(x) else []
    print(f"{session}: {n} of {len(x)} bins in out.txt; {len(bad)} differ"
          + (f" (first: bin {bad[0]}, circuit {tuple(got[bad[0]])}, golden {tuple(want[bad[0]])})" if len(bad) else ""))
    log = (sim_dir / "sim.log").read_text() if (sim_dir / "sim.log").exists() else ""
    m = re.search(r"clk_cycles_in_window=(\d+)", log)
    if m:
        est = 253 * len(x) + 2 * int(x.sum())
        print(f"  clock cycles: circuit {int(m.group(1))}, Python estimate {est} "
              f"({int(m.group(1)) / len(x):.1f} vs {est / len(x):.1f} per bin)")
    print("BIT-EXACT" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
