#!/usr/bin/env python3
"""Checks the GamAM-HW Verilog against golden() of pipeline/gamam_hw.py, from the files of ravi_gamam/tb/run_probe.sh:
  1. the configuration as the circuit holds it (probe lines pq, beta, ro) = the trained model (models/gamam_hw.json);
  2. every value group that the probe wrote per bin (acc, z, s, f, ...) = the same values of golden(), bit for bit;
  3. the testbench's out.txt: one line per bin, numbered from 0, out_x and out_y = the golden values named by --out
     (default `out`: golden()'s two outputs, the finished circuit; earlier steps used e.g. F:0,F:99 or H2:24,H2:5),
     and the latency of each bin.
It also reports how many of the 100 features change from one bin to the next (the work of a layer that only
processes changes).
Usage: check_probe.py <session> <out dir> [--out out | H2:24,H2:5] [--data <dir with the prepared .npz>]
Exit status 0 when everything matches."""
import argparse
import sys
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(SUB / "pipeline"))
import gamam_hw as g  # noqa: E402

PROBE_TO_GOLDEN = {"acc": "acc", "z": "z", "s": "S", "f": "F", "fu": "Fu", "h1": "H1", "h1u": "H1u", "h2": "H2"}    # probe key -> key of golden()'s trace


def unpack(hexstr, n, bits):
    """n signed fields of `bits` bits from a hex number, element 0 in the lowest bits."""
    if any(ch in hexstr.lower() for ch in "xz"):
        raise ValueError("unknown bits (x or z): some words were never written")
    v, mask = int(hexstr, 16), (1 << bits) - 1
    fields = [(v >> (bits * e)) & mask for e in range(n)]
    return np.array([f - (1 << bits) if f >> (bits - 1) else f for f in fields], dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session")
    ap.add_argument("out_dir")
    ap.add_argument("--out", default="out",
                    help="golden values of out_x,out_y: `out` (golden()'s outputs, default) or key:column,key:column")
    ap.add_argument("--data", default=str(REPO / "data" / "prepared"))
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    model = g.load_model()
    sp, fmt = model["sessions"][a.session], model["fmt"]
    P, C, H2 = g.P, g.C, g.H2N
    ok = True

    config, rows = {}, {}
    for ln in (out_dir / "probe.txt").read_text().split("\n"):
        if not ln.strip():
            continue
        key, rest = ln.split(" ", 1)
        if key in ("pq", "beta", "ro"):
            config[key] = rest.strip()
        else:
            rows.setdefault(key, []).append([int(v) for v in rest.split()])

    # 1. the stored configuration
    try:
        got = {"Pq": unpack(config["pq"], C * P, fmt["p_bits"]).reshape(C, P).T,
               "beta": unpack(config["beta"], P, model["widths"]["z"]),
               "R": unpack(config["ro"], 2 * H2, fmt["r_bits"]).reshape(2, H2)}
    except (KeyError, ValueError) as e:
        print(f"FAIL configuration: {e}")
        return 1
    for name, v in got.items():
        want = np.asarray(sp[name], dtype=np.int64)
        same = v.shape == want.shape and np.array_equal(v, want)
        ok &= same
        print(f"  configuration {name:4s} {str(want.shape):9s}: {'identical' if same else 'DIFFERENT'}")

    # 2. the values of every bin
    n = min(len(v) for v in rows.values())
    spikes, _, blocks = g.load(Path(a.data) / f"{a.session}.npz")
    x = spikes[blocks["test"]][:n]
    gout, trace = g.golden(x, sp, model["shared"], fmt, keep=True)
    for key, vals in rows.items():
        got = np.array(vals[:n], dtype=np.int64)
        want = trace[PROBE_TO_GOLDEN[key]].reshape(n, -1)
        same = got.shape == want.shape and np.array_equal(got, want)
        ok &= same
        note = ""
        if not same and got.shape == want.shape:
            bad = np.flatnonzero((got != want).any(1))
            col = np.flatnonzero(got[bad[0]] != want[bad[0]])[0]
            note = f": {len(bad)} bins differ, first bin {bad[0]} column {col} ({got[bad[0], col]} vs {want[bad[0], col]})"
        print(f"  {key:3s} {n} bins x {want.shape[1]:3d}: {'identical to golden()' if same else 'DIFFERENT' + note}"
              f"   (range {got.min()} .. {got.max()})")

    # 3. the testbench's result lines
    res = np.loadtxt(out_dir / "out.txt", ndmin=2)
    if a.out == "out":
        cols, names = [gout[:, 0], gout[:, 1]], ["out[0]", "out[1]"]
    else:
        cols, names = [], a.out.split(",")
        for spec in names:
            key, col = spec.split(":")
            cols.append(trace[key].reshape(n, -1)[:, int(col)])
    bins, ox, oy, lat = res[:, 0].astype(int), res[:, 1].astype(np.int64), res[:, 2].astype(np.int64), res[:, 3]
    same = len(res) == n and np.array_equal(bins, np.arange(n)) and np.array_equal(ox, cols[0]) \
        and np.array_equal(oy, cols[1])
    ok &= same
    print(f"  out.txt: {len(res)} lines, out_x = golden {names[0]} and out_y = golden {names[1]}:"
          f" {'yes' if same else 'NO'}; latency from the tick {lat.min():.0f} .. {lat.max():.0f} ns")

    # information: how many features change from one bin to the next
    F = trace["F"]
    ch = (np.diff(F, axis=0) != 0)
    per_speed = ch.reshape(len(ch), g.K, P).sum(2).mean(0)
    print(f"  features that change per bin: {ch.sum(1).mean():.1f} of {F.shape[1]} (by speed k = "
          + ", ".join(f"{k}: {v:.1f}" for k, v in zip(g.KS, per_speed)) + ")")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
