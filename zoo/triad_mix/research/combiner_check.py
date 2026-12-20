#!/usr/bin/env python3
"""Triad, step 1: the combiner in integers. Per session and axis y = (c1*o1 + c2*o2 + c3*o3) >> s, with constants
c_m of B bits (signed; the largest |c| = 2^(B-1) - 1) and the host's affine a*y + b. Prints the test R² against the
exact float average of the calibrated members, and the bits of the sum before the shift (out_x / out_y are 32 bits).
Members: our GamAM seed 0 + J.d'Arc (published) + MASIHA's SNN (published): float average 0.7773.
Usage: combiner_check.py [member,member,member]"""
import sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[2]
MEM = R / "ML_APPROACH" / "research" / "members"
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
names = (sys.argv[1] if len(sys.argv) > 1 else "ours_s0,jdarc_1,masiha_1").split(",")


def r2(p, l):
    return float(np.mean(1 - ((p - l) ** 2).sum(0) / ((l - l.mean(0)) ** 2).sum(0)))


data = []
for s in SESSIONS:
    d = np.load(R / "data" / "prepared" / f"{s}.npz")
    z = [np.load(MEM / f"{n}_{s}.npz") for n in names]
    data.append(([m["test"].astype(np.int64) for m in z], [m["a"] for m in z], [m["b"] for m in z],
                 d["vel"][d["ind_test"]].astype(np.float64)))
    print(f"{s}: largest |output| in bits: " + ", ".join(f"{n} {int(np.abs(m['test']).max()).bit_length()}"
                                                         for n, m in zip(names, z)))
exact = np.mean([r2(sum(a * o + b for o, a, b in zip(O, A, Bb)) / len(O), lab) for O, A, Bb, lab in data])
print(f"exact float average: {exact:.6f}")
for B in (4, 5, 6, 7, 8, 10, 12):
    q = 2 ** (B - 1) - 1
    r, bits = [], 0
    for O, A, Bb, lab in data:
        pred = np.zeros_like(lab)
        for ax in range(2):
            amax = max(abs(a[ax]) for a in A)
            c = [int(round(a[ax] / amax * q)) for a in A]
            acc = sum(ci * o[:, ax] for ci, o in zip(c, O))
            bits = max(bits, int(np.abs(acc).max()).bit_length() + 1)
            s = max(0, int(np.abs(acc).max()).bit_length() + 1 - 30)        # y keeps 2 bits of headroom in 32
            y = acc >> s
            pred[:, ax] = amax / q * 2.0 ** s / len(O) * y + np.mean([b[ax] for b in Bb])
        r.append(r2(pred, lab))
    print(f"B = {B:2d} bits: R² {np.mean(r):.6f} (loss {exact - np.mean(r):+.6f}); sum before the shift {bits} bits")
