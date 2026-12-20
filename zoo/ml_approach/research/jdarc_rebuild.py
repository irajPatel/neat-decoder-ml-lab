#!/usr/bin/env python3
"""Rebuild J.d'Arc's GamAM-MLP (submissions/jdarc_1, Apache-2.0) from its generated RTL files and run an exact,
vectorised copy of its integer reference (pipeline/gam_pot3_int.py: ref_sim_scalar) on the val and test blocks.
Vectorised on the assumption of its README that no layer sum saturates; checked by reproducing the official test R².
Weights: neat_weights.vh (L1 80x96 and L2 96x48 PoT3 ROMs: `7'd r: rom_code = 3'd c`), neat_weights.hex (Win 96x20
6-bit, read-out Wd0/Wd3/Wd5 48x2, skip Wb 80x2), neat_config.vh (ks, qs), affine.json (a; b = 0).
Saves per session: out (val, test) and the 48 h2 values per bin (for joint read-outs).
Usage: jdarc_rebuild.py <out dir> [sessions]"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SUB = Path(os.environ.get("JDARC_SUB", REPO / "submissions" / "jdarc_1"))   # a re-trained copy: JDARC_SUB, JDARC_TAG
TAG = os.environ.get("JDARC_TAG", "jdarc_1")
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
CODE = {0: 0, 1: 1, 2: 2, 3: 4, 5: -1, 6: -2, 7: -4}


def sat(x, bits):
    return np.clip(x, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)


def round_away(x, k):
    h = 1 << (k - 1)
    return np.where(x >= 0, (x + h) >> k, -((-x + h) >> k))


def roms(vh):
    text = vh.read_text()
    W1, W2 = np.zeros((80, 96), dtype=np.int64), np.zeros((96, 48), dtype=np.int64)
    for kind, W in (("l1", W1), ("l2", W2)):
        for k, body in re.findall(rf"module neat_{kind}_nrn_(\d+) \((.*?)endmodule", text, re.S):
            for r, c in re.findall(r"7'd\s*(\d+): rom_code = 3'd(\d+);", body):
                W[int(r), int(k)] = CODE[int(c)]
    return W1, W2


def image(hexfile):
    words = {}
    for ln in hexfile.read_text().splitlines():
        if ln.startswith("@"):
            a, d = ln[1:].split()
            words[int(a, 16)] = int(d, 16)

    def s(v, b):
        return v - (1 << b) if v >> (b - 1) else v

    Win = np.zeros((96, 20), dtype=np.int64)
    for c in range(96):
        for g in range(4):
            for t in range(5):
                Win[c, 5 * g + t] = s((words[4 * c + g] >> (6 * t)) & 0x3F, 6)
    rows = []
    addr = 0x180
    for _ in range(6):
        row = []
        for w in range(12):
            row += [s((words[addr] >> (8 * b)) & 0xFF, 8) for b in range(4)]
            addr += 1
        rows.append(row)
    Wd = [np.array([rows[2 * i], rows[2 * i + 1]], dtype=np.int64).T for i in range(3)]    # Wd0, Wd3, Wd5: 48 x 2
    Wb = np.zeros((80, 2), dtype=np.int64)
    addr = 0x200
    for ax in range(2):
        for w in range(20):
            for b in range(4):
                Wb[4 * w + b, ax] = s((words[addr] >> (8 * b)) & 0xFF, 8)
            addr += 1
    return Win, Wd, Wb


def run(spk, Win, W1, W2, Wd, Wb, ks, qs, rk3=3, rk5=5, khp=11):
    T = len(spk)
    acc = spk.astype(np.int64) @ Win                       # T x 20 (no saturation: |sum| < 2^17)
    xp = sat(acc << 8, 20)
    S = np.zeros((5, 20), dtype=np.int64)
    R = np.zeros((5, 20), dtype=np.int64)
    feat = np.zeros((T, 80), dtype=np.int64)
    src = (None, 0, 1, 2, None)
    for t in range(T):
        x = xp[t]
        for st in range(5):
            inp = x if src[st] is None else S[src[st]]
            d = inp - S[st] + R[st]
            step = d >> ks[st]
            R[st] = d - (step << ks[st])
            S[st] = sat(S[st] + step, 20)
        feat[t, 0:20] = S[0]
        feat[t, 20:40] = S[1]
        feat[t, 40:60] = S[3]
        feat[t, 60:80] = S[4]
    for i, q in enumerate(qs):
        feat[:, 20 * i:20 * i + 20] = sat(round_away(feat[:, 20 * i:20 * i + 20], q), 8)
    a1 = feat @ W1
    h1 = np.where(a1 <= 0, 0, np.minimum(127, round_away(a1, 4)))
    a2 = h1 @ W2
    h2 = np.where(a2 <= 0, 0, np.minimum(127, round_away(a2, 4)))
    d0, d3, d5 = (h2 @ W for W in Wd)
    bb = feat @ Wb
    out = np.zeros((T, 2), dtype=np.int64)
    l3, r3, l5, r5, lh, rh = (np.zeros(2, dtype=np.int64) for _ in range(6))
    for t in range(T):
        dd3 = d3[t] - l3 + r3; s3 = dd3 >> rk3; r3 = dd3 - (s3 << rk3); l3 = sat(l3 + s3, 24)
        dd5 = d5[t] - l5 + r5; s5 = dd5 >> rk5; r5 = dd5 - (s5 << rk5); l5 = sat(l5 + s5, 24)
        tot = sat(d0[t] + l3 + l5 + bb[t], 24)
        ddh = tot - lh + rh; sh = ddh >> khp; rh = ddh - (sh << khp); lh = sat(lh + sh, 24)
        out[t] = sat(tot - lh, 24)
    sat_l = int((np.abs(a1) >= 1 << 17).sum() + (np.abs(a2) >= 1 << 17).sum())
    return out, h2, sat_l


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[2:] or SESSIONS:
        gen = SUB / "rtl" / "gen" / s
        cfg = (gen / "neat_config.vh").read_text()
        ks = [int(re.search(rf"NEAT_K{i}\s+(\d+)", cfg).group(1)) for i in range(5)]
        qs = [int(re.search(rf"NEAT_Q{i}\s+(\d+)", cfg).group(1)) for i in range(4)]
        W1, W2 = roms(gen / "neat_weights.vh")
        Win, Wd, Wb = image(gen / "neat_weights.hex")
        aff = json.loads((gen / "affine.json").read_text())
        a = np.array([aff["x"][0], aff["y"][0]])
        b = np.array([aff["x"][1], aff["y"][1]])
        d = np.load(REPO / "data" / "prepared" / f"{s}.npz")
        res = {}
        for blk in ("val", "test"):
            o, h2, nsat = run(d["spikes"][d["ind_" + blk]] > 0, Win, W1, W2, Wd, Wb, ks, qs)
            res[blk], res[blk + "_h2"], res[blk + "_sat"] = o, h2.astype(np.int16), nsat
        lab = d["vel"][d["ind_test"]].astype(np.float64)
        pred = res["test"] * a + b
        r2 = np.mean([1 - ((pred[:, i] - lab[:, i]) ** 2).sum() / ((lab[:, i] - lab[:, i].mean()) ** 2).sum()
                      for i in range(2)])
        np.savez(out_dir / f"{TAG}_{s}.npz", val=res["val"], test=res["test"], val_h2=res["val_h2"],
                 test_h2=res["test_h2"], a=a, b=b, r2_test=r2)
        print(f"{TAG} {s}: nnz W1 {np.count_nonzero(W1)} W2 {np.count_nonzero(W2)}; layer sums at the 18-bit limit "
              f"{res['val_sat'] + res['test_sat']}; test R² {r2:.4f}", flush=True)


if __name__ == "__main__":
    main()
