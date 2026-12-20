#!/usr/bin/env python3
"""Rebuild a published baseline-family spiking decoder (baseline, smallwave_1, masiha_1, ks2_1) from its generated
RTL files, run its own bit-exact integer model (pipeline/snn_m2.py of that submission) on the validation and test
blocks, and save the integer outputs. No training: these are the evaluated networks, trained by their teams on
train + val (their licence: Apache-2.0, see each submission's LICENSE).

Where the numbers are:
  rtl/gen/<s>/neat_weights.vh   W1 [96][H] and Wr (block-diagonal, groups of G) as ROM columns: in the simulation
                                branch of module neat_rom_col_j, `assign w[b] = |(l & MASK)`: row r has bit b of its
                                weight set when bit r of MASK is 1 (rows 0..95: W1[:, j]; row 96 + k: Wr[g*G + k, j])
  rtl/gen/<s>/neat_config.vh    G, K1 per neuron
  rtl/gen/<s>/affine.json       k2, s2, hp, v_bits (w_bits, frac), the affine a, b
  rtl/gen/<s>/neat_weights.hex  B, then W2 per integrator and axis
Check: the test R² of the rebuilt model must equal the team's official score.
Usage: snn_rebuild.py <submission dir> <out dir>"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")


def rom(vh, H, G):
    text = vh.read_text()
    W1 = np.zeros((96, H), dtype=np.int64)
    Wr = np.zeros((H, H), dtype=np.int64)
    mods = re.split(r"\nmodule neat_rom_col_(\d+) ", text)
    seen = 0
    for i in range(1, len(mods), 2):
        j, body = int(mods[i]), mods[i + 1]
        sim = body.split("`else", 1)[1] if "`else" in body else body
        col = {}
        for b, mask in re.findall(r"assign w\[(\d+)\] = \|\(l & \d+'h([0-9a-f]+)\)", sim):
            m = int(mask, 16)
            r = 0
            while m:
                if m & 1:
                    col[r] = col.get(r, 0) | (1 << int(b))
                m >>= 1
                r += 1
        g = j // G
        for r, v in col.items():
            v = v - 256 if v >= 128 else v
            if r < 96:
                W1[r, j] = v
            else:
                Wr[g * G + r - 96, j] = v
        seen += 1
    assert seen == H, f"{seen} ROM columns, expected {H}"
    return W1, Wr


def k1_of(cfg, H):
    expr = re.search(r"`define NEAT_K1\(j\) (.*)", cfg).group(1)
    pairs = [(int(t), int(v)) for t, v in re.findall(r"\(j\) < (\d+) \? (\d+)", expr)]
    last = int(re.findall(r": (\d+)\)*\s*$", expr)[0]) if pairs else int(expr.strip("() "))
    k1 = np.full(H, last, dtype=np.int64)
    for j in range(H):
        for t, v in pairs:
            if j < t:
                k1[j] = v
                break
    return k1


def image(hexfile, H, R, w_bits):
    words = {}
    for ln in hexfile.read_text().splitlines():
        if ln.startswith("@"):
            a, d = ln[1:].split()
            words[int(a, 16)] = int(d, 16)

    def bytes_at(first, n):
        out = []
        for w in range((n + 3) // 4):
            for k in range(4):
                out.append((words[first + w] >> (8 * k)) & 0xFF)
        v = np.array(out[:n], dtype=np.int64)
        return np.where(v >= 128, v - 256, v)

    B = bytes_at(0, H)
    W2 = np.zeros((R, H, 2), dtype=np.int64)
    for r in range(R):
        for i in range(2):
            n = 2 * r + i
            if w_bits == 8:
                W2[r, :, i] = bytes_at((n + 1) * (H // 4), H)
            else:                                   # two weights per word, at bits 0 and 16 (masiha_1)
                first = H // 4 + n * (H // 2)
                vals = []
                for w in range(H // 2):
                    for sh in (0, 16):
                        v = (words[first + w] >> sh) & ((1 << w_bits) - 1)
                        vals.append(v - (1 << w_bits) if v >> (w_bits - 1) else v)
                W2[r, :, i] = vals[:H]
    return B, W2


def main():
    sub, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(f"m2_{sub.name}", sub / "pipeline" / "snn_m2.py")
    m2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m2)
    sessions = sys.argv[3:] or SESSIONS
    for s in sessions:
        gen = sub / "rtl" / "gen" / s
        aff = json.loads((gen / "affine.json").read_text())
        cfg = (gen / "neat_config.vh").read_text()
        H = aff["H"] if "H" in aff else int(re.search(r"`define NEAT_H (\d+)", cfg).group(1))
        G = int(re.search(r"`define NEAT_GROUP (\d+)", cfg).group(1))
        R = len(aff["k2"])
        w_bits = int(aff.get("w_bits", 8))
        W1, Wr = rom(gen / "neat_weights.vh", H, G)
        B, W2 = image(gen / "neat_weights.hex", H, R, w_bits)
        kw = dict(k1=k1_of(cfg, H), k2=aff["k2"], s2=aff["s2"], theta=256, v_bits=aff["v_bits"], hp=aff["hp"])
        if "w_bits" in aff:
            kw["w_bits"] = w_bits
        if "frac" in aff:
            kw["frac"] = aff["frac"]
        model = m2.M2(W1, Wr, B, W2, **kw)
        d = np.load(REPO / "data" / "prepared" / f"{s}.npz")
        res = {}
        for blk in ("val", "test"):
            idx = d["ind_" + blk]
            Y, n = model.run(d["spikes"][idx] > 0)
            res[blk] = Y
            res[blk + "_spikes"] = n.mean()
        a = np.array([aff["affine"]["x"][0], aff["affine"]["y"][0]])
        b = np.array([aff["affine"]["x"][1], aff["affine"]["y"][1]])
        lab = d["vel"][d["ind_test"]].astype(np.float64)
        pred = res["test"] * a + b
        r2 = np.mean([1 - ((pred[:, i] - lab[:, i]) ** 2).sum() / ((lab[:, i] - lab[:, i].mean()) ** 2).sum()
                      for i in range(2)])
        np.savez(out / f"{sub.name}_{s}.npz", val=res["val"], test=res["test"], a=a, b=b, r2_test=r2,
                 spikes_val=res["val_spikes"], spikes_test=res["test_spikes"])
        print(f"{sub.name} {s}: H={H} G={G} R={R} nnz W1 {np.count_nonzero(W1)} Wr {np.count_nonzero(Wr)}; "
              f"test R² {r2:.4f}; hidden spikes per bin {res['test_spikes']:.1f}", flush=True)


if __name__ == "__main__":
    main()
