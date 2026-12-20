#!/usr/bin/env python3
# Modified by Hyper Grey from MASIHA's Apache-2.0 release for shared row decoding and bounds on membrane voltage.
"""Write the RTL files of one session from its integer model (the pipeline's generate step).

Usage: gen_rtl.py <model .npz written by export.py> <out dir> [--rom logic|cells]
The model file holds W1 int8 [96][H], Wr int8 [H][H] (shared by the sessions), B int8 [H], W2 int8 [R][H][2] (the
session's), k1 (per neuron, [H]), k2 and s2 (per read-out integrator, [R]), hp, v_bits, and the affine read-out a, b
per axis.
Written to <out dir>:
  neat_config.vh    macros of the architecture (identical for all sessions)
  neat_weights.vh   module neat_rom: the shared weights, one ROM column module per neuron (identical for all sessions);
                    with --rom cells, each column is built from sky130 drive-1 cells under NEAT_SYNTH
  neat_weights.hex  the session's configuration image: word a holds bias bytes 4a..4a+3 (a < H/4), then for every
                    read-out integrator the W2 bytes of x (H/4 words) and the W2 bytes of y (H/4 words)
  affine.json       the session's affine read-out, and a summary of the network
"""
import argparse
import json
from pathlib import Path

import numpy as np

from factor_rom import rom_cells
from membrane_bound import config_lines as membrane_config_lines

WIDTH = 120          # longest line of the generated Verilog
ROM_COMMENT = """\
// Each group selects its local row l (0..95 an input channel, 96 + k the recurrent row of its neuron k) with
// the one-hot codes ra = l / 16 and rb = l % 16. Each neuron has a ROM column module: its row lines (ra & rb,
// only for rows with a non-zero weight) ORed into the bits of its weight (two's complement)."""


def words(values):
    """Bytes packed into 32-bit words, the first byte in the low bits."""
    packed = 0
    for j, value in enumerate(values):
        packed |= (int(value) & 0xFF) << (8 * j)
    return [(packed >> (32 * w)) & 0xFFFFFFFF for w in range((len(values) + 3) // 4)]


def as_expr(values, var):
    """A constant expression of an index: the value of a list, written as runs of equal values."""
    runs, start = [], 0
    for j in range(1, len(values) + 1):
        if j == len(values) or values[j] != values[start]:
            runs.append((start, j, int(values[start])))
            start = j
    expr = str(runs[-1][2])
    for lo, hi, value in reversed(runs[:-1]):
        expr = f"(({var}) < {hi} ? {value} : {expr})"
    return expr


def wrap(atoms, indent):
    """The atoms joined by single spaces, in lines of at most WIDTH characters; the lines after the first start with
    `indent` spaces. An atom is never split."""
    lines = [atoms[0]]
    for atom in atoms[1:]:
        if len(lines[-1]) + 1 + len(atom) <= WIDTH:
            lines[-1] += " " + atom
        else:
            lines.append(" " * indent + atom)
    return lines


def group_size(Wr):
    """Neurons per group: the groups are the largest number of equal groups (a multiple of 4 neurons each) whose
    recurrent rows are zero outside the group (independently trained members side by side); one group when Wr is not
    block-diagonal."""
    H = len(Wr)

    def block_diagonal(size):
        return all(not Wr[np.r_[0:g * size, (g + 1) * size:H]][:, g * size:(g + 1) * size].any()
                   for g in range(H // size))
    for k in range(H // 4, 1, -1):
        if H % k == 0 and (H // k) % 4 == 0 and block_diagonal(H // k):
            return H // k
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the integer model of the session, models/<session>/model.npz")
    ap.add_argument("out_dir", type=Path, help="the session's folder rtl/gen/<session>")
    ap.add_argument("--rom", default="logic", choices=("logic", "cells"),
                    help="logic: OR planes, mapped by synthesis; cells: sky130 drive-1 cells under NEAT_SYNTH")
    a = ap.parse_args()
    m = np.load(a.model)
    W1, Wr = m["W1"].astype(np.int64), m["Wr"].astype(np.int64)
    B, W2 = m["B"].astype(np.int64), m["W2"].astype(np.int64)
    H = W1.shape[1]
    R = W2.shape[0]
    assert W1.shape == (96, H) and Wr.shape == (H, H) and B.shape == (H,) and W2.shape == (R, H, 2) and H % 4 == 0
    k1 = np.broadcast_to(np.asarray(m["k1"], dtype=np.int64), (H,))
    k2 = [int(x) for x in np.atleast_1d(m["k2"])]
    s2 = [int(x) for x in np.atleast_1d(m["s2"])]
    assert len(k2) == R and len(s2) == R and max(k2) <= 10
    w_bits = int(m["w_bits"])
    assert 2 <= w_bits <= 15 and np.abs(W2).max() < 2 ** (w_bits - 1)
    # the RTL adds the shifted integrators in w_bits + 16 bits (YB in rtl/neat_decoder.v): their range must fit
    assert sum(2 ** (w_bits + 3 + k - s) for k, s in zip(k2, s2)) <= 2 ** (w_bits + 15), "the integrators' sum overflows"
    v_bits, hp = int(m["v_bits"]), int(m["hp"])
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)

    G = group_size(Wr)
    NG = H // G
    n_rows = 96 + G                                       # local rows of a group: inputs, then its recurrent rows
    na = (n_rows + 15) // 16
    if a.rom == "cells":
        lines, nnz = rom_cells(W1, Wr, H, G, NG, n_rows, na)
    else:
        lines, nnz = rom_columns(W1, Wr, H, G, NG, n_rows, na)
    write_rest(a, m, out, lines, nnz, H, R, G, NG, n_rows, k1, k2, s2, v_bits, hp, B, W2, w_bits)


def rom_columns(W1, Wr, H, G, NG, n_rows, na):
    """The ROM as logic for synthesis to map: one column module per neuron that forms the row lines it needs from ra
    and rb and ORs them into the bits of its weight."""
    lines = [f"// GENERATED by pipeline/gen_rtl.py: the shared int8 weights, {NG} group(s) of {G} neurons.",
             *ROM_COMMENT.splitlines()]
    nnz = 0
    for j in range(H):
        g = j // G
        col = np.concatenate([W1[:, j], Wr[g * G:(g + 1) * G, j]]) & 0xFF
        used = np.flatnonzero(col)
        nnz += len(used)
        lines += ["(* keep_hierarchy *)",
                  f"module neat_rom_col_{j} (input wire [{na - 1}:0] ra, input wire [15:0] rb, output wire [7:0] w);"]
        if len(used):
            used_mask = 0
            for r in used:
                used_mask |= 1 << int(r)
            # l = {{16{ra[na-1]}} & rb, ..., {16{ra[0]}} & rb} & used_mask: the row lines, in lines of WIDTH
            head = f"  wire [{16 * na - 1}:0] l = {{"
            codes = [f"{{16{{ra[{q}]}}}} & rb" for q in reversed(range(na))]
            atoms = [c + "," for c in codes[:-1]] + [codes[-1] + "}", f"& {16 * na}'h{used_mask:0{4 * na}x};"]
            atoms[0] = head + atoms[0]
            lines += wrap(atoms, len(head))
        for b in range(8):
            mask = 0
            for r in used:
                if (col[r] >> b) & 1:
                    mask |= 1 << int(r)
            rhs = f"|(l & {16 * na}'h{mask:0{4 * na}x})" if mask else "1'b0"
            lines.append(f"  assign w[{b}] = {rhs};")
        lines.append("endmodule")
    lines += [f"module neat_rom (input wire [{NG * na - 1}:0] ra, input wire [{NG * 16 - 1}:0] rb, "
              f"output wire [{8 * H - 1}:0] w);"]
    lines += [f"  neat_rom_col_{j} u_col_{j} (.ra(ra[{(j // G) * na + na - 1}:{(j // G) * na}]), "
              f".rb(rb[{(j // G) * 16 + 15}:{(j // G) * 16}]), .w(w[{8 * j + 7}:{8 * j}]));" for j in range(H)]
    lines.append("endmodule")
    return lines, nnz


def write_rest(a, m, out, lines, nnz, H, R, G, NG, n_rows, k1, k2, s2, v_bits, hp, B, W2, w_bits):
    config = [f"// GENERATED by pipeline/gen_rtl.py: H={H}, membranes {v_bits} bits, threshold 256, {R} read-out "
              f"integrators with",
              f"// leak shifts {k2} and output shifts {s2}, output high-pass shift {hp}, {NG} group(s) of {G} neurons",
              f"`define NEAT_H {H}", f"`define NEAT_V_BITS {v_bits}", f"`define NEAT_R {R}",
              f"`define NEAT_HP {hp}", f"`define NEAT_GROUP {G}", f"`define NEAT_WB {w_bits}", f"`define NEAT_K1(j) {as_expr(list(k1), 'j')}",
              f"`define NEAT_K2(r) {as_expr(k2, 'r')}", f"`define NEAT_S2(r) {as_expr(s2, 'r')}"]
    active = np.any(m["W1"] != 0, axis=0) | np.any(m["Wr"] != 0, axis=0) | np.any(m["Wr"] != 0, axis=1)
    if np.any(B[~active]):
        raise ValueError("A disconnected neuron has a nonzero session bias")
    live = sum(int(flag) << i for i, flag in enumerate(active))
    config.append(f"`define NEAT_LIVE {H}'h{live:x}")
    config.extend(membrane_config_lines(m["W1"], m["Wr"], v_bits))
    (out / "neat_config.vh").write_text("\n".join(config) + "\n")
    (out / "neat_weights.vh").write_text("\n".join(lines) + "\n")

    # the image: the bias row in bytes (H/4 words), then for every integrator the W2 weights of x and those of y, two
    # weights per word (H/2 words each): weight 2a in bits 0..w_bits-1 of word a, weight 2a+1 in bits 16..16+w_bits-1
    image = ["// configuration image: @address data (32-bit words): bias row, then W2 of x and of y per integrator"]
    for w, word in enumerate(words(B)):
        image.append(f"@{w:04x} {word:08x}")
    mask = (1 << w_bits) - 1
    for n, values in enumerate([W2[r][:, i] for r in range(R) for i in range(2)]):
        for w in range(H // 2):
            word = (int(values[2 * w]) & mask) | ((int(values[2 * w + 1]) & mask) << 16)
            image.append(f"@{H // 4 + n * (H // 2) + w:04x} {word:08x}")
    (out / "neat_weights.hex").write_text("\n".join(image) + "\n")

    affine = {"x": [float(m["a"][0]), float(m["b"][0])], "y": [float(m["a"][1]), float(m["b"][1])]}
    with open(out / "affine.json", "w") as f:
        json.dump({"affine": affine, "H": H, "k2": k2, "s2": s2, "hp": hp, "v_bits": v_bits, "w_bits": w_bits,
                   "nonzero_weights": nnz,
                   "density": nnz / (n_rows * H)}, f, indent=1)
    print(f"wrote {out}: H={H}, {n_rows} rows, density {nnz / (n_rows * H):.3f}, {NG} group(s) of {G}, "
          f"image {len(image) - 1} words")


if __name__ == "__main__":
    main()
