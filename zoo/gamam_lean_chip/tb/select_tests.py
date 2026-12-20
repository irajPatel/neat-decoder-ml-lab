#!/usr/bin/env python3
"""Picks a short test stream per session that exercises the circuit as much as the whole test block does.

Why: the RTL simulation takes about 0.13 s per bin, so the whole test blocks (292 305 bins) take about 10 hours.
golden() (pipeline/gamam_hw.py) gives every value of the circuit for the whole block in seconds. So we measure in
Python what each part of the block exercises, and simulate only the parts we need.

What "exercised" means here (the coverage items), counted on golden()'s values, from reset:
  - toggle coverage: every bit of every register of the model (acc, z, the 5 filters S, F, the layer sums A1, A2,
    H1, H2, out) is seen at 0 and at 1, in its register width (neat_config.vh). A wrong sign extension, a wrong
    shift or a wrong bit slice shows up as a bit that is wrong in some bin; a bit that never moves cannot show it;
  - every clamp is hit: F = -128 and 127, H1/H2 = 0 and 255 (per element);
  - the input: every channel as an event, every number of events in a bin that the block has (the busiest bin is
    the real-time worst case), and long runs of empty bins (the slow filters drifting to rest).
An item counts only if the whole test block hits it at least once (what the judges' run can hit).

Selection:
  1. the base: the first N0 bins of the test block (from reset; the power window is the first 5000);
  2. greedy: the part of the block (blocks of B bins) that hits the most still-missing items, with a lead-in of L
     bins before it so that the slow filters (k = 8: about 256 bins) are near their natural state; repeated;
  3. the chosen parts are joined into one stream; golden() is run again on exactly that stream, from reset, and the
     coverage is counted again (the lead-in makes the values close to, not equal to, those in the whole block).
The stream is valid input for the challenge's testbench, and golden() on the same bins is its exact reference.

Activity (a power hint before place and route): per bin, the clock cycles (the root clock tree runs in each),
and the clock-gate pulses of the trunk and the read-out (each opens only for a non-zero weight and a non-zero
input; about 0.5 pJ per pulse, TIPS.md). Compared between the selection and the power window.

Usage: select_tests.py <session> [--base 1000] [--block 250] [--lead 500] [--max-parts 12] [--out work/rg_select]
Writes <out>/<session>/select.hex (the stream), select_bins.npy (the bins of the test block, in order) and
report.json."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SUB = Path(__file__).resolve().parents[1]
REPO = SUB.parent
sys.path.insert(0, str(SUB / "pipeline"))
import gamam_hw as g  # noqa: E402

GAPS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
CYC_BASE = 253          # clock cycles of a bin without events (measured: 267.2 cycles at 7.09 events per bin)


def mm(a, b):
    return np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)


def values(x, sp, sh, model):
    """Every value of the circuit per bin (golden()), with its register width: {name: (array T x E, bits, signed)}."""
    fmt, w = model["fmt"], model["widths"]
    out, tr = g.golden(x, sp, sh, fmt, keep=True)
    T = len(x)
    C1, D1, C2, D2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "C2", "D2"))
    v = {"acc": (tr["acc"], w["acc"]), "z": (tr["z"], w["z"])}
    S = tr["S"].reshape(T, g.K, g.P)
    for ki, k in enumerate(g.KS):
        v[f"S{k}"] = (S[:, ki, :], w["S"][str(k)])
    v["F"] = (tr["F"], w["F"])
    v["Fu"] = (tr["Fu"], w["F"])
    v["A1"] = (mm(tr["Fu"], C1) + D1, w["A1"])                # LEAN: the sums of the held values
    v["H1"] = (tr["H1"], w["H"])
    v["H1u"] = (tr["H1u"], w["H"])
    v["A2"] = (mm(tr["H1u"], C2) + D2, w["A2"])
    v["H2"] = (tr["H2"], w["H"])
    v["out"] = (out, w["out"])
    return v, out


def block_any(cond, B):
    """cond (T, E) bool -> (nb, E): does the item hit inside each block of B bins. The last block is padded with
    its last row, which adds no new value."""
    T = len(cond)
    nb = -(-T // B)
    if nb * B > T:
        cond = np.concatenate([cond, np.repeat(cond[-1:], nb * B - T, axis=0)])
    return cond.reshape(nb, B, -1).any(1)


def coverage(x, v, B):
    """Every coverage item: names (list) and hits per block (nb, n_items) bool."""
    names, cols = [], []

    def add(prefix, cond):
        cond = np.asarray(cond, dtype=bool)
        if cond.ndim == 1:
            cond = cond[:, None]
        cols.append(block_any(cond, B))
        names.extend(f"{prefix}[{e}]" if cond.shape[1] > 1 else prefix for e in range(cond.shape[1]))

    for name, (a, bits) in v.items():
        for b in range(bits):
            one = ((a >> b) & 1).astype(bool)          # two's complement bit b (arithmetic shift of int64)
            add(f"{name}.bit{b}=1", one)
            add(f"{name}.bit{b}=0", ~one)
    add("F=-128", v["F"][0] == -128)
    add("F=127", v["F"][0] == 127)
    for h in ("H1", "H2"):
        add(f"{h}=0", v[h][0] == 0)
        add(f"{h}=255", v[h][0] == 255)
    add("event ch", x)
    n_ev = x.sum(1)
    for k in range(int(n_ev.max()) + 1):
        add(f"events per bin = {k}", n_ev == k)
    run = np.zeros(len(x), dtype=np.int64)              # length of the run of empty bins that ends at bin t
    for t in range(len(x)):
        run[t] = (run[t - 1] + 1 if t else 1) if n_ev[t] == 0 else 0
    for L in GAPS:
        add(f"empty run >= {L} bins", run >= L)
    return names, np.concatenate(cols, axis=1)


def activity(x, v, sp, sh):
    """Per bin: clock cycles, and clock-gate pulses of layer 1, layer 2 and the read-out (skip-zero)."""
    C1, C2 = (np.asarray(sh[k], dtype=np.int64) != 0 for k in ("C1", "C2"))
    R = np.asarray(sp["R"], dtype=np.int64) != 0
    F, H1, H2 = (v[k][0] != 0 for k in ("F", "H1", "H2"))
    l1 = mm(F, C1).sum(1)
    l2 = mm(H1, C2).sum(1)
    ro = mm(H2, R).sum(1)
    return {"events": x.sum(1), "cycles": CYC_BASE + 2 * x.sum(1), "pulses_l1": l1, "pulses_l2": l2, "pulses_ro": ro}


def summary(act):
    return {k: round(float(np.mean(a)), 1) for k, a in act.items()}


def group_of(name):
    return name.split(".")[0].split("[")[0].split("=")[0].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("session")
    ap.add_argument("--base", type=int, default=1000, help="first bins of the test block, from reset (default 1000)")
    ap.add_argument("--block", type=int, default=250, help="size of a candidate part, bins (default 250)")
    ap.add_argument("--lead", type=int, default=500, help="lead-in before each part, bins (default 500)")
    ap.add_argument("--max-parts", type=int, default=12)
    ap.add_argument("--data", default=str(REPO / "data" / "prepared"))
    ap.add_argument("--out", default=str(REPO / "work" / "rg_select"))
    a = ap.parse_args()
    t0 = time.time()
    model = g.load_model()
    sp, sh = model["sessions"][a.session], model["shared"]
    spikes, _, blocks = g.load(Path(a.data) / f"{a.session}.npz")
    test = blocks["test"]
    x = spikes[test]
    T, B = len(x), a.block

    # 1. the whole block, from reset: what can be hit at all, and where
    v, _ = values(x, sp, sh, model)
    names, hits = coverage(x, v, B)
    act_full = activity(x, v, sp, sh)
    possible = hits.any(0)
    n_pos = int(possible.sum())
    print(f"{a.session}: {T} test bins, {len(names)} coverage items, {n_pos} hit somewhere in the block "
          f"({time.time() - t0:.0f} s)")

    def cov_of_prefix(n):
        return hits[:-(-n // B)].any(0) & possible

    prefixes = {}
    for n in (200, 500, 1000, 2000, 5000, T):
        c = cov_of_prefix(min(n, T))
        prefixes[n] = int(c.sum())
        print(f"  first {min(n, T):6d} bins from reset: {c.sum():6d} of {n_pos} items ({100 * c.sum() / n_pos:5.1f} %)")

    # 2. greedy parts after the base
    nb0 = -(-a.base // B)
    covered = cov_of_prefix(a.base).copy()
    first_part = -(-(a.base + a.lead) // B)               # a part's lead-in must start after the base
    busiest = int(np.argmax(x.sum(1)))                    # the real-time worst case: always simulated
    parts, gains = [], []
    if busiest >= a.base:
        b = max(busiest // B, first_part)
        gains.append(int((hits[b] & ~covered).sum()))
        parts.append(b)
        covered |= hits[b]
    for _ in range(a.max_parts):
        gain = (hits[first_part:] & ~covered).sum(1)
        if gain.max() == 0:
            break
        b = first_part + int(np.argmax(gain))
        gains.append(int(gain.max()))
        parts.append(b)
        covered |= hits[b]
    print(f"  base {a.base} bins: {int(cov_of_prefix(a.base).sum())} items; each part adds "
          f"(planned, busiest bin {busiest} first): {gains}")
    parts.sort()

    # 3. the joined stream and its real coverage, from reset
    idx = [np.arange(0, min(a.base, T))]
    for b in parts:
        idx.append(np.arange(max(b * B - a.lead, 0), min((b + 1) * B, T)))
    sel = np.concatenate(idx)                             # in this order; a bin may appear twice, that is fine
    xs = x[sel]
    vs, _ = values(xs, sp, sh, model)
    names_s, hits_s = coverage(xs, vs, B)
    got = {}
    for n, h in zip(names_s, hits_s.any(0)):
        got[n] = bool(h)
    real = np.array([got.get(n, False) for n in names]) & possible
    missing = [n for n, p, r in zip(names, possible, real) if p and not r]
    by_group = {}
    for n in missing:
        by_group[group_of(n)] = by_group.get(group_of(n), 0) + 1

    act_sel = activity(xs, vs, sp, sh)
    act_pw = {k: a_[:5000] for k, a_ in act_full.items()}
    print(f"  selection: base {min(a.base, T)} bins + {len(parts)} parts of {B} bins (lead-in {a.lead}) = "
          f"{len(sel)} bins, about {len(sel) * 0.126 / 60:.1f} min of RTL simulation")
    print(f"    parts start at test bins {[b * B for b in parts]}")
    print(f"    coverage: {real.sum()} of {n_pos} items ({100 * real.sum() / n_pos:.2f} %); "
          f"whole block {T} bins ({T * 0.126 / 3600:.1f} h)")
    if missing:
        print(f"    still missing, by group: {by_group}")
    print(f"  activity per bin (mean): power window {summary(act_pw)}")
    print(f"                           selection    {summary(act_sel)}")
    print(f"                           whole block  {summary(act_full)}")

    od = Path(a.out) / a.session
    od.mkdir(parents=True, exist_ok=True)
    lines = []
    for t in range(len(xs)):
        lines += [f"{c:02x}" for c in np.flatnonzero(xs[t])]
        lines.append("ff")
    (od / "select.hex").write_text("\n".join(lines) + "\n")
    np.save(od / "select_bins.npy", sel)
    rep = {"session": a.session, "test_bins": T, "items": len(names), "possible": n_pos,
           "prefix_coverage": prefixes, "base": a.base, "block": B, "lead": a.lead,
           "parts_start": [b * B for b in parts], "busiest_bin": busiest, "selected_bins": int(len(sel)), "covered": int(real.sum()),
           "missing_by_group": by_group, "missing": missing[:200],
           "activity": {"power_window": summary(act_pw), "selection": summary(act_sel), "whole": summary(act_full)},
           "max_events_per_bin": {"whole": int(x.sum(1).max()), "selection": int(xs.sum(1).max())},
           "seconds": round(time.time() - t0, 1)}
    (od / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"  wrote {od}/select.hex, select_bins.npy, report.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
