#!/usr/bin/env python3
"""Does a trained model still fit the hardware? Checks a model file against the contract of README.md, section 6.

Usage: check_contract.py [models/gamam_hw.json] [--data data/prepared] [--bins 3000]
  FAIL  the circuit cannot take this model: fix it before handing it over.
  WARN  the model may be fine, but the Verilog needs a change: talk to the hardware owner first.
  INFO  numbers worth knowing (register widths, zero weights, test R²).
Exit status 0 when there is no FAIL.
What it checks:
  1. the file's structure: the keys, the three sessions, the shape of every array (sizes are fixed in the circuit);
  2. the number formats: integers only, each array within its bit width, trunk weights in the allowed levels;
  3. that export_hw.py can pack the session image (428 words of 32 bits) and the shared constants;
  4. the register widths, recomputed from the weights by widths(), against the stored ones and the current circuit;
  5. golden() on the first test bins of each session: no value leaves its register width; the test R² on those bins.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import export_hw as ex  # noqa: E402
import gamam_hw as g  # noqa: E402

FMT_HW = {"p_bits": 6, "f_bits": 8, "trunk": "pot3", "h_bits": 8, "r_bits": 8}     # what the circuit is built for
WIDTHS_HW = {"acc": 9, "z": 17, "S": {"3": 20, "4": 21, "5": 22, "6": 23, "8": 25}, "F": 8, "A1": 16, "H": 8,
             "A2": 16, "out": 21}                                                    # the baseline model's widths
SHAPES_SESSION = {"Pq": (g.P, g.C), "beta": (g.P,), "R": (2, g.H2N)}
SHAPES_SHARED = {"SH": (g.K,), "C1": (g.H1N, g.K * g.P), "D1": (g.H1N,), "E1": (g.H1N,),
                 "C2": (g.H2N, g.H1N), "D2": (g.H2N,), "E2": (g.H2N,)}
fails, warns = [], []


def say(level, msg):
    (fails if level == "FAIL" else warns if level == "WARN" else []).append(msg)
    print(f"  {level:4s} {msg}")


def signed_range(bits):
    return -(1 << (bits - 1)), (1 << (bits - 1)) - 1


def check_array(name, a, shape, lo=None, hi=None, levels=None):
    a = np.asarray(a)
    if a.shape != shape:
        say("FAIL", f"{name}: shape {a.shape}, the circuit needs {shape}")
        return
    if not np.issubdtype(a.dtype, np.integer) and not np.all(np.mod(a, 1) == 0):
        say("FAIL", f"{name}: not all integers")
        return
    a = a.astype(np.int64)
    if lo is not None and (a.min() < lo or a.max() > hi):
        say("FAIL", f"{name}: values {a.min()} .. {a.max()}, allowed {lo} .. {hi}")
    if levels is not None and not np.isin(np.abs(a), levels).all():
        bad = sorted(set(np.abs(a).ravel().tolist()) - set(levels))[:5]
        say("FAIL", f"{name}: magnitudes {bad} are not in the allowed levels {list(levels)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", nargs="?", default=str(g.MODEL))
    ap.add_argument("--data", default=str(ROOT / "data" / "prepared"))
    ap.add_argument("--bins", type=int, default=3000)
    a = ap.parse_args()
    model = g.load_model(a.model)
    print(f"checking {a.model}")

    print("1. structure")
    for key in ("fmt", "shared", "sessions"):
        if key not in model:
            say("FAIL", f"key '{key}' missing")
    if fails:
        return finish()
    if set(model["sessions"]) != set(g.SESSIONS):
        say("FAIL", f"sessions {sorted(model['sessions'])}, expected {list(g.SESSIONS)}")
    fmt = model["fmt"]
    if fmt != FMT_HW:
        say("WARN", f"fmt {fmt} differs from the circuit's {FMT_HW}: the Verilog must be changed")

    print("2. number formats")
    pmin, pmax = signed_range(fmt["p_bits"])
    rmin, rmax = signed_range(fmt["r_bits"])
    lev = g.LEVELS[fmt["trunk"]]
    sh = model["shared"]
    for name, shape in SHAPES_SHARED.items():
        if name not in sh:
            say("FAIL", f"shared.{name} missing")
            continue
        kw = {"levels": lev} if name in ("C1", "C2") else {"lo": 0, "hi": 7} if name in ("E1", "E2") else \
             {"lo": 0, "hi": 24} if name == "SH" else {}
        check_array(f"shared.{name}", sh[name], shape, **kw)
    for s in g.SESSIONS:
        sp = model["sessions"].get(s, {})
        for name, shape in SHAPES_SESSION.items():
            if name not in sp:
                say("FAIL", f"{s}.{name} missing")
                continue
            kw = {"lo": pmin, "hi": pmax} if name == "Pq" else {"lo": rmin, "hi": rmax} if name == "R" else \
                 {"lo": -(1 << 31), "hi": (1 << 31) - 1}
            check_array(f"{s}.{name}", sp[name], shape, **kw)
        aff = sp.get("affine", {})
        if not all(k in aff and len(aff[k]) == 2 for k in "xy"):
            say("FAIL", f"{s}.affine must be {{'x': [a, b], 'y': [a, b]}} (floats, fitted on train + validation)")
    if fails:
        return finish()

    print("3. export (the files the circuit loads)")
    for s in g.SESSIONS:
        try:
            words, _ = ex.image(model["sessions"][s], fmt)
        except ValueError as e:
            say("FAIL", f"{s}: image does not pack: {e}")
            continue
        if len(words) != 428:
            say("WARN", f"{s}: image of {len(words)} words; the circuit loads 428")
    try:
        ex.config_vh(dict(model, widths=g.widths(model)))
        ex.weights_vh(dict(model, widths=g.widths(model)))
    except (ValueError, KeyError) as e:
        say("FAIL", f"shared constants do not pack: {e}")
    if not fails:
        print("  ok   images pack into 428 words; the shared constants pack")

    print("4. register widths")
    w = g.widths(model)
    if "widths" in model and model["widths"] != w:
        say("WARN", "stored 'widths' differ from widths(model): re-run training's export step (train_all sets them)")
    grew = [f"{k} {WIDTHS_HW[k]} -> {w[k]}" for k in ("acc", "z", "A1", "A2", "out") if w[k] > WIDTHS_HW[k]]
    grew += [f"S{k} {WIDTHS_HW['S'][k]} -> {w['S'][k]}" for k in w["S"] if w["S"][k] > WIDTHS_HW["S"].get(k, 0)]
    if grew:
        say("INFO", "wider registers than the current circuit (more flip-flops, handled by the generated "
                    "constants): " + ", ".join(grew))
    print(f"  INFO widths {w}")
    for name in ("C1", "C2"):
        print(f"  INFO {name}: {np.mean(np.asarray(sh[name]) == 0):.0%} of the weights are 0 (zeros save power)")

    print(f"5. golden() on the first {a.bins} test bins of each session")
    r2s = []
    for s in g.SESSIONS:
        sp = model["sessions"][s]
        spikes, vel, b = g.load(Path(a.data) / f"{s}.npz")
        x, y = spikes[b["test"]][:a.bins], vel[b["test"]][:a.bins]
        out, tr = g.golden(x, sp, sh, fmt, keep=True)
        for key, bits in (("acc", w["acc"]), ("z", w["z"]), ("H1", w["H"] + 1), ("H2", w["H"] + 1), ("F", w["F"])):
            lo, hi = signed_range(bits)
            v = tr[key]
            if v.min() < lo or v.max() > hi:
                say("FAIL", f"{s}: {key} reaches {v.min()} .. {v.max()}, beyond {bits} bits")
        lo, hi = signed_range(w["out"])
        if out.min() < lo or out.max() > hi:
            say("FAIL", f"{s}: out reaches {out.min()} .. {out.max()}, beyond {w['out']} bits")
        r2s.append(g.r2(g.apply_affine(out, sp["affine"]), y))
    print(f"  INFO test R² on these bins (not the score: run score_model.py --test): "
          + ", ".join(f"{v:.4f}" for v in r2s))
    return finish()


def finish():
    print("FAIL" if fails else ("PASS with warnings: talk to the hardware owner" if warns else "PASS: fits the circuit"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
