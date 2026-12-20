#!/usr/bin/env python3
"""Step 3 options: a short Python-only test (IrajPatel, 2026-12-09, after step 2 of the RTL plan).

The question: about 80 of the 100 features change every bin (12_rtl_step2.md, section 5), so a layer 1 that
processes only changes saves little. Would a dead band on the features, or coarser features, cut the changes, and
what would that cost in accuracy?

Variants of golden() (ravi_gamam/pipeline/gamam_hw.py), applied to the features F before layer 1:
  base        F as trained.
  band w      dead band: layer 1 sees G, which follows F only when |F - G| > w (w = 1: changes of +-1 are ignored).
              G starts at 0 after reset. In the circuit: one 8-bit register per feature (800 flip-flops) and a
              compare.
  coarse b    F rounded down to a multiple of 2^b; in the circuit, S >>> (SH + b): b bits fewer per feature. D1 gets
              + C1 . (2^b - 1)/2, so that rounding down does not shift layer 1 on average (a constant: free).
No retraining: the trained weights stay. Per variant only the read-out constants (a, b) are refitted on train +
validation, as the pipeline's finish() does. The test R² is therefore honest, and a loss is an upper bound: training
with the variant could win part of it back.
Work = the non-zero weights a layer touches per bin, one shift-and-add each, over the power window (the first 5000
test bins). A full layer touches all of them; a layer that processes only changes ("delta") touches those of its
changed inputs; a full layer that skips inputs equal to 0 ("skip-0") touches those of its non-zero inputs (after a
ReLU most inputs are 0). Designs compared: all layers full; option 1 = layer 1 full, layer 2 and read-out delta;
option 1 with skip-0 instead of delta; all delta; layer 1 delta with layer 2 and read-out skip-0.
Writes results/hw/step3_options.json (ML_APPROACH/results). Usage: step3_options.py [--data data/prepared]. About 1.5 minutes."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                      # ML_APPROACH
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gamam_hw as g  # noqa: E402

VARIANTS = [("base", 0), ("band", 1), ("band", 2), ("coarse", 1), ("coarse", 2)]
WINDOW = 5000


def mm(a, b):            # exact, as in golden(): every product and sum is an integer far below 2^53
    return np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)


def run(x, sp, sh, fmt, variant, n_keep=0, chunk=16384):
    """golden() with the variant applied to F: the outputs (T, 2), and F, H1, H2 of the first n_keep bins."""
    kind, w = variant
    lim = g.limits(fmt)
    Pq, beta, R = (np.asarray(sp[k], dtype=np.int64) for k in ("Pq", "beta", "R"))
    SH, C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("SH", "C1", "D1", "E1", "C2", "D2", "E2"))
    if kind == "coarse":
        D1 = D1 + np.rint(C1.sum(1) * (2 ** w - 1) / 2).astype(np.int64)
    ks = np.array(g.KS, dtype=np.int64)[:, None]
    S = np.zeros((g.K, g.P), dtype=np.int64)
    G = np.zeros(g.K * g.P, dtype=np.int64)                 # the dead band's held features
    out, kept = np.empty((len(x), 2), dtype=np.int64), {"F": [], "H1": [], "H2": []}
    for i0 in range(0, len(x), chunk):
        acc = mm(np.asarray(x[i0:i0 + chunk]), Pq)
        z = (acc << g.FZ) - beta
        Sall = np.empty((len(acc), g.K, g.P), dtype=np.int64)
        for t in range(len(acc)):
            S = S - (S >> ks) + z[t]
            Sall[t] = S
        F = np.clip(Sall >> SH[:, None], lim["FMIN"], lim["FMAX"]).reshape(len(acc), g.K * g.P)
        if kind == "coarse":
            F = F - F % (2 ** w)                            # numpy's % is >= 0 here: rounds down, also below 0
        elif kind == "band":
            for t in range(len(F)):
                G = np.where(np.abs(F[t] - G) > w, F[t], G)
                F[t] = G
        H1 = np.clip((mm(F, C1) + D1) >> E1, 0, lim["HMAX"])
        H2 = np.clip((mm(H1, C2) + D2) >> E2, 0, lim["HMAX"])
        out[i0:i0 + len(acc)] = mm(H2, R)
        if i0 < n_keep:
            for k, v in (("F", F), ("H1", H1), ("H2", H2)):
                kept[k].append(v[:n_keep - i0])
    return out, ({k: np.concatenate(v) for k, v in kept.items()} if n_keep else None)


def work(tr, sh):
    """Changes per bin and the work of each layer, full and delta, over the kept bins."""
    C1, C2 = np.asarray(sh["C1"]), np.asarray(sh["C2"])
    nz1, nz2 = (C1 != 0).sum(0), (C2 != 0).sum(0)
    cF, cH1, cH2 = (np.diff(tr[k], axis=0) != 0 for k in ("F", "H1", "H2"))
    oF, oH1, oH2 = (tr[k][1:] != 0 for k in ("F", "H1", "H2"))          # the same bins as the changes
    w = {"F_changes": cF.sum(1).mean(), "H1_changes": cH1.sum(1).mean(), "H2_changes": cH2.sum(1).mean(),
         "F_nonzero": oF.sum(1).mean(), "H1_nonzero": oH1.sum(1).mean(), "H2_nonzero": oH2.sum(1).mean(),
         "L1_full": nz1.sum(), "L1_delta": (cF * nz1).sum(1).mean(), "L1_skip0": (oF * nz1).sum(1).mean(),
         "L2_full": nz2.sum(), "L2_delta": (cH1 * nz2).sum(1).mean(), "L2_skip0": (oH1 * nz2).sum(1).mean(),
         "RO_full": 2 * C2.shape[0], "RO_delta": 2 * cH2.sum(1).mean(), "RO_skip0": 2 * oH2.sum(1).mean()}
    w["all_full"] = w["L1_full"] + w["L2_full"] + w["RO_full"]
    w["option1"] = w["L1_full"] + w["L2_delta"] + w["RO_delta"]
    w["option1_skip0"] = w["L1_full"] + w["L2_skip0"] + w["RO_skip0"]
    w["all_delta"] = w["L1_delta"] + w["L2_delta"] + w["RO_delta"]
    w["delta1_skip0"] = w["L1_delta"] + w["L2_skip0"] + w["RO_skip0"]
    return {k: float(v) for k, v in w.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(REPO / "data" / "prepared"))
    a = ap.parse_args()
    t0 = time.time()
    model = g.load_model()
    sh, fmt = model["shared"], model["fmt"]
    res = {"variants": {}, "note": __doc__}
    data = {}
    for s in g.SESSIONS:
        spikes, vel, b = g.load(Path(a.data) / f"{s}.npz")
        trval = np.concatenate([b["train"], b["val"]])
        data[s] = (spikes[trval], vel[trval], spikes[b["test"]], vel[b["test"]])
    # the base variant must be golden() itself
    s0 = g.SESSIONS[2]
    same = np.array_equal(run(data[s0][2], model["sessions"][s0], sh, fmt, ("base", 0))[0],
                          g.golden(data[s0][2], model["sessions"][s0], sh, fmt))
    print(f"check: base variant = golden() on the test block of {s0}: {same}")
    if not same:
        return 1
    for v in VARIANTS:
        name = f"{v[0]} {v[1]}" if v[0] != "base" else "base"
        per = {}
        for s in g.SESSIONS:
            sp = model["sessions"][s]
            xf, yf, xt, yt = data[s]
            out_f, _ = run(xf, sp, sh, fmt, v)
            aff = g.fit_affine(out_f, yf)
            out_t, tr = run(xt, sp, sh, fmt, v, n_keep=WINDOW)
            per[s] = {"fit_r2": g.r2(g.apply_affine(out_f, aff), yf), "test_r2": g.r2(g.apply_affine(out_t, aff), yt),
                      **work(tr, sh)}
            if v[0] == "base":
                per[s]["test_r2_stored_affine"] = g.r2(g.apply_affine(out_t, sp["affine"]), yt)
        mean = {k: float(np.mean([per[s][k] for s in per])) for k in per[g.SESSIONS[0]]}
        res["variants"][name] = {"sessions": per, "mean": mean}
        print(f"{name:9s} test R² {mean['test_r2']:.4f} (" + ", ".join(f"{per[s]['test_r2']:.4f}" for s in per)
              + f")  changing: F {mean['F_changes']:5.1f}, H1 {mean['H1_changes']:4.1f}, H2 {mean['H2_changes']:4.1f}"
              f"  non-zero: H1 {mean['H1_nonzero']:4.1f}, H2 {mean['H2_nonzero']:4.1f}"
              f"  work: L1 delta {mean['L1_delta']:5.0f}, option 1 {mean['option1']:5.0f}"
              f" (skip-0 {mean['option1_skip0']:5.0f}), all delta {mean['all_delta']:5.0f},"
              f" L1 delta + skip-0 {mean['delta1_skip0']:5.0f}  ({time.time() - t0:.0f} s)", flush=True)
    b = res["variants"]["base"]["mean"]
    print(f"base with the stored read-out constants: test R² {b['test_r2_stored_affine']:.4f}"
          f" (all layers full: {b['all_full']:.0f} per bin; L1 {b['L1_full']:.0f}, skip-0 {b['L1_skip0']:.0f};"
          f" L2 {b['L2_full']:.0f}, delta {b['L2_delta']:.0f}, skip-0 {b['L2_skip0']:.0f};"
          f" read-out {b['RO_full']:.0f}, delta {b['RO_delta']:.1f}, skip-0 {b['RO_skip0']:.1f})")
    out = REPO / "results" / "hw" / "step3_options.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
