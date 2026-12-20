#!/usr/bin/env python3
"""Lean GamAM, test 2: "recompute only what changed", on our 6 trained seeds of the chip's recipe (no new training).

The chip today recomputes layer 1 from all 100 filter values and layer 2 from all 96 layer-1 values in every bin.
A delta circuit keeps the layer sums between bins and adds only the changes: A1 += C1 (Fu(t) - Fu(t-1)). With a
dead-band th_f, a filter value is sent to layer 1 only when it moved by more than th_f since it was last sent (Fu holds
the last sent value); likewise th_h between layer 1 and layer 2. The read-out takes the changes of H2 (exact). In
integers A1 = C1 Fu + D1 exactly, so the circuit's outputs are golden() with F replaced by Fu (and H1 by H1u).
th = 0 is the exact delta circuit: the same outputs as today, only less work.
Per setting: test R² alone (each seed's own affine, not refitted: a slight underestimate), in the triad (equal thirds
with J.d'Arc's published network and each of the 20 re-trained spiking triples), and the work per bin: values sent
to layer 1, to layer 2 and to the read-out, and clock cycles. A first-order power estimate scales the dynamic power
of each block of the measured netlist (indy_20160622_01, 100 bins) by its work; leakage stays.
Writes research/lean/deadband.json. Usage: lean_deadband.py
"""
import json
import sys
from pathlib import Path

import numpy as np

M = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M / "src"))
sys.path.insert(0, str(M / "research"))
import gamam_hw as g          # noqa: E402
import hybrid_rate as hr      # noqa: E402

SEEDS = {0: M / "models/seeds/gamam_hw_seed0.json", 1: M / "models/seeds/gamam_hw_seed1.json",
         **{k: M / f"research/models/gamam_ref_s{k}.json" for k in (2, 3, 4, 5)}}
SETTINGS = [(0, 0), (1, 0), (2, 0), (4, 0), (8, 0), (2, 1), (4, 1), (4, 2), (8, 2)]     # (th_f, th_h)
# measured blocks of our netlist (µW before place and route, indy_20160622_01): (total, leakage)
BLOCKS = {"L1": (6.44, 0.07), "L2": (1.62, 0.03), "glue": (2.79, 0.14), "filters": (0.20, 0.08), "cfg": (0.01, 0.0)}
CYC_BASE, CYC_FIXED = 253, 253 - 100 - 96 - 48          # today: 100 + 96 + 48 values per bin + 9 fixed cycles


def deadband(V, th):
    """Hold each column's last sent value until the new value differs by more than th: (held values, sent mask)."""
    out, sent = np.empty_like(V), np.zeros(V.shape, dtype=bool)
    cur = np.zeros(V.shape[1], dtype=V.dtype)
    for t in range(len(V)):
        u = np.abs(V[t] - cur) > th
        cur = np.where(u, V[t], cur)
        out[t], sent[t] = cur, u
    return out, sent


def main():
    labs, xs = [], []
    for s in hr.SESSIONS:
        spikes, vel, blk = g.load(M.parent / "data" / "prepared" / f"{s}.npz")
        xs.append(spikes[blk["test"]])
        labs.append(vel[blk["test"]].astype(np.float64))
    jd = hr.preds("jdarc_1")
    snn = []
    for s in hr.SESSIONS:
        z = np.load(M / "research" / "snn_retrain" / f"test_{s}.npz")
        tri = [k for k, n in enumerate(z["sets"]) if str(n).count(",") == 2]
        snn.append((z["Y"].transpose(1, 0, 2) * z["a"][:, None, :] + z["b"][:, None, :])[tri])
    res = {st: {"alone": [], "triad": [], "w": []} for st in SETTINGS}
    for seed, path in SEEDS.items():
        model = g.load_model(path)
        sh = model["shared"]
        lim = g.limits(model["fmt"])
        C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "E1", "C2", "D2", "E2"))
        nz1, nz2 = (C1 != 0).sum(0), (C2 != 0).sum(0)          # non-zero weights fed by each input
        mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
        base = {}
        for i, s in enumerate(hr.SESSIONS):
            sp = model["sessions"][s]
            out, tr = g.golden(xs[i], sp, sh, model["fmt"], keep=True)
            base[s] = (tr["F"], np.asarray(sp["R"], dtype=np.int64), sp["affine"], out)
        for st in SETTINGS:
            th_f, th_h = st
            preds, w = [], {"f": 0, "h1": 0, "h2": 0, "ops1": 0, "ops2": 0, "ops1_now": 0, "ops2_now": 0, "bins": 0,
                            "events": 0}
            for i, s in enumerate(hr.SESSIONS):
                F, Rm, aff, out0 = base[s]
                Fu, sf = deadband(F, th_f)
                H1 = np.clip((mm(Fu, C1) + D1) >> E1, 0, lim["HMAX"])
                H1u, sh1 = deadband(H1, th_h)
                H2 = np.clip((mm(H1u, C2) + D2) >> E2, 0, lim["HMAX"])
                out = mm(H2, Rm)
                if st == (0, 0):
                    assert np.array_equal(out, out0), "the exact delta circuit must give today's outputs"
                sh2 = np.vstack([H2[:1] != 0, H2[1:] != H2[:-1]])
                preds.append(g.apply_affine(out, aff))
                w["f"] += sf.sum(); w["h1"] += sh1.sum(); w["h2"] += sh2.sum()
                w["ops1"] += (sf * nz1).sum(); w["ops2"] += (sh1 * nz2).sum()
                w["ops1_now"] += ((F != 0) * nz1).sum(); w["ops2_now"] += ((H1 != 0) * nz2).sum()
                w["bins"] += len(F); w["events"] += int(xs[i].sum())
            res[st]["alone"].append(float(np.mean([hr.r2(p, l) for p, l in zip(preds, labs)])))
            res[st]["triad"].append(float(np.mean(np.mean([hr.r2((preds[i] + jd[i] + snn[i]) / 3, labs[i])
                                                           for i in range(3)], 0))))
            res[st]["w"].append({k: v / w["bins"] for k, v in w.items() if k != "bins"})
        print(f"seed {seed} done", flush=True)
    rep = {}
    print("\n th_f th_h | R² alone (6 seeds) | triad (6 seeds x 20 triples) | sent per bin: L1  L2  RO | cycles | "
          "power before P&R (µW)")
    for st in SETTINGS:
        wm = {k: float(np.mean([w[k] for w in res[st]["w"]])) for k in res[st]["w"][0]}
        cyc_now = CYC_BASE + 2 * wm["events"]
        cyc = CYC_FIXED + wm["f"] + wm["h1"] + wm["h2"] + 2 * wm["events"]
        ratio = {"L1": wm["f"] / 100, "L2": wm["h1"] / 96, "glue": cyc / cyc_now, "filters": 1.0, "cfg": 1.0}
        p = sum(leak + (tot - leak) * ratio[b] for b, (tot, leak) in BLOCKS.items())
        rep[f"{st[0]},{st[1]}"] = {"alone": res[st]["alone"], "triad": res[st]["triad"], "work": wm, "cycles": cyc,
                                   "cycles_now": cyc_now, "power_before_pr_uW": p}
        print(f" {st[0]:4d} {st[1]:4d} | {np.mean(res[st]['alone']):.4f}             | "
              f"{np.mean(res[st]['triad']):.4f} (pass {np.mean(np.array(res[st]['triad']) >= hr.TARGET) * 100:3.0f} % of seeds) "
              f"| {wm['f']:5.1f} {wm['h1']:5.1f} {wm['h2']:5.1f} | {cyc:5.0f}  | {p:5.2f}  (after P&R ×1.3–1.9: "
              f"{1.3 * p:.1f}–{1.9 * p:.1f})")
    out = M / "research" / "lean"
    out.mkdir(exist_ok=True)
    (out / "deadband.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
