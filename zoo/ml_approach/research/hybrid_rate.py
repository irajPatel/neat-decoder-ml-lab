#!/usr/bin/env python3
"""How often does the three-member hybrid beat the record when every member's seed is a fresh draw?

The judges re-train every member on their own machine; PyTorch on our AMD machine gives other weights than theirs
(FAQ.md), so their run draws every member's seed anew. Members (test outputs and affine a, b):
  our GamAM-HW        members/ours_s<seed>_<session>.npz        (seeds trained with the chip's recipe)
  J.d'Arc GamAM-MLP   members/jdarc_s<seed>_<session>.npz       (re-trained here) and jdarc_1 (published, seed 2)
  MASIHA-type SNN     snn_retrain/test_<session>.npz            (every triple and pair of 6 re-trained members)
Hybrid: equal-weight mean of the calibrated predictions a * out + b; R² per session as NeuroBench, mean of 3 sessions.
Usage: hybrid_rate.py <our seeds> <J.d'Arc seeds | none>   e.g. hybrid_rate.py 0,1,2,3,4,5 0,1,3
Writes snn_retrain/hybrid_rate.json.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
RES = R / "ML_APPROACH" / "research"
SESSIONS = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]
TARGET = 0.772506


def preds(name):
    out = []
    for s in SESSIONS:
        z = np.load(RES / "members" / f"{name}_{s}.npz")
        out.append(z["test"] * z["a"] + z["b"])
    return out


def r2(pred, lab):
    """pred (..., T, 2): mean over the axes of 1 - SSE / SST, as r2_neurobench."""
    sse = ((pred - lab) ** 2).sum(-2)
    sst = ((lab - lab.mean(0)) ** 2).sum(0)
    return (1 - sse / sst).mean(-1)


def stats(v):
    v = np.asarray(v)
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
            "p10": float(np.percentile(v, 10)), "median": float(np.median(v)), "max": float(v.max()),
            "pass": float(np.mean(v >= TARGET))}


def main():
    ours_seeds = [int(x) for x in sys.argv[1].split(",")]
    jd_seeds = [] if sys.argv[2] == "none" else [int(x) for x in sys.argv[2].split(",")]
    labs = []
    for s in SESSIONS:
        d = np.load(R / "data" / "prepared" / f"{s}.npz")
        labs.append(d["vel"][d["ind_test"]].astype(np.float64))
    G = {f"ours_s{k}": preds(f"ours_s{k}") for k in ours_seeds}
    J_pub = preds("jdarc_1")
    J = {f"jdarc_s{k}": preds(f"jdarc_s{k}") for k in jd_seeds} or {"jdarc_1": J_pub}   # none: the published one
    sets, S = None, []
    for i, s in enumerate(SESSIONS):
        z = np.load(RES / "snn_retrain" / f"test_{s}.npz")
        names = [str(x) for x in z["sets"]]
        sets = names if sets is None else sets
        S.append(z["Y"].transpose(1, 0, 2) * z["a"][:, None, :] + z["b"][:, None, :])   # (sets, T, 2)
    tri = [k for k, n in enumerate(sets) if n.count(",") == 2]
    pair = [k for k, n in enumerate(sets) if n.count(",") == 1]
    rep = {"target": TARGET, "ours_seeds": ours_seeds, "jdarc_seeds": jd_seeds}

    # each member alone
    rep["alone"] = {
        "ours": {g: float(np.mean([r2(p, l) for p, l in zip(G[g], labs)])) for g in G},
        "jdarc": {j: float(np.mean([r2(p, l) for p, l in zip(J[j], labs)])) for j in J},
        "jdarc_1 (published)": float(np.mean([r2(p, l) for p, l in zip(J_pub, labs)])),
        "snn triples": stats(np.mean([r2(S[i][tri], labs[i]) for i in range(3)], 0)),
    }

    def grid(Gd, Jd, idx):
        """R² of every (GamAM, J.d'Arc, SNN set) hybrid: array (len Gd, len Jd, len idx)."""
        out = np.zeros((len(Gd), len(Jd), len(idx)))
        for a, g in enumerate(Gd.values()):
            for b, j in enumerate(Jd.values()):
                out[a, b] = np.mean([r2((g[i] + j[i] + S[i][idx]) / 3, labs[i]) for i in range(3)], 0)
        return out

    hy = grid(G, J, tri)                                       # fresh draws of all three members
    rep["trio, all re-trained"] = stats(hy)
    rep["trio, per GamAM seed"] = {g: stats(hy[a]) for a, g in enumerate(G)}
    rep["trio, per J.d'Arc seed"] = {j: stats(hy[:, b]) for b, j in enumerate(J)}
    hp = grid(G, {"jdarc_1": J_pub}, tri)
    rep["trio, J.d'Arc published"] = stats(hp)
    hpair = grid(G, J, pair)
    rep["trio with a 2-member SNN, all re-trained"] = stats(hpair)
    # which member's seed moves the score: spread of the mean over the other two members' seeds
    rep["spread of member means"] = {"GamAM": float(np.ptp(hy.mean((1, 2)))), "J.d'Arc": float(np.ptp(hy.mean((0, 2)))),
                                     "SNN": float(np.ptp(hy.mean((0, 1))))}
    # design option: two GamAM networks averaged inside the chip (each pair of our seeds)
    G2 = {f"{a}+{b}": [(p + q) / 2 for p, q in zip(G[a], G[b])] for a, b in itertools.combinations(G, 2)}
    rep["trio with 2 GamAMs averaged, all re-trained"] = stats(grid(G2, J, tri))

    (RES / "snn_retrain" / "hybrid_rate.json").write_text(json.dumps(rep, indent=1))
    f = lambda d: (f"mean {d['mean']:.4f}  std {d['std']:.4f}  min {d['min']:.4f}  p10 {d['p10']:.4f}  "
                   f"max {d['max']:.4f}  pass {d['pass'] * 100:.0f}% of {d['n']}")
    print("alone: ours " + " ".join(f"{k[5:]}={v:.4f}" for k, v in rep["alone"]["ours"].items()))
    print("alone: jdarc " + " ".join(f"{k[6:]}={v:.4f}" for k, v in rep["alone"]["jdarc"].items())
          + f"  published={rep['alone']['jdarc_1 (published)']:.4f}")
    print("alone: snn triples " + f(rep["alone"]["snn triples"]))
    for k in ("trio, all re-trained", "trio, J.d'Arc published", "trio with a 2-member SNN, all re-trained",
              "trio with 2 GamAMs averaged, all re-trained"):
        print(f"{k:45s} {f(rep[k])}")
    for k in ("trio, per GamAM seed", "trio, per J.d'Arc seed"):
        for m, d in rep[k].items():
            print(f"  {k[6:]:22s} {m:10s} {f(d)}")
    print("spread of member means: " + json.dumps({k: round(v, 4) for k, v in rep["spread of member means"].items()}))


if __name__ == "__main__":
    main()
