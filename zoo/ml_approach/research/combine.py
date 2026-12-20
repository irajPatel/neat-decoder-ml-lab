#!/usr/bin/env python3
"""What does combining decoders give? Output-level ensembles of integer decoders, fitted on validation, scored on test.

For every session and axis: velocity ~ c0 + sum_m c_m * out_m (least squares on the VALIDATION block, the members'
raw integer outputs), then the NeuroBench R² on the TEST block; the score is the mean over axes and sessions.
Every member alone gets the same treatment (its affine refitted on val), so all rows are comparable.
On a chip this is a per-session weight per member and axis in the read-out (a few constants).
Members: members/<name>_<session>.npz (val, test outputs) from snn_rebuild.py, jdarc_rebuild.py, ours_outputs.py.
Usage: combine.py [members dir] [--json out.json]"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SESSIONS = ("indy_20160622_01", "indy_20160630_01", "indy_20170131_02")
OFFICIAL = {"baseline": 0.7259, "smallwave_1": 0.7309, "masiha_1": 0.7383, "ks2_1": 0.7372, "jdarc_1": 0.7447,
            "ours_s0": 0.7330, "ours_s1": 0.7205}


def r2(p, y):
    return float(np.mean([1 - ((p[:, i] - y[:, i]) ** 2).sum() / ((y[:, i] - y[:, i].mean()) ** 2).sum()
                          for i in range(2)]))


def main():
    mdir = Path(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else Path(__file__).parent / "members"
    names = sorted({p.name.rsplit("_indy", 1)[0] for p in mdir.glob("*_indy_*.npz")})
    names = [n for n in names if all((mdir / f"{n}_{s}.npz").exists() for s in SESSIONS)]
    D, Y = {}, {}
    for s in SESSIONS:
        d = np.load(REPO / "data" / "prepared" / f"{s}.npz")
        Y[s] = {b: d["vel"][d["ind_" + b]].astype(np.float64) for b in ("val", "test")}
        for n in names:
            m = np.load(mdir / f"{n}_{s}.npz")
            D[n, s] = {b: m[b].astype(np.float64) for b in ("val", "test")}

    def score(combo):
        per = []
        for s in SESSIONS:
            pred = np.zeros_like(Y[s]["test"])
            for ax in range(2):
                Xv = np.column_stack([D[n, s]["val"][:, ax] for n in combo] + [np.ones(len(Y[s]["val"]))])
                Xt = np.column_stack([D[n, s]["test"][:, ax] for n in combo] + [np.ones(len(Y[s]["test"]))])
                c = np.linalg.lstsq(Xv, Y[s]["val"][:, ax], rcond=None)[0]
                pred[:, ax] = Xt @ c
            per.append(r2(pred, Y[s]["test"]))
        return float(np.mean(per)), per

    rows = []
    for k in (1, 2, 3, 4):
        for combo in itertools.combinations(names, k):
            m, per = score(combo)
            rows.append({"members": list(combo), "r2": round(m, 4), "per_session": [round(v, 4) for v in per]})
    singles = {r["members"][0]: r["r2"] for r in rows if len(r["members"]) == 1}
    print("members alone (affine refitted on val) vs official:")
    for n in names:
        print(f"  {n:12s} {singles[n]:.4f}   official {OFFICIAL.get(n, float('nan')):.4f}")
    for k in (2, 3, 4):
        best = sorted((r for r in rows if len(r["members"]) == k), key=lambda r: -r["r2"])
        print(f"best combinations of {k}:")
        for r in best[:8]:
            print(f"  {r['r2']:.4f}  {r['per_session']}  {' + '.join(r['members'])}")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1) + "\n")
    focus = [r for r in rows if "ours_s0" in r["members"] and len(r["members"]) == 2]
    print("ours_s0 + one other:")
    for r in sorted(focus, key=lambda r: -r["r2"]):
        print(f"  {r['r2']:.4f}  {r['per_session']}  {' + '.join(r['members'])}")


if __name__ == "__main__":
    main()
