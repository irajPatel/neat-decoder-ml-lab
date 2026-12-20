"""Shared pieces of the out-of-the-box tests: data, R², the published members' test outputs, our GamAM's."""
import json, sys
from pathlib import Path
import numpy as np
RES = Path(__file__).resolve().parents[1]; ROOT = RES.parent; REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(RES))
import gamam_hw as g, hybrid_rate as hr
SESSIONS = hr.SESSIONS
def load(s):
    d = np.load(REPO / "data" / "prepared" / f"{s}.npz")
    x = (d["spikes"] > 0).astype(np.float32); y = d["vel"].astype(np.float64)
    b = {k: d["ind_" + k] for k in ("train", "val", "test")}; b["trval"] = np.concatenate([b["train"], b["val"]])
    return x, y, b
r2 = hr.r2
def members_test():
    """published J.d'Arc and masiha_1 test outputs (calibrated), our lean GamAM aug35_s0 test outputs (trval affine)"""
    jd, sn = hr.preds("jdarc_1"), hr.preds("masiha_1")
    f = Path(__file__).parent / "ours_aug35_s0_test.npz"
    if not f.exists():
        mm = lambda a, b: np.rint(a.astype(np.float64) @ b.T.astype(np.float64)).astype(np.int64)
        m = json.loads((RES / "models" / "gamam_aug35_s0.json").read_text()); sh, fmt = m["shared"], m["fmt"]; lim = g.limits(fmt)
        C1, D1, E1, C2, D2, E2 = (np.asarray(sh[k], dtype=np.int64) for k in ("C1", "D1", "E1", "C2", "D2", "E2"))
        def db(V, t):
            o, cur = np.empty_like(V), np.zeros(V.shape[1], V.dtype)
            for i in range(len(V)):
                u = np.abs(V[i] - cur) > t; cur[u] = V[i][u]; o[i] = cur
            return o
        def run(x, sp):
            _, tr = g.golden(x, sp, sh, fmt, keep=True)
            H1 = np.clip((mm(db(tr["F"], 2), C1) + D1) >> E1, 0, lim["HMAX"]); H2 = np.clip((mm(db(H1, 1), C2) + D2) >> E2, 0, lim["HMAX"])
            return mm(H2, np.asarray(sp["R"], dtype=np.int64))
        out = {}
        for s in SESSIONS:
            x, y, b = load(s); x = x > 0; sp = m["sessions"][s]
            out[s] = g.apply_affine(run(x[b["test"]], sp), g.fit_affine(run(x[b["trval"]], sp), y[b["trval"]]))
        np.savez(f, **out)
    z = np.load(f); return jd, sn, [z[s] for s in SESSIONS]
def report(name, preds, log):
    """alone, and in mixes (equal averages) with the published members and our GamAM, on test"""
    jd, sn, ours = members_test(); labs = [load(s)[1][load(s)[2]["test"]] for s in SESSIONS]
    m = lambda f: np.mean([r2(f(i), labs[i]) for i in range(3)])
    lines = [f"{name}: alone {m(lambda i: preds[i]):.4f} ({' '.join(f'{r2(preds[i], labs[i]):.3f}' for i in range(3))})",
             f"   J.d'Arc + SNN {m(lambda i: (jd[i] + sn[i]) / 2):.4f} | + ours {m(lambda i: (jd[i] + sn[i] + ours[i]) / 3):.4f} | + new {m(lambda i: (jd[i] + sn[i] + preds[i]) / 3):.4f} | + ours + new {m(lambda i: (jd[i] + sn[i] + ours[i] + preds[i]) / 4):.4f} | new + SNN {m(lambda i: (sn[i] + preds[i]) / 2):.4f} | new + ours {m(lambda i: (ours[i] + preds[i]) / 2):.4f}"]
    print("\n".join(lines), flush=True)
    with open(Path(__file__).parent / log, "a") as f: f.write("\n".join(lines) + "\n")
