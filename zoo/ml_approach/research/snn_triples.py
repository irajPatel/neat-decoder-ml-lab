#!/usr/bin/env python3
"""Retrained MASIHA-type SNN members (one seed each): score every set of 1, 2 or 3 members, alone and in hybrids.

The masiha_1 pipeline (export.py, Apache-2.0) joins a set of members into one network with a block-diagonal Wr, so
the set's hidden spikes are its members' own columns of one joint run of all members.
  hidden <session> <seeds>   the exact integer hidden layer (snn_m2.M2.hidden_step) of all members, from reset, over
                             train+val, a silent input (5000 bins) and test; and the sums of the read-out fit
                             (fit_readout of snn_m2: the 3 integrators' features after the high-pass) for all members
                             at once. Writes snn_retrain/hidden_<session>.npz.
  score <seeds>              every set fitted as export.py does it (ridge from those sums, shared output shifts,
                             12-bit W2, exact integer read-out, affine a, b by least squares on train+val), scored on
                             test, then in hybrids: the equal-weight mean of calibrated predictions (a * out + b) with
                             our GamAM and J.d'Arc's network. The vectorised read-out is exact while no integrator can
                             saturate inside a bin: checked per bin (|o after leak| + sum |W2| of the bin's spikes).
                             Writes snn_retrain/score.json and snn_retrain/test_<session>.npz.
  check <set seeds> <dir>    compares the set with a real export.py run (<dir>/<session>/model.npz): W2, shifts,
                             a, b and the test outputs of snn_m2.M2.run, bit for bit.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "submissions" / "masiha_1" / "pipeline"))
from snn_m2 import M2, feature_blocks, output_shifts, quantise_readout, r2_neurobench  # noqa: E402

SESSIONS = ["indy_20160622_01", "indy_20160630_01", "indy_20170131_02"]
DATA = R / "data" / "prepared"
W = R / "ML_APPROACH" / "research" / "snn_retrain"
MEMBERS = R / "ML_APPROACH" / "research" / "members"
K2, LAM, HP, VB, WB, NULL_BINS, NULL_W = [4, 6, 8], 0.3, 11, 14, 12, 5000, 10.0   # masiha_1 run_pipeline.sh
HM = 96                                                                           # neurons per member
TARGET = 0.772506                                                                 # record 0.762506 + 0.01


def joint(seeds):
    import torch
    from export import joint_network
    cks = [torch.load(W / "raw" / f"s{s}" / "model.pt", map_location="cpu", weights_only=True) for s in seeds]
    params = {k: torch.cat([c["params"][k] for c in cks], 0) for k in ("w1", "wr", "bias")}
    return joint_network(params, torch.cat([c["k1"] for c in cks], 0))


def raster(net, X):
    net.reset()
    out = np.zeros((len(X), net.H), dtype=bool)
    for t in range(len(X)):
        out[t] = net.hidden_step(np.flatnonzero(X[t]))
    return out


def hidden(s, seeds):
    W1, Wr, k1, Bs = joint(seeds)
    H = W1.shape[1]
    d = np.load(DATA / f"{s}.npz")
    tr, va, te = d["ind_train"], d["ind_val"], d["ind_test"]
    lo, hi = int(tr[0]), int(va[-1]) + 1
    net = M2(W1, Wr, Bs[SESSIONS.index(s)], np.zeros((len(K2), H, 2)), k1, K2, [0] * len(K2), 256, VB, 0, WB)
    X = d["spikes"] > 0
    r_tv = raster(net, X[lo:hi])
    r_null = raster(net, np.zeros((NULL_BINS, 96), dtype=bool))
    r_te = raster(net, X[te])
    lab = d["vel"][lo:hi].astype(np.float64)
    P = H * len(K2)
    S1, S2, SY, N1, N2 = np.zeros(P), np.zeros((P, P)), np.zeros((P, 2)), np.zeros(P), np.zeros((P, P))
    for b0, F in feature_blocks(r_tv, K2, block=8192, hp=HP):
        S1 += F.sum(0)
        S2 += F.T @ F
        SY += F.T @ lab[b0:b0 + len(F)]
    for _, F in feature_blocks(r_null, K2, block=8192, hp=HP):
        N1 += F.sum(0)
        N2 += F.T @ F
    np.savez(W / f"hidden_{s}.npz", seeds=np.array(seeds), H=H, n=len(lab), lab_sum=lab.sum(0),
             r_tv=np.packbits(r_tv, axis=1), r_te=np.packbits(r_te, axis=1), S1=S1, S2=S2, SY=SY, N1=N1, N2=N2)
    rate = [r_tv[:, m * HM:(m + 1) * HM].sum(1).mean() for m in range(H // HM)]
    print(f"{s}: {len(r_tv)} train+val bins, {len(r_te)} test bins; hidden spikes per bin per member "
          + " ".join(f"{x:.2f}" for x in rate), flush=True)


def fit_set(hs, m_idx):
    """export.py's read-out for the members m_idx: returns cols, s2, [W2 per session]."""
    H = int(hs[0]["H"])
    cols = np.concatenate([np.arange(m * HM, (m + 1) * HM) for m in m_idx])
    Ht = len(cols)
    idx = np.concatenate([r * H + cols for r in range(len(K2))])
    ws = []
    for h in hs:
        n = float(h["n"])
        ym = h["lab_sum"] / n
        s1 = h["S1"][idx] + NULL_W * h["N1"][idx]
        s2 = h["S2"][np.ix_(idx, idx)] + NULL_W * h["N2"][np.ix_(idx, idx)]
        sy = h["SY"][idx] + NULL_W * np.outer(h["N1"][idx], ym)
        wsum = n + NULL_W * NULL_BINS
        ysum = h["lab_sum"] + NULL_W * NULL_BINS * ym
        mu, yw = s1 / wsum, ysum / wsum
        G = s2 - wsum * np.outer(mu, mu)
        b = sy - wsum * np.outer(mu, yw)
        var = np.clip(np.diag(G) / wsum, 1e-18, None)
        Wf = np.linalg.solve(G + LAM * n * np.diag(var), b)
        ws.append(np.stack([Wf[r * Ht:(r + 1) * Ht] for r in range(len(K2))]))
    s2 = output_shifts(ws, K2)
    return cols, s2, [quantise_readout(w, s2, WB) for w in ws]


def readout_all(packed, H, fits, i):
    """The circuit's integer read-out of every set on one raster: outputs (T, sets, 2) and a per-set flag 'exact'."""
    nC = len(fits)
    Wst = np.zeros((H, nC * 6))
    for c, (cols, _, W2s) in enumerate(fits):
        for r in range(len(K2)):
            for ax in range(2):
                Wst[cols, c * 6 + r * 2 + ax] = W2s[i][r, :, ax]
    Wabs = np.abs(Wst)
    k2v = np.array(K2, dtype=np.int64).reshape(1, 3, 1)
    s2v = np.array([f[1] for f in fits], dtype=np.int64).reshape(nC, 3, 1)
    omax = 2 ** (WB + 3 + k2v) - 1
    o = np.zeros((nC, 3, 2), dtype=np.int64)
    lp = np.zeros((nC, 2), dtype=np.int64)
    T = len(packed)
    Y = np.zeros((T, nC, 2), dtype=np.int64)
    ok = np.ones(nC, dtype=bool)
    for b0 in range(0, T, 8192):
        r = np.unpackbits(packed[b0:b0 + 8192], axis=1, count=H).astype(np.float64)
        D = np.rint(r @ Wst).astype(np.int64).reshape(-1, nC, 3, 2)
        Pb = np.rint(r @ Wabs).astype(np.int64).reshape(-1, nC, 3, 2)
        for t in range(len(D)):
            ol = o - (o >> k2v)
            ok &= ((np.abs(ol) + Pb[t]) <= omax).all(axis=(1, 2))
            o = ol + D[t]
            y = (o >> s2v).sum(1)
            out = y - (lp >> HP)
            lp = lp + out
            Y[b0 + t] = out
    return Y, ok


def r2_sessions(preds, labs):
    return [r2_neurobench(p, l) for p, l in zip(preds, labs)]


def member_preds(name):
    out = []
    for s in SESSIONS:
        z = np.load(MEMBERS / f"{name}_{s}.npz")
        out.append(z["test"] * z["a"] + z["b"])
    return out


def score(seeds):
    hs = [dict(np.load(W / f"hidden_{s}.npz")) for s in SESSIONS]
    for h in hs:
        assert [int(x) for x in h["seeds"]] == seeds, "hidden_*.npz were made with other seeds"
    H = int(hs[0]["H"])
    sets = [c for k in (1, 2, 3) for c in itertools.combinations(range(len(seeds)), k)]
    fits = [fit_set(hs, c) for c in sets]
    labs, Yte, A, Bb = [], [], np.zeros((3, len(sets), 2)), np.zeros((3, len(sets), 2))
    exact = np.ones(len(sets), dtype=bool)
    for i, s in enumerate(SESSIONS):
        d = np.load(DATA / f"{s}.npz")
        tr, va = d["ind_train"], d["ind_val"]
        lab_tv = d["vel"][int(tr[0]):int(va[-1]) + 1].astype(np.float64)
        labs.append(d["vel"][d["ind_test"]].astype(np.float64))
        Ytv, ok1 = readout_all(hs[i]["r_tv"], H, fits, i)
        for c in range(len(sets)):
            for ax in range(2):
                M = np.stack([Ytv[:, c, ax].astype(np.float64), np.ones(len(Ytv))], 1)
                A[i, c, ax], Bb[i, c, ax] = np.round(np.linalg.lstsq(M, lab_tv[:, ax], rcond=None)[0], 12)
        del Ytv
        Y, ok2 = readout_all(hs[i]["r_te"], H, fits, i)
        Yte.append(Y)
        exact &= ok1 & ok2
        np.savez(W / f"test_{s}.npz", Y=Y, a=A[i], b=Bb[i], sets=np.array([",".join(str(seeds[m]) for m in c)
                                                                         for c in sets]))
        print(f"{s}: read-out of {len(sets)} sets done", flush=True)
    ours = {n: member_preds(n) for n in ("ours_s0", "ours_s1")}
    ours["ours2"] = [(p + q) / 2 for p, q in zip(ours["ours_s0"], ours["ours_s1"])]
    jd = member_preds("jdarc_1")
    ref = member_preds("masiha_1")

    def hyb(snn):
        res = {}
        for o, po in ours.items():
            res[f"{o}+snn"] = float(np.mean(r2_sessions([(a + b) / 2 for a, b in zip(po, snn)], labs)))
            res[f"{o}+jdarc+snn"] = float(np.mean(r2_sessions([(a + b + c) / 3 for a, b, c in zip(po, jd, snn)],
                                                              labs)))
        return res

    report = {"seeds": seeds, "target": TARGET, "reference_masiha_1": {
        "alone": float(np.mean(r2_sessions(ref, labs))), **hyb(ref)}, "sets": []}
    for c, cset in enumerate(sets):
        snn = [Yte[i][:, c, :] * A[i, c] + Bb[i, c] for i in range(3)]
        per = r2_sessions(snn, labs)
        report["sets"].append({"seeds": [seeds[m] for m in cset], "alone": float(np.mean(per)),
                               "alone_sessions": per, "s2": [int(x) for x in fits[c][1]], "exact": bool(exact[c]),
                               **hyb(snn)})
    (W / "score.json").write_text(json.dumps(report, indent=1))
    print("reference masiha_1 (published weights): " + json.dumps(report["reference_masiha_1"]))
    keys = ["alone", "ours_s0+jdarc+snn", "ours_s1+jdarc+snn", "ours2+jdarc+snn", "ours_s0+snn", "ours_s1+snn"]
    for k in (1, 2, 3):
        rows = [e for e in report["sets"] if len(e["seeds"]) == k]
        print(f"\n{k} member(s), {len(rows)} sets: mean / min / max, share >= target")
        for key in keys:
            v = np.array([e[key] for e in rows])
            print(f"  {key:20s} {v.mean():.4f} / {v.min():.4f} / {v.max():.4f}   {np.mean(v >= TARGET):.2f}")
    print("\nall sets exact (no saturation):", bool(exact.all()))
    for e in sorted(report["sets"], key=lambda e: -e["ours_s0+jdarc+snn"]):
        if len(e["seeds"]) == 3:
            print(f"  seeds {e['seeds']}: alone {e['alone']:.4f}  s0 trio {e['ours_s0+jdarc+snn']:.4f}  "
                  f"s1 trio {e['ours_s1+jdarc+snn']:.4f}  ours2 trio {e['ours2+jdarc+snn']:.4f}")


def check(set_seeds, exp_dir):
    sc = np.load(W / f"test_{SESSIONS[0]}.npz")
    names = list(sc["sets"])
    c = names.index(",".join(str(s) for s in set_seeds))
    for s in SESSIONS:
        z = np.load(W / f"test_{s}.npz")
        m = np.load(Path(exp_dir) / s / "model.npz")
        net = M2(m["W1"], m["Wr"], m["B"], m["W2"], m["k1"], m["k2"], m["s2"], 256, int(m["v_bits"]), int(m["hp"]),
                 int(m["w_bits"]))
        d = np.load(DATA / f"{s}.npz")
        Y, _ = net.run(d["spikes"][d["ind_test"]] > 0)
        same = np.array_equal(Y, z["Y"][:, c, :])
        print(f"{s}: test outputs identical {same} (max diff {np.abs(Y - z['Y'][:, c, :]).max()}); "
              f"a {m['a']} vs {z['a'][c]}; b {m['b']} vs {z['b'][c]}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "hidden":
        hidden(sys.argv[2], [int(x) for x in sys.argv[3].split(",")])
    elif cmd == "score":
        score([int(x) for x in sys.argv[2].split(",")])
    elif cmd == "check":
        check([int(x) for x in sys.argv[2].split(",")], sys.argv[3])
    else:
        sys.exit(__doc__)
