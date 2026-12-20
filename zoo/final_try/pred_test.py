#!/usr/bin/env python3
"""Predictions of a trained spiking run (runs/<tag>/model.pt, float network, members averaged) on the TEST block, the
same way snn_train.py scores the validation block (chunks of 4096 bins after 256 bins of input before them).
Writes runs/<tag>/test_pred.npz. Used once, at the end, on models trained on train + validation.
Usage: pred_test.py <tag> [<tag> ...]"""
import json, sys
from pathlib import Path
import numpy as np, torch
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(F / "pipeline"))
import snn_train as st
from snn_m2 import r2_neurobench
torch.set_num_threads(1)
for tag in sys.argv[1:]:
    res = json.loads((F / "runs" / tag / "result.json").read_text()); args = res["args"]
    argv = ["--data", str(R / "data" / "prepared"), "--out", str(F / "runs" / tag)]
    for k, v in args.items():
        if k in ("data",) or v is None or v is False or v == "": continue
        argv += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    sys.argv = ["snn_train.py"] + argv; a = st.parse()
    T = st.Trainer(a); z = torch.load(F / "runs" / tag / "model.pt", map_location="cpu")
    P = {n: p.to(st.DEV) for n, p in z["params"].items()}
    out, rs = {}, []
    for i, s in enumerate(st.SESSIONS):
        d = np.load(R / "data" / "prepared" / f"{s}.npz"); X = torch.from_numpy(d["spikes"].astype(np.float32))
        import os; te = d["ind_" + os.environ.get("BLOCK", "test")]; lo, hi = int(te[0]), int(te[-1]) + 1; chunk, warm = 4096, 256
        full = np.zeros((T.K, hi - lo, 2)); starts = list(range(lo, hi, chunk))
        for c0 in range(0, len(starts), 16):
            stt = starts[c0:c0 + 16]
            idx = torch.arange(-warm, chunk)[None, :] + torch.tensor(stt)[:, None]
            valid = (idx >= lo - warm) & (idx < hi); idx = idx.clamp(0, X.shape[0] - 1)
            x = (X[idx] * valid[..., None])[None].expand(T.K, -1, -1, -1)
            with torch.no_grad():
                pred = T.forward(P, x, torch.full((len(stt),), i, dtype=torch.long), False)[0][:, :, warm:].numpy().astype(np.float64)
            for c, s0 in enumerate(stt):
                n = min(chunk, hi - s0); full[:, s0 - lo:s0 - lo + n] = pred[:, c, :n]
        mu, sd = z["norm"][i]["mu"].numpy(), z["norm"][i]["sd"].numpy()
        ens = full.mean(0) * sd + mu; out[f"s{i}"] = ens
        rs.append(r2_neurobench(ens, d["vel"][lo:hi].astype(np.float64)))
    if os.environ.get("BLOCK", "test") == "test": np.savez(F / "runs" / tag / "test_pred.npz", **out)
    print(f"{tag}: {os.environ.get('BLOCK', 'test').upper()} spiking alone {np.mean(rs):.4f} (" + " ".join(f"{v:.3f}" for v in rs) + ")", flush=True)
