#!/usr/bin/env python3
"""The one test-block check, for models trained on train + validation: the spiking ensembles of the given runs
(runs/<tag>/test_pred.npz from pred_test.py), alone, 50/50 with our GamAM (the weight chosen on validation), and in
the three-kind team with J.d'Arc's published network (equal thirds). Reference: Hyper Grey 3, 0.77731 (whole chip).
Usage: mix_test.py <tag> [<tag> ...]"""
import sys
from pathlib import Path
import numpy as np
F = Path(__file__).resolve().parent; R = F.parent
sys.path.insert(0, str(R / "ML_APPROACH" / "research" / "ootb"))
from common import members_test, load, r2, SESSIONS
jd, sn1, ours = members_test(); labs = [load(s)[1][load(s)[2]["test"]] for s in SESSIONS]
m = lambda pr: np.mean([r2(pr[i], labs[i]) for i in range(3)])
per = lambda pr: " ".join(f"{r2(pr[i], labs[i]):.3f}" for i in range(3))
print(f"references: our GamAM alone {m(ours):.4f} | J.d'Arc {m(jd):.4f} | J.d'Arc + masiha_1 + ours {m([(jd[i] + sn1[i] + ours[i]) / 3 for i in range(3)]):.4f} | Hyper Grey 3 chip 0.7773")
for t in sys.argv[1:]:
    sp = [np.load(F / "runs" / t / "test_pred.npz")[f"s{i}"] for i in range(3)]
    mix = [(sp[i] + ours[i]) / 2 for i in range(3)]; team = [(sp[i] + ours[i] + jd[i]) / 3 for i in range(3)]
    print(f"{t}: spiking alone {m(sp):.4f} ({per(sp)}) | + ours 50/50 {m(mix):.4f} ({per(mix)}) | + ours + J.d'Arc {m(team):.4f} ({per(team)})")
