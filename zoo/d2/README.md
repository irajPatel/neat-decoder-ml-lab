# D2: our submitted design (lab copy)

**Make D2 more accurate, or cheaper in power, using only training changes.**

D2 is a neural decoder that runs as a tiny chip. It reads 96 electrodes in a monkey's motor cortex and predicts the
finger's velocity every 4 ms. It was IrajPatel's entry to the
[NEAT Open Hardware Challenge](https://github.com/neat-symposium/neat-open-hardware-challenge) (submission:
[github.com/irajPatel/neat-d2-irajpatel](https://github.com/irajPatel/neat-d2-irajpatel)).

This repository holds D2's training pipeline and the tools an ML person needs: clone it, get the data, train,
score, and send an improved model back to the chip flow. No chip tools are needed until the last step.

---

## 1. Background

### The challenge

| | |
|---|---|
| Task | finger velocity (x, y) from 96-electrode spike counts, one 4 ms bin at a time, causal (no future data) |
| Data | three recording sessions of one monkey (`indy_20160622_01`, `indy_20160630_01`, `indy_20170131_02`); each split in time into training, validation and test blocks |
| Score | R² (NeuroBench), averaged over the three sessions, on the hidden test block |
| Hard limits | at most **10 µW** and **300 000 cells** after layout, in the open sky130 process |
| Records | an accuracy record needs **+0.01** R²; a power record needs the same R² at **≤ 90 %** of the power |

The judges do not run our trained weights. They **re-run our training pipeline** on their own computer, build the
chip, and measure it. So the deliverable of an ML change is **pipeline code**, not a checkpoint.

### Why this is hardware-software co-design

The model has to *be* a circuit:

- integers only, no floating point, no multiplications in the neurons;
- weights fixed in the logic ("hardwired"), except a small per-session settings memory (1024 words);
- every addition costs power, so **zero weights and silent neurons save power**: the circuit skips them.

### What D2 is

D2 is Hyper Grey 3's three-bank decoder (the leading design, R² 0.7773 at about 3.15 µW before layout) trained
with sparse connections. Two parts run side by side and a joint read-out adds them:

```
96 electrodes ─┬─► spiking part: 3 groups × 80 integrate-and-fire neurons (14-bit, leak shifts 4/5/6)  ─┐
               │       75 % of input weights and 50 % of recurrent weights are zero (D2's change)       ├─► joint read-out ─► (vx, vy)
               └─► 2 filter networks: 96 → 20 → 5 leaky filters → 80 → 96 → 48                       ─┘
                       50 % of hidden weights are zero (D2's change)
```

| | Hyper Grey 3 (our training) | **D2** |
|---|---|---|
| Test R² | 0.77532 | **0.77168** (0.82694 / 0.69071 / 0.79740) |
| Power before layout | 3.151 µW | **2.755 µW (−12.6 %)** |
| Cells (synthesis) | — | about 174 000 |

D2 trades 0.0036 R² for 13 % less power. The current record (MASIHA 3) is 0.7625 at 5.20 µW (December 2026).

---

## 2. Repository layout

```
zoo/d2/
├── pipeline/                  D2's training pipeline (what the judges run); defaults = D2 exactly
│   ├── run_pipeline.sh        entry point: train <data> | generate <session> | all <data>
│   ├── snn_train.py           trains the 3 spiking groups (PyTorch, surrogate gradients)
│   ├── warm_grid8.py          refines them on the weight grid (multiples of 8), zeros kept
│   ├── fb_train.py            trains one filter network (run twice, seeds 2 and 17)
│   ├── fit.py, dual_refit.py  the joint integer read-out
│   ├── thin.py                optional neuron switch-off (PRUNE_WEAK)
│   ├── snn_m2.py              bit-exact integer model of the spiking part
│   ├── fbs_int.py             bit-exact integer model of the filter networks
│   └── hybrid_gen.py, gen_rtl.py, ...   write the chip's constants (rtl/gen/<session>/)
├── tools/
│   ├── make_trainonly.py      builds data/trainonly: validation and test hidden
│   ├── chip_score.py          exact chip R² of a models folder (val or test)
│   └── power_proxy.py         counts the spiking part's work per bin (a fast power guide)
├── scripts/
│   ├── fair_eval.sh           train on trainonly, score validation   ← the development loop
│   ├── final_test.sh          train on train+val, score test once    ← final candidates only
│   └── export_to_submission.sh  copy the pipeline into a submission folder and rebuild it
├── docs/
│   ├── MODEL_CONTRACT.md      what the chip can represent; which changes need circuit work
│   └── PREVIOUS_KNOWLEDGE.md  the full history: every model tried, with numbers
├── requirements.txt, LICENSE (Apache-2.0), NOTICE (credits)
└── data/, runs/               created locally, not in git
```

---

## 3. Getting started

### 3.1 Setup

Linux or WSL, Python 3.12, one CPU core per training, **more than 3.5 GB of free memory** per training.

```bash
bash setup/setup.sh --exact && export PY=$PWD/.venv/bin/python     # from the lab's top folder; pinned versions
```

All commands below run from `zoo/d2/`; data and setup are the lab's (`../../data`, `../../setup`).

The versions are pinned: the judges compare retrained weights bit for bit, and float results change between
library versions. Training on AMD and Intel processors gives slightly different weights (the challenge FAQ says so);
compare runs made on the same machine.

### 3.2 Data

```bash
bash ../../setup/get_data.sh      # downloads 1.5 GB once; or: bash ../../setup/get_data.sh --from <challenge repo>
```

This gives three data folders:

| Folder | Training block | Validation block | Test block | Use |
|---|---|---|---|---|
| `data/trainonly` | yes (last 20 000 bins split off as an inner validation) | hidden | hidden | fair experiments |
| `data/sandbox` | yes | yes | hidden | final training (as the judges do) |
| `data/prepared` | yes | yes | yes | scoring only |

### 3.3 Check your setup (optional, about 50 minutes)

```bash
scripts/fair_eval.sh d2_baseline
```

This trains D2 unchanged and prints its validation R² and spiking-part work. Compare your later runs with **this**
number from **your** machine. (Our reference with a slightly different procedure: validation R² 0.7888;
power proxy 1307 membrane updates and 18.5 row cycles per bin.)

### 3.4 The development loop

1. Change the training (code or settings).
2. `scripts/fair_eval.sh <tag>` → `zoo/d2/runs/<tag>/score_val.json` and `power_proxy_val.json`.
3. Compare with the baseline. Keep what helps.
4. Only for a final candidate: `scripts/final_test.sh <tag>` scores the test block **once**.

Settings that need no code change (defaults are D2):

```bash
SNN_ARGS="--rate_pen 0.002" scripts/fair_eval.sh rp002          # any snn_train.py option, see below
FB_SPARS=0.6 scripts/fair_eval.sh fb60                           # filter-network sparsity
NEAT_H=264 SNN_ARGS="--H 88" scripts/fair_eval.sh h88             # neurons (NEAT_H = 3 × H)
PRUNE_WEAK=20 scripts/fair_eval.sh prune20                       # switch off 20 neurons after training
```

Useful `snn_train.py` options: `--sparsity`, `--sparsity_r` (zero shares), `--rate_pen` (firing penalty),
`--steps`, `--lr`, `--drop`, `--chan_drop`, `--aug` (drift copies), `--recency`, `--wd`, `--speed_w`,
`--teacher`/`--alpha` (distillation), `--block_drop`, `--seeds`. Run `python pipeline/snn_train.py -h` for all.

### 3.5 Honest-evaluation rules

- **Never choose anything by the test score.** Choose on validation with models trained on `data/trainonly`.
- One seed's validation R² moves by about 0.002 by chance; the test spread between seeds is about 0.01. A gain
  below 0.002 is not a gain.
- Validation has understated test losses before: D2 lost 0.0007 on validation but 0.0036 on test.
- Memory: one filter-network training at a time (more than 3.5 GB). Spiking-only trainings use about 0.85 GB.

---

## 4. Experiment log

Scores are R², mean of three sessions. "Validation" means the fair procedure above (trained without the validation
block). Power is the challenge's estimate before layout unless stated. Full details: `docs/PREVIOUS_KNOWLEDGE.md`.

### 4.1 What worked

| Experiment | Result | Notes |
|---|---|---|
| Sparse training of the spiking part, 75 % input / 50 % recurrent zeros (MASIHA's method) | −0.0016 validation, **−50 % neuron updates** | the core of D2 |
| Sparse filter networks, 50 % zeros | small extra saving | together: D2 |
| **D2 vs Hyper Grey 3 recipe, fair validation** | 0.7888 vs 0.7895; **2.713 vs 3.151 µW (−13.9 %)** | |
| **D2 on test** | 0.77168 vs 0.77532; **2.755 vs 3.151 µW (−12.6 %)** | Verilator: identical on all 292 305 test bins, real time met |
| Rebuild from scratch | identical files, 52 minutes | the judges' check will pass |
| Lean filter-bank chip (our earlier design): dead-bands 2, 1 | 0.7330 → 0.7306, **11.0 → 4.48 µW (−59 %)** | dead-bands are a strong power lever |

### 4.2 What did not work

| Experiment | Result | Why rejected |
|---|---|---|
| Starter linear decoder / best linear (filter bank) | 0.411 / 0.498 test | too weak |
| GRU / MLP / GamAM-style network (float) | 0.666 / 0.695 / 0.693 test | single models plateau near 0.70 |
| Integer filter-bank network as a chip | 0.7268 test, 11.0 µW | accurate only for older records |
| Mixes of several teams' decoders | up to 0.7773 test | one lucky seed (22 % pass rate); too large as one chip |
| Larger spiking groups 3 × 128 | 0.7429–0.7445 alone vs 0.7351 | no gain inside the mix |
| Larger spiking groups 3 × 96 (with D2 sparsity) | +0.0018 validation, power −6.3 % instead of −14 % | the extra neurons ate the saving |
| D3 = D2 with 20 neurons switched off | 0.7683–0.7699 test (4 seeds), 2.623 µW | −0.002 to −0.005 for 3 % more power |
| Firing-rate penalty 0.002 / 0.005 (KS²'s method) | 0.7863 / 0.7857 validation; spikes −28 / −44 %; updates −9 / −15 % | about −3 / −5 % power: weaker than sparsity |
| 12-bit instead of 14-bit neurons | −0.009 validation | 4–5 % power not worth it |
| Narrower neuron registers | 210 of 222 neurons use the full range | no free bits |
| Kalman decoder / unconstrained GRU | 0.333 / 0.718 validation | far below the chip |
| "No limits" float networks, 672 features | 0.7287 alone; mixes 0.7749 validation | below chip designs (about 0.785 validation) |
| Training tricks: recent-data weighting, event dropping, smoothed targets, side task | −0.0007 to −0.010 | none helped |
| Predicting ahead, timing corrections, other teams' read-outs | no gain | |
| Longer or larger training | +0.011 at 1000 steps, about 0 at full length | gains vanish with full training |
| Exact circuit tricks (latches, skipped low bits) | about 1–2 % power each | circuit already tight; not ML work |

### 4.3 Split test: which sparsity costs the accuracy?

| Spiking part | Filter networks | Test R² |
|---|---|---|
| dense | dense | 0.77532 |
| dense | sparse | 0.77468 |
| sparse | dense | 0.77234 |
| sparse | sparse (D2) | 0.77168 |

**Most of D2's accuracy loss comes from the sparse spiking part.** Recovering it there is the best target.

### 4.4 Why accuracy stops near 0.78

Every route, from linear models to unlimited float networks, ends between 0.72 and 0.78. Published work on these
recordings reports about 0.71–0.72. We think the limit is the information in the 96 electrodes and the drift between
sessions (session 0630 is always the weakest, about 0.69), not the model size.

---

## 5. Ideas not yet tried

Ordered by our estimate of value. All are training-only unless marked.

1. **Recover the spiking part's loss** (section 4.3): sparsity schedules (dense first, then pruning), learned masks
   instead of random or magnitude masks, distillation from the dense model (`--teacher`).
2. **Structured sparsity**: whole electrode rows or 16-neuron blocks at zero (`--block_drop`, `--route`); the circuit
   skips whole rows, which may save more power per zero than scattered zeros.
3. **Seed choice by validation**: train several seeds on `trainonly`, keep the best on validation, then hard-code it.
4. **Filter networks**: they are about half the power and barely sparse-trained. Larger dead-bands (the 59 % lever
   of our earlier design), fewer projections than 20, or slower filters.
5. **Per-session weighting**: session 0630 drags the mean; more of its chunks (`--chunks_s`) may help.
6. *Circuit side (needs RTL work)*: block gating of silent groups, lower utilisation at layout (4–6 % power per the
   challenge tips).

---

## 6. Back to the RTL: from a better model to a submission

1. **Make the choice the default.** The judges run `pipeline/run_pipeline.sh all <data>` with no environment
   settings. Put your settings into the code (for example the `TRAIN=(...)` line of `run_pipeline.sh`, `SPARS` in
   `fb_train.py`) and mark each changed file with a "Modified by ..." line (Apache-2.0 §4).
2. **Check the contract.** `docs/MODEL_CONTRACT.md` lists what the circuit can represent. Weights on the grid,
   bit widths and the 1024-word settings memory are checked by the generator; a change of neuron model or network
   shape needs Verilog work.
3. **Rebuild a submission folder.** Start from a copy of D2's submission (it has the circuit in `rtl/`):
   `git clone https://github.com/irajPatel/neat-d2-irajpatel ../../../my_submission` (next to the lab), then
   ```bash
   scripts/export_to_submission.sh ../../../my_submission ../../../neat-open-hardware-challenge
   ```
   This copies `pipeline/`, retrains on `data/sandbox`, writes `rtl/gen/<session>/` and `submission.json`, prints the
   test R² of the trained models, and runs the challenge's file check.
4. **Simulate and measure** in the challenge repository: the circuit simulation must match the Python model bit for
   bit, and the power estimate gives µW per session. See the challenge's `README` and `evaluate/` folder.
5. **Submit**: a public repository and an e-mail with its URL and commit to the organisers (see the challenge rules).

---

## 7. References

- J. Yik et al., "The neurobench framework for benchmarking neuromorphic computing algorithms and systems",
  *Nature Communications* 16, 1545 (2025). The R² metric.
- BioCAS 2024 Neural Decoding Grand Challenge, doi:10.1109/BioCAS61083.2024.10798373.
- J. E. O'Doherty, M. M. B. Cardoso, J. G. Makin, P. N. Sabes, "Nonhuman Primate Reaching with Multichannel
  Sensorimotor Cortex Electrophysiology", Zenodo 583331 (2017), CC-BY 4.0. The data.
- J. G. Makin, J. E. O'Doherty, M. M. B. Cardoso, P. N. Sabes, "Superior arm-movement decoding from cortex with a
  new, unsupervised-learning algorithm", *J. Neural Eng.* 15(2), 026010 (2018).
- NEAT Open Hardware Challenge: github.com/neat-symposium/neat-open-hardware-challenge (rules, data scripts,
  evaluation, leaderboard).

## 8. Licence and acknowledgments

Apache License 2.0 (see `LICENSE`). Credits in detail: `NOTICE`.

D2 stands on other teams' open work, and this repository keeps their notices:

- **Hyper Grey**: the whole pipeline and circuit (Hyper Grey 3, github.com/Pulkit-10-0/hyper-grey-neat, fe948f3).
- **MASIHA**: the spiking circuit and integer model, and the sparse training method D2 applies.
- **J.d'Arc**: the GamAM-MLP filter network. **Akshobhya**: the 80-neuron training recipe.
  **smallwave**: the filter ROM columns. **KS²**: the firing-rate penalty tested here.
- **The NEAT organisers**: the challenge, data preparation and evaluation.

IrajPatel's changes: sparse training options in `snn_train.py`, zeros kept in `warm_grid8.py`, sparse filter
networks in `fb_train.py`, the D2 defaults in `run_pipeline.sh`, the lab settings (`SNN_ARGS`, `NEAT_MODELS`,
`FB_SPARS`, `NEAT_H`, `PRUNE_WEAK`), and everything in `tools/`, `scripts/` and `docs/`.

