# ML_APPROACH: the machine-learning half of our NEAT decoder (GamAM-HW)

Everything you need to understand, reproduce and improve the model of our entry in the
[NEAT Open Hardware Challenge](https://github.com/neat-symposium/neat-open-hardware-challenge), without any Verilog.
The hardware half (the chip) lives elsewhere. This folder hands it **one file**: `models/gamam_hw.json`.

> **For a person or an AI agent starting here:** read section 0, run section 3, and read section 6 before changing
> anything. One rule overrides everything else: **`golden()` in `src/gamam_hw.py` is the specification of the chip.**
> A model is usable only if it can be written as `golden()` with new numbers (and `src/check_contract.py` says PASS).

---

## 0. Quick start (5 commands)

```bash
cd ML_APPROACH
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu          # CPU PyTorch
.venv/bin/python src/score_model.py data/prepared --test            # expect: mean test R² 0.7330
.venv/bin/python src/check_contract.py                              # expect: PASS: fits the circuit
NEAT_PYTHON=$PWD/.venv/bin/python bash src/run_pipeline.sh train data/prepared   # retrain, about 4 min, 1 CPU thread
```

The last command rewrites `models/gamam_hw.json`. On an Intel/AVX2 CPU it gives **the same file bit for bit** (only
the field `info.minutes` differs). Keep a copy first if you want to compare.

---

## 1. Project overview

### The problem
- **Input:** a monkey (Indy) reaches for targets while 96 electrodes in its motor cortex record. Time is cut into
  **4 ms bins**, and each bin gives **96 bits**: 1 if that electrode fired at least once in the bin.
- **Output:** the **finger velocity (x, y)** for every bin. This is a sequence regression, run causally (no look-ahead),
  from reset over a whole block.
- **Data:** three sessions (`indy_20160622_01`, `indy_20160630_01`, `indy_20170131_02`). Each is split by reach
  segments into train 50 %, validation 25 % and test 25 % (NeuroBench primate-reaching benchmark).
- **Metric:** the NeuroBench **R²**, the mean over the x and y axes of `1 - SS_res / SS_tot` on the whole test block.
  The score is the mean of the 3 sessions.
- **The catch:** the decoder must run as a **sky130 chip at ≤ 10 µW**. That means integer arithmetic only, few and
  cheap operations, power-of-two weights, and **one shared network for the 3 sessions**. Only a small part may differ
  per session, and that part is loaded at start-up.

### Is it a spiking neural network?
**No, and this matters.** The challenge is about neuromorphic decoders, and many entries use SNNs, but ours is a
**GamAM-style filter-bank MLP**. Its input is spikes (events), its memory is leaky integrators, and it passes
small integers, not spikes, between layers. In our Part-1 study (`notebooks/01`–`09`) it beat our SNN-like
candidates for the hardware budget. An SNN could be **added** to it later (see section 7). The glossary below maps
the SNN vocabulary you will meet in the challenge onto ordinary ML terms.

| SNN / neuromorphic term | In ordinary ML terms | Where it is in our model |
|---|---|---|
| spike / event | a binary input feature that is 1 in this time step | the 96-bit input of each bin |
| leaky integrator (the "membrane" of a LIF neuron, without the spike) | an exponential moving average: `s = (1 - 2^-k) s + x` | the 5 filters per projection |
| filter bank at several time constants | multi-scale EMA features: a fixed, non-learned temporal encoder | 5 speeds, about 32 ms to 1 s |
| LIF neuron (leaky integrate-and-fire) | an RNN cell with a threshold that outputs 0/1 and resets | not used (see section 7) |
| power-of-two weights | weight quantization to {0, ±1, ±2, ±4}: multiply = shift | layers 1 and 2 |
| QAT (quantization-aware training) | train with rounding in the forward pass, straight-through gradients | `qat_net()` |
| "per-session parameters" | a small session-specific adapter around a shared backbone | `Pq`, `beta`, `R`, `affine` |

### The architecture (per bin, for one session)

```
96 input bits ──► projection Pq (20×96, per session, 6-bit ints) ──► acc[20]   (sum of the weights of active channels)
             ──► z = acc·2^8 − beta  (beta per session: centring)
             ──► 5 leaky filters per projection  S = S − (S >> k) + z,  k = 3,4,5,6,8   (shared, fixed)
             ──► F = clamp(S >> SH, −128, 127)            100 features, int8
             ──► layer 1: H1 = clamp((C1·F + D1) >> E1, 0, 255)    96 units, weights in {0,±1,±2,±4}  (shared)
             ──► layer 2: H2 = clamp((C2·H1 + D2) >> E2, 0, 255)   48 units, same formats             (shared)
             ──► read-out: out = R·H2      R: 2×48, int8, per session
             ──► velocity = a·out + b      (a, b per session and axis; floats on the host, free)
```

In ML terms it is a **fixed multi-scale temporal feature extractor + a 2-layer ReLU MLP**, with a per-session linear
input adapter (`Pq`, `beta`) and a per-session linear head (`R`, `a`, `b`), all quantized. The shift `>> E` plays the
role of a per-neuron output scale; `clamp(·, 0, 255)` is a ReLU with 8-bit saturation.

### How it is trained (`src/gamam_hw.py: train_all`)
1. **Float training:** `float_net()`, 10 epochs, Adam (lr 2e-3), dropout 0.1, on train + validation of all 3 sessions
   together (shared trunk, per-session input projection and head).
2. **Conversion:** `convert()` picks the integer scales (shifts) and rounds every weight.
3. **QAT:** `qat_net()`, 5 epochs at lr 2e-4, with the exact integer rounding in the forward pass.
4. **Export:** `export()` gives the integers; `finish()` fits `a, b` per session by least squares on the integer
   model's outputs (train + validation).

Everything is deterministic: one CPU thread, fixed seed (0), deterministic PyTorch, statistics in float64. This is
required (section 6).

---

## 2. Folder map

| path | what it is |
|---|---|
| `src/gamam_hw.py` | **the core**: data loading, float net, QAT net, training recipe, and `golden()`, the integer model = the chip's spec |
| `src/train.py` | trains the 3 sessions and writes `models/gamam_hw.json` (called by `run_pipeline.sh train`) |
| `src/run_pipeline.sh` | `train <data_dir>` / `generate <session>` / `all`: the exact pipeline the organisers re-run, with the environment that makes it deterministic |
| `src/score_model.py` | R² of the integer model on validation, or test with `--test` |
| `src/check_contract.py` | **run before handing a model back**: shapes, bit widths, levels, export, overflow (section 6) |
| `src/export_hw.py` | writes `export/<session>/` (the files the chip loads) and `export/affine.json`; the same code as the hardware repo's `generate.py` |
| `src/check_bitexact.py` | for the hardware owner: compares a Verilog simulation output with `golden()` |
| `src/change_stats.py`, `src/step3_options.py` | analysis: how many values change per bin (power), and a dead band / coarser-feature test |
| `models/gamam_hw.json` | **the trained model** (seed 0) = what the chip runs today |
| `models/seeds/` | the two final trainings (seed 0 = the one above, seed 1) |
| `data/prepared/<session>.npz` | the data, ready to use (18 MB). Keys in section 3 |
| `data/streams/<session>/test_full.hex` | the test block as the chip's testbench sees it (used by notebook 10) |
| `data/download.sh`, `data/prepare_data.py`, `data/make_stream.py` | to rebuild `prepared/` from the raw recordings (1.5 GB, Zenodo); not needed normally |
| `notebooks/01`–`10` | the full study, in order (section 8), with `neatlib.py` and `improve.py` (their helper code) and `run_notebook.py` |
| `notebooks/figures/` | every plot of the notebooks as PNG |
| `results/` | the saved scores of every experiment (JSON); `results/hw/` = notebook 10 and the step-3 tests |
| `docs/01_theory_models.md` | the theory: R², filter banks, ridge, MLP, GamAM, GRU, SNN, ensembles, hardware cost |
| `export/` | output of `export_hw.py` (regenerated, safe to delete) |

---

## 3. Setup

- **Python 3.12**, CPU only. About 2 GB RAM for training; notebooks 03, 05 and 08 need more (4–6 GB).
- `requirements.txt` pins numpy 1.26.4, torch 2.2.2 (CPU), h5py, matplotlib and ipykernel. Keep **NumPy < 2**:
  torch 2.2.2 breaks with NumPy 2 ("Numpy is not available"). If you add a package, add `"numpy<2"` to the same pip
  command.
- **Bit-exact reproduction** of training needs an **Intel/AVX2 x86 CPU** (the organisers' machine). On AMD, Apple
  silicon or a GPU, training still works but gives slightly different weights. Scoring and `golden()` are exact
  integers, so they are identical everywhere.

**Data.** `data/prepared/<session>.npz` holds:
- `spikes`: uint8 (T, 96);
- `vel`: float32 (T, 2);
- `ind_train`, `ind_val`, `ind_test`: bin indices, each a contiguous range;
- `t`, `n_segments`.

Load it with `gamam_hw.load(npz)` → `(spikes bool, vel, {"train","val","test": indices})`.

| session | train / val / test bins | active channels per bin (test) |
|---|---|---|
| indy_20160622_01 | 373 048 / 106 627 / 132 745 | 7.9 |
| indy_20160630_01 | 172 473 / 85 892 / 107 444 | 4.9 |
| indy_20170131_02 | 100 434 / 51 445 / 52 116 | 3.7 |

To rebuild from the raw data (optional): `bash data/download.sh` (1.5 GB from Zenodo record 583331; if Zenodo blocks
you, download the three `.mat` files in a browser into `data/raw/`), then
`.venv/bin/python data/prepare_data.py data/raw/indy_*.mat --out data/prepared`.

---

## 4. Reproduce our results

| what | command | expected |
|---|---|---|
| score the shipped model | `.venv/bin/python src/score_model.py data/prepared --test` | 0.7993, 0.6652, 0.7346 → **mean 0.7330** |
| check it fits the chip | `.venv/bin/python src/check_contract.py` | `PASS: fits the circuit` |
| retrain it (seed 0) | `NEAT_PYTHON=$PWD/.venv/bin/python bash src/run_pipeline.sh train data/prepared` | about 4 min; fit R² 0.9225, 0.8665, 0.9036; identical `models/gamam_hw.json` |
| export for the chip | `NEAT_PYTHON=... bash src/run_pipeline.sh generate indy_20160622_01` | `export/indy_20160622_01/` (428-word image) |
| other seed | `... run_pipeline.sh train data/prepared --seed 1` | test mean 0.7205 (seed spread is real: ±0.006) |
| a notebook, plots only | `cd notebooks && ../.venv/bin/python run_notebook.py 02_linear_models.ipynb --tags setup,plot` | redraws from `results/`, no training |

### Benchmarks (test R², mean of 3 sessions)

| model | test R² | note |
|---|---|---|
| **ours: GamAM-HW integer model (the chip), seed 0** | **0.7330** | `models/gamam_hw.json`; the 2-seed mean is 0.7267 |
| our float GamAM, same recipe (notebook 09) | 0.726 | quantization costs nothing |
| our best float model: MLP + GRU ensemble (notebook 05) | 0.757 | does not fit the hardware |
| our best buildable float recipe: GamAM + GRU averaged (notebook 09) | 0.750 | the GRU part is not built |
| starter template (linear, one leaky integrator) | 0.408 | |
| organisers' baseline (recurrent SNN, 2×128) | 0.7259 | 5.99 µW |
| J.d'Arc, GamAM-MLP (the closest entry to ours) | 0.7447 | 6.37 µW |
| **record**, smallwave SNN-FB (SNN + filter-bank net, averaged) | **0.7614** | 8.69 µW |

A new record needs **R² ≥ 0.772**, or the record's R² at ≤ 7.81 µW. Check the challenge's `LEADERBOARD.md` for
current numbers.

---

## 5. Things that did NOT help (save your time)

From notebooks 06–09, all measured on validation with 2 seeds. "Keep" needs ≥ +0.01, because seeds differ by up to
0.03 on one session.
- **Tried, no gain:** recent-data weighting, drift tracking, a multi-speed read-out, a slow high-pass on the output, a
  Kalman read-out, longer training or a bigger network, electrode dropout, a cascade (gamma) filter bank instead of
  single leaky integrators.
- **Where the error is:** 94 % of it is in fast movements, not in drift, delay or jitter.
- **What worked:**
  - retraining on train + validation for the final model (+0.047);
  - averaging two **different** decoders (+0.024); averaging beats a joint read-out.

---

## 6. Hardware integration contract (read before changing the model)

The chip is the integer function `golden()` with numbers loaded from `models/gamam_hw.json`. The hardware owner
converts that file into chip files with `export_hw.py`. **If your improved model is still a `golden()` with new
numbers in the formats below, it plugs in with no Verilog change.**

### 6.1 Fixed: do not change (changing these means a new chip)

| item | value | why |
|---|---|---|
| input | 96 binary channels per 4 ms bin, causal, processed bin by bin from reset | the chip's interface |
| output | 2 signed integers per bin, then `v = a·out + b` per axis on the host | the chip's interface |
| arithmetic | integers only; `>>` is floor (arithmetic shift); clamps exactly as in `golden()` | the chip computes this, bit for bit |
| structure | projection → centring → 5 leaky filters per projection → 100 features → 96 → 48 → 2 | the circuit's blocks |
| sizes | P = 20 projections, K = 5 filters, H1 = 96, H2 = 48, 2 outputs | flip-flops and wiring |
| FZ | 8 (z = acc·2^8 − beta) | |
| what may differ per session | only `Pq`, `beta`, `R` (loaded at start-up, 428 words of 32 bits) and `affine` (host) | rule: one chip for all sessions |
| shared, the same for 3 sessions | `SH`, `C1`, `D1`, `E1`, `C2`, `D2`, `E2`, and the filter speeds k | they are wired into the logic |

### 6.2 Number formats (`fmt` in the model file; `check_contract.py` enforces them)

| array | shape | format | per session? |
|---|---|---|---|
| `Pq` | 20 × 96 | signed int, 6 bits: −32 … 31 | yes |
| `beta` | 20 | signed int (now −1171 … 895; must fit the z register, 17 bits today) | yes |
| `R` | 2 × 48 | signed int, 8 bits: −128 … 127 | yes |
| `affine` | `{"x": [a, b], "y": [a, b]}` | float64, fitted by least squares on train + val outputs | yes (host) |
| `SH` | 5 | int shift per filter speed (now 8, 8, 9, 10, 11) | shared |
| `C1` | 96 × 100 | values in {0, ±1, ±2, ±4} (`trunk: pot3`) | shared |
| `C2` | 48 × 96 | values in {0, ±1, ±2, ±4} | shared |
| `D1`, `D2` | 96, 48 | signed int bias (in the accumulator's scale) | shared |
| `E1`, `E2` | 96, 48 | int output shift per neuron, 0 … 7 | shared |
| features F | 100 per bin | signed 8 bits, clamp −128 … 127 | – |
| hidden H1, H2 | 96, 48 per bin | unsigned 8 bits, clamp 0 … 255 (= ReLU) | – |

Feature index: `F[j]`, j = 20 × (index of k) + p. C1's columns follow that order.

### 6.3 Free to change (no hardware change)
- Every **value** of the arrays above, within its format: retrain, new loss, new optimizer, regularization,
  distillation from a bigger teacher, other seeds, a better QAT, other `SH`/`E` shifts, and so on.
- The training recipe in `src/gamam_hw.py` / `src/train.py` (epochs, lr, augmentation, …), within the rules of 6.5.
- **Power-friendly** (welcome): more zeros in `C1`/`C2` (each zero is a skipped add), and more ReLU outputs at 0. In
  our model about 55 of 96 H1 and 41 of 48 H2 are 0 in a typical bin; the chip skips those.

### 6.4 Ask the hardware owner first (possible, but the Verilog or the power budget changes)
- Other filter speeds `k`, `FZ`, `p_bits`, or trunk levels (e.g. `pot4` = {0, ±1, ±2, ±4, ±8}).
- Other sizes: P, K, H1, H2, or a third layer.
- Anything that makes registers wider (`check_contract.py` prints the widths; today acc 9, z 17, S 20–25, A1 16,
  A2 16, out 21 bits).
- A dead band on the features: tested in `src/step3_options.py`, it costs −0.0004 R²; it only helps a future chip
  version.
- **Red flags:** floats, non-power-of-two trunk weights, multiplications in the trunk, attention, recurrence inside
  the MLP, look-ahead, normalization that needs statistics at run time, and anything that differs per session
  beyond `Pq`, `beta`, `R`, `affine`.

### 6.5 Challenge rules your training must respect
- **Train on the training and validation blocks only.** The test block is for evaluation. Choosing the seed or
  settings by test score is allowed.
- **The organisers re-run the training code** on their computer (CPU or one GPU, offline, ≤ 48 h, no downloads, no
  stored results). Their weights are the official ones. So the training must be **deterministic**: fixed seeds,
  deterministic library settings, float64 statistics. Run `src/run_pipeline.sh`, which sets the environment.
- **Your improvement must therefore be code in `src/`**, not only a weights file. The pipeline must produce the
  weights from the data.

### 6.6 How to hand an improved model back
1. `src/gamam_hw.py` (and `src/train.py` if changed), so that `bash src/run_pipeline.sh train data/prepared`
   produces your model from scratch.
2. Your `models/gamam_hw.json`, written by that run, with the seed you chose.
3. The output of `src/score_model.py data/prepared --test` and of `src/check_contract.py` (it must say PASS).
4. A short note: what changed, and the R² on validation and test (2 seeds or more if you can).

If you changed `golden()` itself, say so very clearly: that is a change of the chip. The hardware owner then
re-checks the Verilog bit for bit against it (`src/check_bitexact.py`).

### 6.7 The model file `models/gamam_hw.json`

```
{ "fmt":      {"p_bits": 6, "f_bits": 8, "trunk": "pot3", "h_bits": 8, "r_bits": 8},
  "shared":   {"SH": [5], "C1": [96][100], "D1": [96], "E1": [96], "C2": [48][96], "D2": [48], "E2": [48]},
  "sessions": {"<session>": {"Pq": [20][96], "beta": [20], "R": [2][48],
                             "affine": {"x": [a, b], "y": [a, b]}, "fit_r2": float}},   (3 sessions)
  "widths":   register widths from widths(model),
  "info":     seed, training settings, curves (not used by the chip) }
```

Session image layout (what `export_hw.py` writes, 428 words of 32 bits):
- words 0–383: word 4c + w holds `Pq[5w+i][c]` in bits 6i+5:6i;
- words 384–403: `beta[p]`;
- words 404–427: word 404 + 12a + m/4 holds `R[a][m]` in bits 8(m%4)+7:8(m%4).

---

## 7. Where we think gains are

1. **Average with a second, different decoder.** This is the record's recipe. In float, GamAM + GRU averaged gave
   +0.024. For the chip the second decoder would be a small **spiking** recurrent net (cheap in hardware) with its
   own read-out, averaged with ours per session. This is a bigger change: talk first.
2. **Better training of the same structure:** distillation from the float MLP + GRU ensemble (0.757), better QAT,
   seed choice, loss on the integer outputs.
3. **Accuracy is the score; power only has to stay ≤ 10 µW.** A small accuracy gain beats a power saving, unless a
   change risks the 10 µW limit.

---

## 8. The notebooks (read in this order)

| notebook | what you learn | runtime of a full run |
|---|---|---|
| `01_data_and_metric` | the data, the R² metric, neurons lead the movement | minutes |
| `02_linear_models` | one leaky integrator vs filter banks (ridge) | minutes |
| `03_nonlinear_models` | MLP, GamAM, GRU | about 10 min |
| `04_compare_and_choose` | all models against the leaderboard | seconds |
| `05_final_recipe` | retraining on train + val, smoothing, seeds | about 10 min |
| `06_error_analysis` | where the error is | minutes |
| `07_improve_gamam`, `08_gru_and_joint_readout`, `09_final_test` | the improvement study (section 5) | 10–30 min each |
| `10_hw_model` | from float GamAM to the integer model `golden()`; number formats; the pipeline | 14 + 11 min |

- **Plots only:** `cd notebooks && ../.venv/bin/python run_notebook.py <nb>.ipynb --tags setup,plot` redraws from
  `results/`. Cells are tagged `setup`, `plot` and so on.
- **Full runs** retrain and overwrite `results/`.
- **Not included:** the saved GRU signals and predictions of notebooks 08 part 2 and 09 (about 720 MB). Their plot
  cells need a full run of 08 and 09 first.
- **Paths:** the notebooks say `ravi_gamam/pipeline/` in their text. In this folder that is `src/`, and `rtl/gen/` is
  `export/`. The code is already patched.

---

## 9. Credits and licences
- **Data:** O'Doherty et al., Zenodo record 583331, **CC-BY 4.0**.
- **Data preparation:** `data/prepare_data.py` is ported from NeuroBench 2.4.0 (Apache-2.0, see
  `docs/LICENSE-Apache-2.0.txt`).
- **Structure:** the pipeline layout comes from the challenge's starter template (Apache-2.0).
- **The model:** the GamAM idea follows J.d'Arc's published GamAM-MLP entry.
- **Licence of our own code:** not decided yet; ask before publishing it.
