# The model zoo: every model we tried

Everything here is kept to **read, run and reuse**. Scores are the challenge's R² (mean of the three sessions).
"val" = validation block, "test" = test block. Power in µW: "est." = gate-level estimate before layout,
"official" = the challenge's measurement after layout. Full story with reasons: `../docs/PREVIOUS_KNOWLEDGE.md`.

| Folder | What it is |
|---|---|
| `ml_approach/` | our model study: 10 notebooks from the data to a chip-ready model, its helper library, the saved score of every experiment (`results/`), the theory notes, and the integer GamAM chip model (`src/`). Its own README is the detailed guide. |
| `gamam_lean_chip/` | our first complete chip: GamAM network as Verilog, pipeline, testbench and power scripts. A worked example of model → circuit. |
| `d2/` | **D2, our submitted design** (Hyper Grey 3's circuit trained sparse): pipeline, exact chip scorer, work counter, its hardware contract. The reference to beat. |
| `final_try/` | the last research round: no-limits ceiling test, power lab for spiking circuits, timing and lag checks, mix tests. |
| `triad_mix/` | combining three decoders (ours + other teams'): the 0.7773 mix and why it was dropped. |

Paths inside old scripts and notes (`ravi_power/…`, `<challenge repo>/…`) point to the original workspace; the
code is complete, but some research scripts need large outputs (trained members of other teams) that are not stored.

---

## 1. Classic and float models (study, `ml_approach/notebooks/02`–`05`)

| Model | val | test | Verdict |
|---|---|---|---|
| Starter template: one leaky integrator (k = 5) + linear | 0.433 | 0.411 | the floor |
| One leaky integrator, best k (2…9 tried) | 0.433 (k = 5) | 0.411 | one time scale is not enough |
| Bank of 7 leaky integrators per electrode + ridge | 0.542 | 0.493 | best linear model |
| Bank of 3 (k = 3, 5, 7) + ridge | 0.518 | 0.472 | cheaper, a little worse |
| Gamma cascade (J.d'Arc's filter bank) + ridge | 0.548 | 0.498 | ≈ leaky bank |
| Boxcar spike counts over 1…64 bins | 0.502 | 0.468 | needs delay lines: expensive on a chip |
| MLP on the leaky bank (per session) | 0.739 | 0.695 | non-linearity is worth +0.2 |
| **GamAM**: per-session projection 96→20, leaky bank, shared MLP 100→96→48 | 0.733 | 0.693 | as good as the MLP, much smaller: chosen for the chip |
| GRU, 96 hidden | 0.709 | 0.666 | recurrent memory did not beat filters |
| MLP + GRU average | 0.762 | 0.723 | mixing different models helps (+0.03) |
| MLP + GRU retrained on train + val, smoothed | – | **0.757** | best float result; too big for a chip |

## 2. Improving GamAM (study, `ml_approach/notebooks/07`, `08`): nothing passed

Reference GamAM: val 0.7314. Keep rule: +0.01.

| Idea | val | Idea | val |
|---|---|---|---|
| recent data weighted ×4 | 0.7289 | drift removal before filters | 0.7262–0.7266 |
| ridge read-out refit | 0.7317 | multi-speed read-out | 0.7337 |
| output high-pass | 0.7328 | Kalman on the output | 0.7214–0.7324 |
| output smoothing | 0.7325 | 20 epochs | 0.7222 |
| bigger (P 32, 128→64) | 0.7245 | electrode dropout 0.15 | 0.7219 |
| cascade filter bank | 0.7329 | GamAM + GRU average / joint read-out | 0.7609 / 0.7583 (test 0.750 / 0.745) |

**Where the error is:** 94 % of it in fast movements, not drift, delay or jitter (notebook 06).

## 3. GamAM as a chip (`ml_approach/src`, `ml_approach/notebooks/10`, `gamam_lean_chip/`)

| Version | Score | Power | Verdict |
|---|---|---|---|
| Float, projection first | val 0.7368 | – | the chip's layout of the network |
| Integer, rounded only (no QAT) | val 0.7173 | – | quantisation-aware training needed |
| Integer, power-of-two or 4-bit weights (QAT) | val 0.7241–0.7257 | – | chosen: shifts instead of multipliers |
| **Integer chip model, train + val** | **test 0.7268** (seeds 0.7330 / 0.7205) | 11.0 µW est. | bit-exact Verilog; over the limit after layout |
| Lean: send only changes, dead-bands 2, 1 | test 0.7306 | **4.48 µW est. (−59 %)** | the change-only trick is the big power lever |
| Smaller trunks (64×32, 48×24) in the mix | test 0.7667–0.7695 | 2.3–2.9 µW est. | cheap, but too weak in a mix |

## 4. Mixing decoders (`triad_mix/`, `ml_approach/research/`)

| Mix | test | Verdict |
|---|---|---|
| our GamAM + MASIHA's spiking network | 0.7707 | |
| our GamAM + J.d'Arc + MASIHA | **0.7773** | only with one lucky seed (22 % of seeds pass); too big as one chip |
| the same with our seed 1 | 0.7723 | |
| our best parts combined | 0.7766 | ≈ 400 000 cells and 13–15 µW after layout: over both limits |

## 5. The spiking route and D2 (`d2/`, `final_try/`)

| Experiment | Result | Verdict |
|---|---|---|
| Hyper Grey 3's recipe, trained on our (AMD) computer | test 0.77532, 3.151 µW est. | the reference circuit (official claim 0.7773) |
| Sparse spiking training, 75 % input / 50 % recurrent zeros | −50 % neuron updates, −0.0016 val | **worked** |
| **D2** = sparse spiking + sparse filter networks | **test 0.77168, 2.755 µW est. (−12.6 %)** | submitted |
| D2 + 20 neurons switched off (D3) | test 0.7683–0.7699, 2.623 µW est. | accuracy cost too high |
| Larger groups 3 × 96 (sparse) | val +0.0018, power −6 % instead of −14 % | the extra neurons ate the saving |
| Larger groups 3 × 128 (dense) | alone 0.7429–0.7445 | no gain in the mix |
| Firing-rate penalty 0.002 / 0.005 | val −0.0025 / −0.0031, −3 / −5 % power | weaker trade than sparsity |
| 12-bit membranes | val −0.009 | not worth 4–5 % power |
| Kalman decoder / unlimited GRU | val 0.333 / 0.718 | far below |
| No-limits float network, 672 features | val 0.7287; best mix 0.7749 | **below the chip designs**: the data, not the model, sets the ceiling |

## 6. Reading guide by goal

| You want to… | Start with |
|---|---|
| understand the data and the score | `ml_approach/notebooks/01_data_and_metric.ipynb` |
| see why filters + MLP was chosen | notebooks `02`–`05`, `ml_approach/docs/01_theory_models.md` |
| see how a float model becomes an integer chip model | `ml_approach/src/gamam_hw.py` (`golden()`), notebook `10` |
| see a full chip built from a model | `gamam_lean_chip/` (pipeline, `rtl/`, `tb/`) |
| try a spiking network | `d2/pipeline/snn_train.py`, `d2/pipeline/snn_m2.py` (the bit-exact neuron) |
| see the accuracy ceiling evidence | `final_try/ceiling.py`, `final_try/RESULTS.md` |
