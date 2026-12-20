# Research brief: find a better decoder for the NEAT challenge (prompt for an AI/ML engineer agent)

You are an ML research engineer. You work in this folder, `ML_APPROACH/`, which holds our model, data, notebooks and
results. Read `README.md` here first (sections 0, 1, 4, 5 and 6 are mandatory). Your job: **find out, with evidence,
what limits our accuracy and which model and training approach can raise it the most within the hardware limits.**
Think like a researcher: measure before you believe, separate signal from seed noise, and cite your sources.

## 1. The task in one paragraph

Input: 96 electrodes in the motor cortex of a monkey (Indy, O'Doherty et al., Zenodo 583331), cut into 4 ms bins, **one
bit per channel per bin** (did the channel fire at all). Output: the finger velocity (x, y) for every bin, causally
(no look-ahead), decoded from reset over a whole block. Score: NeuroBench R² (mean of x and y, `1 - SS_res/SS_tot` on
the whole test block), averaged over 3 sessions (`indy_20160622_01`, `indy_20160630_01`, `indy_20170131_02`). The
decoder must become a sky130 chip at **≤ 10 µW**, so: integer arithmetic, few cheap operations per bin, **one shared
network for the 3 sessions** with only a small per-session part.

## 2. Where we are (do not redo this; build on it)

| model (test R², mean of 3) | R² | buildable as a chip? |
|---|---|---|
| starter, one leaky integrator + linear | 0.41 | yes |
| best linear: multi-timescale filter bank + ridge | 0.50 | yes |
| MLP / GamAM / GRU, trained on train only | 0.695 / 0.693 / 0.666 | partly |
| MLP + GRU averaged, trained on train + val | **0.757** | no (too big) |
| GamAM + GRU averaged | 0.750 | GRU part not built |
| **ours: GamAM-HW, integer, seed 0 (the chip today)** | **0.733** (seed 1: 0.7205) | **yes, built and verified** |
| record (smallwave: recurrent SNN + filter-bank MLP, one read-out) | 0.7614 | yes (8.69 µW) |
| **a new record needs** | **≥ 0.772** | |

Already measured (validation, 2 seeds; `notebooks/06`–`09`, `results/`):
- **No gain** (all within ±0.01 seed noise): recent-data weighting, drift tracking, multi-speed read-out, output
  high-pass, Kalman read-out, longer training / bigger net, electrode dropout, cascade (gamma) filter bank.
- **Gains:** training on train + val for the final model (+0.047); averaging two *different* decoders (+0.024; averaging
  beat one joint read-out in float).
- **Where the error is:** 94 % of the squared error is in **fast movements**, not in drift, delay or jitter.
- Rounding to the chip's integers costs about nothing (float GamAM 0.726, integer 0.733).
- Seeds differ by up to 0.03 on one session and ~0.011 on the mean: only gains ≥ 0.01 over ≥ 2 seeds count.

## 3. The rules you must keep (they decide what is a valid answer)

- **Train on the training and validation blocks only.** No pre-training on other recordings or datasets (the organisers
  re-run the pipeline on their data only). The test block is for reporting; every choice is made on validation.
- **Deterministic, reproducible training**: fixed seeds, deterministic PyTorch, float64 statistics, CPU or one GPU,
  ≤ 48 h, offline. The improvement must be code in `src/` that produces the weights (README section 6.5–6.6).
- **Causal**: the output of bin t may use bins ≤ t only.
- **The hardware contract** (README section 6): changes of *values* inside `golden()`'s formats plug in for free;
  changes of *structure* need the hardware owner; the red flags of 6.4 (floats, real multiplications in the trunk,
  attention, run-time normalisation statistics, more per-session parameters) are out.
- **Power budget:** today the chip does about 7 200 shift-adds and ~265 clock cycles per bin; a power estimate is
  being measured. Any new part (e.g. a second decoder) must say its operations per bin and its memory (bits).

## 4. Questions to answer

### Q1. Is the training data or the training setup the bottleneck? (measure, do not guess)
Run small, cheap diagnostics with our GamAM recipe (float is fine here), 2 seeds each:
1. **Learning curve**: validation R² when training on 25 / 50 / 75 / 100 % of the training data. Still rising at 100 %
   → data-limited (then: augmentation, sharing across sessions, using val for training). Flat → model- or
   information-limited.
2. **Train vs validation gap**: large gap → overfitting (regularise, smaller net); small gap and low score → underfitting
   or missing information.
3. **Headroom / upper bounds**: (a) a big causal model with no hardware limits (e.g. a large GRU/LSTM or a causal
   transformer on the same input); (b) a **non-causal** model (bidirectional) as an information ceiling; (c) the same
   with spike *counts* instead of bits, if the raw data allows it, to see what the 1-bit binning loses (information only:
   the chip input stays 1 bit). The gap between ours and (a) is what modelling can still gain.
4. **Distribution shift**: the test block is the last quarter of each session in time. Compare validation R² on early
   vs late segments; check whether firing rates or the velocity distribution drift.
5. **Labels**: is the recorded velocity noisy at 4 ms (finite-difference of position)? Test whether training on a
   lightly smoothed target, or with a small output lag, raises the score on the *raw* target.
6. **Fast movements**: since 94 % of the error is there, test speed-weighted losses, and check whether the model
   undershoots peak speed (gain too low) or lags (delay) at high speed.

### Q2. What does the literature and the web say is best for this data?
Search the web and papers (cite every source with a link). At least:
- the **NeuroBench primate-reaching benchmark** and the **BioCAS 2024 Grand Challenge on neural decoding** (Zhou et
  al. 2024): the winning methods, their R² on these same Indy sessions, and their compute;
- Liu et al. 2024 (recurrent SNNs, arXiv:2409.01762), Rivelli et al. 2025 (pruned SNNs, arXiv:2504.11568), Makin et al.
  2018 (the dataset paper);
- classic and modern BMI decoders: Wiener / Kalman filters, ReFIT-style ideas, LSTM/GRU, temporal convolutions (TCN),
  state-space models (S4/S5/Mamba-style, which run as linear recurrences and may suit a chip), Neural Data Transformers,
  POYO (note: pre-training on other data is not allowed here; say which ideas survive that rule);
- the published entries in this repository (`../submissions/*/README.md`): what each did to the model and training,
  and its score.
For each approach report: R² on these sessions (if published), causal or not, operations and memory per bin, and
whether it can be written as integer shifts/adds.

### Q3. Preprocessing and features (inside the chip) and training tricks (outside the chip)
The input format is fixed (1 bit per channel per 4 ms). "Preprocessing" therefore means (a) what the chip computes
from the spikes (time constants of the leaky filters, projections before or after filtering, per-session channel
alignment) and (b) how training data and labels are prepared. Compare on validation, with costs:
- filter-bank time constants and count; learned vs fixed; history length actually needed (the lag analysis of
  notebook 01);
- per-session input adaptation (our `Pq`, `beta`) vs others (MASIHA used 4-bit input weights at no loss);
- augmentations: spike jitter in time, random channel gain/dropout, session mixing;
- training on sequences with truncated back-propagation vs per-bin samples; loss on the integer outputs;
- **distillation**: train our GamAM-HW student to match a big float teacher (the 0.757 ensemble or better).

### Q4. Recommend the best path, in three tiers
1. **No chip change** (new values within the contract): expected gain, evidence, code.
2. **Small chip change** (e.g. other time constants, 4-bit inputs, `pot4` trunk levels): gain vs cost.
3. **A second decoder averaged with ours** (the record's recipe): which one (small recurrent SNN, a state-space
   recurrence, a GRU-like integer cell), its R² alone and averaged with ours, operations and bits per bin.

## 5. How to work and what to hand back

- Work one question at a time; run the cheap diagnostics (Q1) before any big training. Keep runs small: the machine
  has 7.5 GB RAM and no GPU; build features one session at a time (README "Things to know").
- Every claim with a number gets: validation R², 2 seeds (mean and both values), and the command that made it.
  Report test R² only for the final candidates.
- Save every result as JSON under `results/research/` and the figures under `notebooks/figures/`.
- **Deliverable**: `RESEARCH_REPORT.md` in this folder with:
  1. a plain-language summary (10 lines, no jargon: the reader is not an ML expert);
  2. the answer to Q1 with the evidence (is the data the bottleneck: yes/no/partly, and why);
  3. the literature table of Q2 with links;
  4. the ranked recommendations of Q4, each with expected gain, hardware cost and risk;
  5. for a tier-1 improvement: the code in `src/`, `check_contract.py` → PASS, and the README 6.6 hand-back items.
- Do not change `golden()` or the formats without flagging it clearly as a chip change.
