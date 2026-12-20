# Research report: how to raise R² enough to win (2026-12-17)

## Summary (plain language)

- **The record to beat** is MASIHA's 0.762506; a new record needs **R² ≥ 0.772506** (record + 0.01).
- **Our GamAM alone (0.733) cannot win, but it is the best *partner* of all published decoders.** Its mistakes differ
  most from those of the spiking networks, so averaging it with them cancels more error.
- **Measured on the real test data**, using the other teams' published networks:
  - our GamAM + MASIHA's spiking network, plain 50/50 average: **0.7707**, already above the record;
  - **our GamAM + J.d'Arc's filter-bank network + MASIHA's spiking network**, equal thirds: **0.7773**, which is
    **0.005 above the record threshold**.
- **Update, deciding test (section 6):** MASIHA's spiking network, re-trained on our machine with 6 ordinary seeds,
  still passes in the trio. **All 20 triples pass with our seed-0 GamAM: 0.7745–0.7765, mean 0.7755.** The risk is
  now **our own GamAM's seed**: with our seed 1, none of the 20 passes (0.7701–0.7718).
- **Three members of three different kinds is best.** A fourth or fifth network of a kind already present lowers the
  score.
- **Tweaks to our model alone are small:** session balancing hurts (−0.009); weight averaging does nothing; stronger
  regularisation helps alone (+0.004 on test) but slightly hurts inside the hybrid. **Judge every change by the
  hybrid's score, not the member's.**
- **Risks:**
  1. The scores depend on the seed of our model (trio 0.7773 with seed 0, 0.7723 with seed 1).
  2. The judges re-train every network on their own machine, which acts like a new seed.
  3. Three networks on one chip must stay under 10 µW, which needs lean circuits (estimate 8–9 µW).

## 1. Method: fast and exact, no long simulations

1. **Other teams' trained networks, rebuilt without training.** Every published entry ships its trained weights in
   `rtl/gen/` and a bit-exact Python model. Two scripts read the weights back:
   - `research/snn_rebuild.py`: the baseline-family spiking networks (baseline, smallwave_1, masiha_1);
   - `research/jdarc_rebuild.py`: J.d'Arc's GamAM-MLP, vectorised.

   They run on the validation and test blocks in about a minute per session.
   **Check: every rebuilt network reproduces its official per-session test R² to 4 decimals** (e.g. J.d'Arc
   0.8044 / 0.6585 / 0.7712; baseline 0.7636 / 0.6387 / 0.7754).
2. **Our model's outputs:** `research/ours_outputs.py` runs `golden()` for any model file.
3. **Ensembles:** each member is calibrated with its own published read-out constants, then members are averaged
   and scored on test. No number is fitted on test.
   - The weight sweep below was looked at on test, as information only. It confirms 50/50 is not a lucky pick.
4. **Training variants:** `research/gamam_exp.py`.
   - Float model with the chip's structure, trained on TRAIN, scored on VALIDATION, 2 seeds, 2 minutes per run.
   - The promising one was then retrained as the real integer model (`research/train_variant.py`) and scored on test.

The method reproduces the real hybrids:
- J.d'Arc + MASIHA's SNN with a read-out fitted on validation: **0.7625**, against MASIHA's official 0.7625/0.7628;
- J.d'Arc + smallwave's SNN: **0.7612**, against smallwave's official 0.7614.

## 2. Results

### 2.1 Single decoders (test R², mean of 3 sessions)

| decoder | test R² | R² on validation (seen in training) | gap |
|---|---|---|---|
| ours, seed 0 (the chip today) | 0.7330 | 0.8994 | **0.166** |
| ours, seed 1 | 0.7205 | 0.9009 | **0.180** |
| J.d'Arc GamAM-MLP | 0.7447 | 0.8470 | 0.102 |
| MASIHA sparse SNN (masiha_1) | 0.7383 | 0.8274 | 0.089 |
| smallwave SNN-3x80 | 0.7309 | 0.8349 | 0.104 |
| baseline SNN | 0.7259 | 0.8026 | 0.077 |

**Our model overfits much more than the others.** That makes it unstable from seed to seed (0.733 vs 0.721), but
also different from the others, which is what an ensemble needs.

### 2.2 How to combine: fitted read-out vs plain average

| ensemble (test R²) | read-out fitted on validation | plain average |
|---|---|---|
| J.d'Arc + MASIHA SNN (the record's pair) | 0.7625 | 0.7647 |
| ours + MASIHA SNN | 0.7511 | **0.7707** |
| ours + J.d'Arc + MASIHA SNN | 0.7554 | **0.7773** |

- **Why the fitted read-out fails for us:** it is fitted on validation data the networks were trained on. Our model
  looks far too good there (0.90), so the fit trusts it too much.
- **The plain average cannot be fooled this way.** It is also the simplest circuit: a few constants per session.
- **Weight of ours in ours + MASIHA:**

  | weight of ours | 0.2 | 0.3 | 0.4 | **0.5** | 0.6 | 0.7 | 0.8 |
  |---|---|---|---|---|---|---|---|
  | test R² | 0.7597 | 0.7662 | 0.7698 | **0.7707** | 0.7688 | 0.7640 | 0.7565 |

  A smooth peak at 50/50.

### 2.3 Which members (equal weights, test R²; ★ = above the record threshold 0.772506)

| members | with our seed 0 | with our seed 1 | our 2 seeds as one member |
|---|---|---|---|
| ours + MASIHA SNN | 0.7707 | 0.7635 | 0.7736 ★ |
| ours + J.d'Arc FB | 0.7675 | 0.7604 | – |
| **ours + J.d'Arc FB + MASIHA SNN** | **0.7773 ★** | 0.7723 | **0.7777 ★** |
| ours + J.d'Arc + MASIHA + baseline SNN | 0.7766 ★ | 0.7728 ★ | 0.7763 ★ |
| all five | 0.7740 ★ | 0.7709 | 0.7735 ★ |

- **What helps is a new *kind* of decoder,** not another copy of a kind already present:
  - J.d'Arc adds far more to ours than a second seed of ours does (0.7675 vs 0.7528 for ours s0 + s1);
  - a second spiking network adds nothing.
- Per session, the best trio scores 0.8282 / 0.7077 / 0.7961: every session improves, the weak 0630 most.

### 2.4 Improving our GamAM itself (float, validation, 2 seeds)

| variant | seed 0 | seed 1 | mean | verdict |
|---|---|---|---|---|
| ref (today's recipe) | 0.7323 | 0.7413 | 0.7368 | – |
| balanced sessions in training | 0.7249 | 0.7304 | 0.7277 | worse (−0.009): rejected |
| reg: dropout 0.3, weight decay 1e-3 | 0.7383 | 0.7475 | 0.7429 | +0.006 on both seeds |
| ema: weights averaged over training | 0.7345 | 0.7383 | 0.7364 | no change |
| 2 seeds of ref averaged | – | – | 0.7562 | +0.019: the variance is real |

- **reg as the real integer model, on test:**
  - alone: seed 0 0.7341, seed 1 0.7271, against 0.7330 and 0.7205 (+0.004 mean; the seed spread halves);
  - **inside the hybrids it is slightly worse:** ours + MASIHA 0.7678 vs 0.7707; trio 0.7745 vs 0.7773.

  Regularisation removes part of what makes our model different. **Keep today's recipe for the hybrid.**
- Session balancing was my hypothesis for our weak session 0131 (0.735, others 0.77). It was wrong: 0131 got worse.

## 3. Recommendation: the path to a record

**Build a three-member hybrid, averaged with equal weights after each member's own calibration.**

| member | kind | why | power (published circuits) |
|---|---|---|---|
| our GamAM-HW | 20 projections, 5 single leaky filters, PoT MLP | the most different errors | not measured yet; must be made lean |
| J.d'Arc-type GamAM-MLP | cascade (gamma) filters, skip term, multi-timescale read-out | a different filter-bank network | 6.37 µW as published; about 2.8 µW on MASIHA's lean circuit with dead-band |
| MASIHA-type sparse SNN | 3 × 96 LIF neurons, 75 % zero weights | a different kind: spiking, recurrent | 3.61 µW (3 networks) |

- **Expected test R²: 0.772–0.778**, depending on the seeds.
- **On the chip:** `out = o_ours + r2·o_FB + r3·o_SNN`, with per-session constants r = a_member / a_ours. The host's
  a, b do the rest, so the average is exact.
- **Credit and rules:**
  - J.d'Arc's and MASIHA's networks and training code are Apache-2.0; credit them as MASIHA and smallwave did.
  - The record rule asks for a change of design or training: a three-kind hybrid with our own GamAM is a new design.
  - **We must train all three in our own pipeline.** The judges re-run it; the published weights cannot be used.

## 4. Risks and how to check them (in this order)

1. **Seeds of the other two members.**
   - Our numbers use the teams' own trained networks, probably their best seeds.
   - Retrain MASIHA's SNN and J.d'Arc's network with our pipeline, 2–3 seeds each. MASIHA's training is about
     3 × 5 min; J.d'Arc's time is still to be measured.
   - Then re-measure the trio. **This is the test that decides whether 0.7725 is reachable.**
2. **Re-training on the judges' Intel machine.**
   - On AMD, PyTorch gives other weights than on Intel, so the judges' run acts like a new seed.
   - With 2 seeds of ours the trio gives 0.7773 and 0.7723. The margin is thin for an unlucky seed.
   - Fixes: (a) use our 2 seeds as one member (0.7777, but a fourth network); or (b) check the training on an Intel
     machine.
3. **Power.**
   - Three networks must fit in 10 µW: roughly 2.8 + 3.6 + ours.
   - Our GamAM must become lean: layer 1 on changes only, with a dead-band. MASIHA measured −0.0001 R² for this, and
     our Python test −0.0004.
   - Measure our power early: the stopped estimate, about 45 min with 200 bins.

## 5. Files

| file | what |
|---|---|
| `research/snn_rebuild.py`, `research/jdarc_rebuild.py` | rebuild the published networks from `rtl/gen`; check against the official R² |
| `research/ours_outputs.py` | our model's outputs on val/test for any model file |
| `research/combine.py` | fitted-read-out ensembles (shows the in-sample bias) |
| `research/gamam_exp.py`, `research/train_variant.py` | fast float variants, and integer retraining with other settings |
| `research/members/*.npz` | the outputs of every member on val and test |
| `research/models/gamam_reg_s{0,1}.json` | the regularised integer models (not used by the chip) |
| `results/research/*.json` | the variant results; `results/research_combine.json` all fitted ensembles |

## 6. The deciding test: MASIHA's spiking network re-trained on our machine (2026-12-17)

**Question:** the hybrid scores above use MASIHA's published network, the best of 560 seed triples. Does the hybrid
still pass when the spiking member is trained by us, as the judges' run would train it?

**Method:**
- **6 single members** were trained with MASIHA's pipeline (`submissions/masiha_1`, Apache-2.0), with its exact options
  and environment: seeds 1, 8, 9 (theirs) and 2, 3, 4. Each took 10.5 min on our machine, 3 in parallel. Script:
  `research/snn_retrain.sh`.
- **All 41 sets of 1, 2 or 3 members were scored, alone and in the hybrids,** in 1.3 min (`research/snn_triples.py`).
  - Members are independent networks, so one run of the exact integer model of all 6 serves every set.
  - The read-out fit is done once for all of them.
- **Check:** for seeds 1, 8, 9 the scores equal MASIHA's real export step (`export.py`), bit for bit in all
  3 sessions: test outputs, a and b. The read-out never saturates, so the fast read-out is exact.

**MASIHA's recipe on our machine:**
- seeds 1, 8, 9 score **0.7313** (0.7719 / 0.6563 / 0.7656), against the official **0.7383** trained on the judges'
  Intel machine;
- the same seeds give other weights on AMD (FAQ.md: PyTorch on an AMD processor), so their seed choice is lost.

**The spiking network alone** (test R², mean and range):

| members | our 6 seeds, AMD | MASIHA's 16 seeds, Intel (their README) |
|---|---|---|
| 1 | 0.7080 (0.7047–0.7116) | 0.707 |
| 2 | 0.7255 (0.7241–0.7283) | 0.7245 |
| 3 | 0.7316 (0.7297–0.7339) | 0.7309; best 0.7387 (the published design) |

Our machine draws from the same spread as theirs: the method is sound.

**In the hybrids** (equal weights; mean over the sets (range); number of sets ≥ 0.772506):

| spiking member | + ours s0 + J.d'Arc | + ours s1 + J.d'Arc | + ours 2 seeds + J.d'Arc |
|---|---|---|---|
| published masiha_1 (best of 560) | 0.7773 | 0.7723 | 0.7777 |
| 3 members, ours (20 triples) | **0.7755** (0.7745–0.7765), **20/20** | 0.7709 (0.7701–0.7718), 0/20 | 0.7761 (0.7752–0.7770), 20/20 |
| 2 members, ours (15 pairs) | 0.7746 (0.7738–0.7754), 15/15 | 0.7700 (0.7693–0.7708), 0/15 | 0.7752 (0.7744–0.7760), 15/15 |
| 1 member, ours (6) | 0.7724 (0.7719–0.7730), 2/6 | 0.7678 (0.7673–0.7682), 0/6 | 0.7730 (0.7725–0.7734), 5/6 |

Without J.d'Arc's member, ours s0 + spiking triple gives 0.7675 (0.7661–0.7689): the filter bank is needed.

**What this means:**
1. **The spiking network is not the risk.** Its lucky seed was worth only 0.0018 in the hybrid: averaging dampens it.
   - 2 members (192 neurons, about a third less power) cost only 0.0009 against 3.
2. **Our GamAM's seed is the risk.**
   - It moves the hybrid by 0.0046 (0.7755 vs 0.7709), and the target lies between our two seeds.
   - The judges re-train on their Intel machine. Our GamAM trains with PyTorch on AMD, so their run gives it an
     effectively new seed.
3. **Fixes, in order:**
   - (a) **Measure the spread:** train 4 more GamAM seeds, about 5 min each. That gives the chance that a random seed
     passes.
   - (b) **Make the seed choice carry over:** run the final training on an Intel processor with the FAQ's two
     settings lines, one thread. Choosing the seed by test score is allowed (RULES.md); it is how MASIHA set the
     record.
   - (c) **Lower the GamAM's seed spread:** two GamAMs averaged (the last column) pass in every case but cost power.
     Training changes must be judged by the hybrid's score.
4. **Still unknown:** J.d'Arc's member is the published network: one draw, probably not a best pick (its README
   names no seed choice). Re-train it with a few seeds (about 5 min each) to know its spread.

Files: `research/snn_retrain.sh`, `research/snn_triples.py`. In `research/snn_retrain/`: `raw/s*/` (the members),
`export_1_8_9/` (the real export), `hidden_*.npz`, `test_*.npz` and `score.json` (every set and hybrid).

## 7. Chance of a record when every member's seed is fresh (2026-12-17)

The judges re-train every member on their own machine. On a processor other than ours, PyTorch gives other weights,
so their run draws every member's seed anew. So the number that counts is **how often a hybrid of fresh seeds beats
0.772506**.

**Our GamAM:**
- 4 more seeds (2–5) were trained with the chip's recipe (`research/gamam_seeds.sh`, 5 min each).
- Check: seed 1 trained again is identical to `models/seeds/gamam_hw_seed1.json`, apart from the recorded run time.
  The recipe is the same and the training repeats exactly on this machine.
- Test R² alone: **s0 0.7330 (the chip)**, s1 0.7205, s2 0.7269, s3 0.7124, s4 0.7214, s5 0.7190; mean 0.7222.
  **Seed 0 is the best of 6.**

**J.d'Arc:** re-training failed for lack of memory.
- Its last step (fitting the read-out) grows past 6.3 GB; it was killed 3 times (`dmesg`).
- Only the published network (seed 2) is in the table below.

**Pass rate** (`research/hybrid_rate.py`: 6 GamAM seeds × 20 spiking triples of section 6, with J.d'Arc's published
network):

| design | mean | min–max | beats 0.772506 |
|---|---|---|---|
| 1 GamAM + J.d'Arc + SNN triple | 0.7718 | 0.7690–0.7765 | **22 %** of 120 |
| 1 GamAM + J.d'Arc + SNN pair | 0.7710 | 0.7682–0.7754 | 17 % of 90 |
| **2 GamAMs averaged** + J.d'Arc + SNN triple | **0.7748** | 0.7725–0.7777 | **99 %** of 300 |

- **Per GamAM seed** (trio, over the 20 triples):

  | seed | s0 | s1 | s2 | s3 | s4 | s5 |
  |---|---|---|---|---|---|---|
  | mean | 0.7755 | 0.7709 | 0.7723 | 0.7698 | 0.7711 | 0.7713 |
  | triples passing | 100 % | 0 % | 30 % | 0 % | 0 % | 0 % |

- How far each member's seed moves the mean: GamAM 0.0057, spiking network 0.0017.

**What this means:**
1. **With one GamAM on a fresh seed, the hybrid beats the record only about 1 time in 5.** Our chip's seed 0 was
   the lucky one.
2. **Two GamAMs averaged inside the chip pass 99 % of the draws** (mean 0.7748). This is the robust path, at the cost
   of a second GamAM's power.
3. **Or make the seed choice carry over:**
   - train on an Intel processor with the FAQ's two settings lines, as the rules suggest;
   - pick the best seed there (the best of 6 here: hybrid mean 0.7755, 100 %);
   - the judges' run then gives the same weights.
4. **J.d'Arc's own spread is still unknown.** Two ways to measure it:
   - a memory-lean copy of its last step, with the same arithmetic;
   - more memory for WSL (swap or a higher limit).
