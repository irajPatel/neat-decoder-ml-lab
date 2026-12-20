# Previous knowledge: what we tried before D2, and what we learned

This document records the work that led to the D2 design. It covers every major approach we tried, the measured
results, and the reasons we kept or rejected each one. We wrote it for readers without a background in chip design or
machine learning. Technical terms are explained when they first appear.

All scores are R² values, the challenge's accuracy measure. A score of 1.0 is a perfect prediction of the finger
velocity, and 0 is no better than always guessing the average. Unless a section says otherwise, a score is the mean
over the three test recordings. Power figures marked "before layout" are our own estimates from a simulation of the
synthesised circuit. The official measurement after layout (place and route) is typically 1.5 to 1.9 times higher.

## Contents

1. [The task in plain words](#1-the-task-in-plain-words)
2. [How we kept the work honest](#2-how-we-kept-the-work-honest)
3. [Phase 1: learning the tools](#3-phase-1-learning-the-tools)
4. [Phase 2: our own decoder, a filter-bank network](#4-phase-2-our-own-decoder-a-filter-bank-network)
5. [Phase 3: combining decoders to reach a record](#5-phase-3-combining-decoders-to-reach-a-record)
6. [Phase 4: searching for more accuracy](#6-phase-4-searching-for-more-accuracy)
7. [Why accuracy stops near 0.78](#7-why-accuracy-stops-near-078)
8. [Phase 5: the power route and the birth of D2](#8-phase-5-the-power-route-and-the-birth-of-d2)
9. [Summary of what failed and why](#9-summary-of-what-failed-and-why)
10. [Lessons](#10-lessons)
11. [Where D2 stands](#11-where-d2-stands)

## 1. The task in plain words

A monkey moves a finger while 96 tiny electrodes in its brain record when nearby nerve cells fire. Every 4
milliseconds the chip receives the list of electrodes that fired. From these signals alone it must estimate how fast
the finger moves, left-right (x) and up-down (y).

The chip must fit three limits at once:

- **Accuracy:** the R² score, averaged over three recording sessions recorded on different days.
- **Power:** at most 10 µW (millionths of a watt), measured after layout.
- **Size:** at most 300 000 standard cells (the basic logic gates of the chip) after layout.

A new record needs either 0.01 more accuracy than the current record, or a score not below the record's with at most
90 % of its power.

## 2. How we kept the work honest

We followed the same rules throughout:

- Networks were trained only on the training and validation parts of the data.
- Choices between ideas were made on the validation part, using networks that had never seen it.
- The test part was scored once, at the end of each line of work, and never used to train anything.
- A difference was trusted only when it was larger than the variation between random starting points ("seeds"). For
  one training recipe this variation is about 0.01 between independent runs.

When we reused the published work of other teams (all under the Apache-2.0 licence), we said so and kept their
attribution.

## 3. Phase 1: learning the tools

We first ran the organisers' starter design from start to finish: training, circuit simulation, layout and power
measurement.

| Step | Result |
|---|---|
| Starter design, test score | 0.408 (organisers' reference reproduced bit for bit) |
| Circuit simulation | outputs identical to the software model ("bit-exact") |
| Layout and power | 0.553 µW, equal to the organisers' reference |

This confirmed that our computer, tools and procedures give the same numbers as the organisers' own.

## 4. Phase 2: our own decoder, a filter-bank network

### 4.1 Choosing a model in software

We compared the model families used by other teams, in floating point (software, without chip limits):

| Model | Test score |
|---|---|
| Starter linear decoder | 0.411 |
| Best linear decoder (a bank of smoothing filters) | 0.498 |
| GRU (a recurrent neural network) | 0.666 |
| GamAM-style network (smoothing filters followed by a small neural network) | 0.693 |
| Standard neural network (MLP) | 0.695 |
| MLP and GRU averaged | 0.723 |
| The same pair retrained on training and validation data | 0.757 |

Retraining on both training and validation data added about 0.035 to every model. We chose the GamAM-style network,
because it was accurate and suited to a chip.

We then tested eight common improvements on it: recency weighting, drift tracking, a multi-speed read-out, a
high-pass output, a Kalman-style filter, output smoothing, longer training and a larger network. **None improved
validation accuracy by a trustworthy margin** (changes between −0.010 and +0.002). The error analysis showed why: the
fastest 40 % of movements carry 94 % of the error, and no simple post-processing fixes that.

### 4.2 Building it as a chip

We converted the network to whole numbers (integer arithmetic, as a chip requires) and wrote the circuit in Verilog.

| Result | Value |
|---|---|
| Integer network, test score | 0.7268 (two seeds: 0.7330 and 0.7205) |
| Circuit simulation | bit-exact against the software model |
| Size after synthesis | 89 883 cells |
| Power before layout | about 11.0 µW, about 14–21 µW expected after layout |

**The chip worked but used far too much power**, above the 10 µW limit. Its first layer recomputed every value in
every 4 ms step.

### 4.3 A lean version

We changed the circuit to recompute only the values that had changed, and to ignore very small changes (a
"dead-band"):

| Version | Test score | Power before layout |
|---|---|---|
| Original | 0.7330 | 11.0 µW |
| Lean (dead-band 2, 1) | 0.7306 | 4.48 µW (−59 %) |

The lean chip was accurate and low-power, but on its own it stayed far below the record of the time (0.7614).

## 5. Phase 3: combining decoders to reach a record

Different decoders make different mistakes, so averaging them can raise the score. We combined our network with
published decoders from other teams (J.d'Arc's filter network and MASIHA's spiking network).

| Combination | Test score |
|---|---|
| Our network (seed 0) + MASIHA's spiking network | 0.7707 |
| Our network (seed 0) + J.d'Arc + MASIHA | 0.7773 |
| The same with our network's seed 1 | 0.7723 |

The best combination crossed the record threshold of that time (0.7725). However, further tests showed that **the
result depended on one lucky training run of our network**:

- Over 120 random draws of seeds, the combination beat the threshold in only 22 % of cases.
- When we rewrote training so that any computer reproduces it exactly, 0 of 11 new seeds passed.
- Better training recipes improved our network alone (up to 0.7337), but not the combination.
- A "fix-up" network trained on the errors of a spiking network scored 0.7216–0.7266, below the spiking network alone
  (0.7383). It learned errors that do not repeat on new data.
- Smaller copies of our network reduced power to 2.3–2.9 µW, but the combination stayed at 0.767–0.772.

The organisers retrain every submission. A result that depends on a lucky seed would not survive their retraining,
so we did not submit it.

We also estimated the power and size of the best combination built as one chip: about 13–15 µW and about 400 000
cells after layout. **It did not fit either limit.**

## 6. Phase 4: searching for more accuracy

Meanwhile, the Hyper Grey team published a design scoring 0.7773 on its own: three groups of spiking neurons and two
filter networks, joined by one read-out. We checked their shipped circuit on the full test recordings and confirmed
0.77731 exactly. To set a new accuracy record above it, a design would need about 0.787. We searched widely for that
margin:

| Approach | Result | Verdict |
|---|---|---|
| Larger spiking groups (3 × 128 neurons instead of 3 × 80) | alone 0.7429–0.7445 vs 0.7351 | small gain alone, not in combination |
| Best combination of all our parts | 0.7766 | below Hyper Grey 3 (0.7773), and too large for the chip |
| Hyper Grey's read-out methods on our parts | 0.7661–0.7670 | no gain |
| Kalman-style decoder (a classic method) | 0.333 (validation) | far too weak |
| GRU without any chip limits | 0.718 (validation) | about the same as our models |
| Four training ideas (recent data first, event dropping, smoothed targets, a side task) | −0.0007 to −0.010 | none helped |
| Predicting a few steps ahead, timing corrections | no gain | rejected |
| Published research on the same recordings | about 0.71–0.72 | below the chips of this challenge |
| "No-limits" test: large floating-point networks, 672 input features | 0.7287 alone; best mixes 0.7749 (validation) | below the chip designs (about 0.785 on validation) |

The last test was the most important. We removed every chip limit and gave a large software model seven time scales
of every electrode. It still did not beat the chip designs. **The limit is in the data, not in the chips.**

## 7. Why accuracy stops near 0.78

The 96 electrodes record only a small sample of the nerve cells that control the finger. Part of the movement is
driven by cells that no electrode hears. No decoder, however large, can recover information that the electrodes did
not record.

The clearest evidence is the second recording session (indy_20160630_01). Its left-right (x) direction scores only
about 0.62–0.66 in every model we tried: small or large, spiking or not, chip or software. We checked whether the
predictions were merely too small, shifted or late. They were not: the prediction has the wrong shape, not the wrong
scale. Calibration cannot fix a wrong shape. The information is simply not present in the recording.

Therefore we stopped searching for accuracy and turned to the other way to set a record: **the same accuracy at lower
power.**

## 8. Phase 5: the power route and the birth of D2

### 8.1 Where the power goes

We measured where Hyper Grey 3's chip spends its power (before layout, mean of three sessions: 3.151 µW):

| Part | Share of power |
|---|---|
| Spiking groups | 42–50 % |
| Each filter network | about 25 % |
| Read-out | about 1 % |
| Leakage (power drawn even when idle) | 0.875 µW of the total |

Inside the spiking groups, the largest costs were the neuron memory registers, their clock gates and the adders.
These are switched each time a neuron receives an input.

### 8.2 Ideas that did not work

| Idea | Result | Why rejected |
|---|---|---|
| Narrower neuron registers (fewer bits) | 210 of 222 neurons use the full range | no bit can be removed for free |
| 12-bit instead of 14-bit neurons | −0.009 validation | too much accuracy lost for 4–5 % power |
| Larger spiking groups (3 × 96) to gain accuracy | +0.0018 validation, but power −6 % instead of −14 % | the extra neurons cost the saving |
| Switching off the 20 least useful neurons | −0.002 test for −3 % more power | not worth the accuracy |

### 8.3 The idea that worked: sparse training

Most of the spiking power is spent when a neuron receives an input through a connection. Removing a connection
removes that work. Removing connections *after* training hurt accuracy quickly. **Training the network with most
connections removed from the start**, a method published by the MASIHA team, let it learn to work without them:

| Spiking part | Accuracy change (validation) | Neuron updates |
|---|---|---|
| Dense (Hyper Grey 3's recipe) | — | 100 % |
| 50 % of input connections removed | −0.0012 | −26 % |
| 75 % of input connections removed | −0.0009 | −37 % |
| **75 % of input and 50 % of internal connections removed** | **−0.0016** | **−50 %** |
| 90 % of input and 50 % of internal connections removed | about −0.017 (spiking part alone) | rejected, not measured |

For comparison, removing the weakest input connections after training saved 34 % of the updates at a cost of −0.0021.
Training with the connections removed saved 50 % at a cost of −0.0016.

The filter networks received the same treatment: half of their inner connections were removed during training, as on
MASIHA's low-power branch.

### 8.4 A fair comparison

To compare designs fairly, we trained every part on the training data only and scored the whole chip on the
validation data, which no part had seen:

| Design | Validation score | Power before layout | Change in power |
|---|---|---|---|
| Hyper Grey 3's recipe | 0.7895 | 3.151 µW | — |
| Sparse spiking part only | 0.7899 | 2.802 µW | −11.1 % |
| **D2: sparse spiking part and sparse filter networks** | **0.7888** | **2.713 µW** | **−13.9 %** |
| D3: D2 with 20 neurons switched off | 0.7873 | 2.623 µW | −16.8 % |

### 8.5 The test-score check

Finally we trained the designs on training and validation data, as the organisers will, and scored each once on the
test data. All designs below were trained on the same computer with the same seeds:

| Design | Test score |
|---|---|
| Hyper Grey 3's shipped circuit (trained on their computer) | 0.77731 |
| Hyper Grey 3's recipe trained on our computer | 0.77532 |
| Dense spiking part + sparse filter networks | 0.77468 |
| Sparse spiking part + dense filter networks | 0.77234 |
| **D2** | **0.77168** |
| D3 (four seeds) | 0.7683–0.7699 |

This check revealed three facts:

1. Training on a different computer changes the result by about 0.002 (0.77731 versus 0.77532 for the same recipe).
   The organisers retrain on their own computer, so every team's score may move by this much.
2. The sparse spiking part costs about 0.003 on test, more than validation suggested. The sparse filter networks cost
   almost nothing (0.0006), but save only about 3 % of the power.
3. Switching off neurons costs another 0.002. We therefore chose D2 over D3.

### 8.6 Further power ideas after choosing D2

After D2 was fixed, we looked for more savings in two ways.

**Exact circuit changes** (the chip's answers stay identical). We measured where D2's power goes, one recording at a
time:

| Part | Share of D2's power |
|---|---|
| Filter networks: weight tables and logic | about 26 % |
| Stored per-session settings (about 33 000 flip-flops) | about 11 %, almost all leakage |
| Spiking groups: control and table logic | about 9 % |
| Spiking groups: neuron memories | about 8 % |
| Spiking groups: clock gates, adders, hold cells | about 9 % |

Two candidate changes were examined:

- **Latches instead of flip-flops for the stored settings.** In the cell library, a latch leaks only 6 % less than
  a flip-flop. The change would also race with the testbench's timing. Expected gain about 2 %, with a risk of
  failing the layout checks. Not done.
- **Not clocking the lowest three bits of each neuron's memory.** D2's spiking weights are all multiples of 8, so
  most updates never change those bits. After the cost of the extra clock gates, the gain is under 1 %. Kept as an
  optional final step.

Hyper Grey's circuit is already tight: exact changes offer only about 3–5 % in total.

**A firing-rate penalty** (a training change published by the KS² team). The spiking groups were trained to fire
less, at three strengths,
on the training data only:

| Penalty | Whole-chip validation | Spikes | Neuron updates | Estimated power |
|---|---|---|---|---|
| none (D2) | 0.7888 | — | — | — |
| light | 0.7863 (−0.0025) | −28 % | −9 % | about −3 % |
| medium | 0.7857 (−0.0031) | −44 % | −15 % | about −5 % |

Spikes fell sharply, but power fell much less, because the filter networks and leakage do not change. Sparse
training gave −11 % for a similar accuracy cost, so the penalty is the weaker trade. D2 does not use it.

## 9. Summary of what failed and why

| Approach | Best result | Reason it failed |
|---|---|---|
| Our own filter-bank chip | 0.7330 test | accurate enough alone only for older records; first version 11 µW |
| Combinations with other teams' decoders | 0.7773 test | depended on one lucky seed (22 % pass rate); too large as one chip |
| Larger or longer-trained networks | +0.011 at 1000 steps, about 0 at full length | gains vanished with full training |
| Classic and unlimited software models | 0.333–0.7287 | the information limit of the electrodes |
| Training tricks (drift, smoothing, dropping, side tasks) | no gain | the data limit, not the method |
| Narrower registers, neuron switch-off, larger groups | −0.002 to −0.009, or less power saved | accuracy cost larger than the power gain |
| Firing-rate penalty | −3 % to −5 % power for −0.003 validation | weaker trade than sparse training |
| Exact circuit changes (latches, skipped low bits) | about 1–2 % each | the circuit was already tight |

## 10. Lessons

1. **Check the data's limit early.** A no-limits software test shows quickly whether more accuracy exists.
2. **One lucky seed is not a result.** Every claim needs several seeds, especially when the organisers retrain.
3. **Validation can understate a cost on test.** Our power cuts cost 0.001–0.002 on validation and 0.004 on test.
4. **Power follows activity.** In an event-driven chip, removing connections during training is the most effective
   power saving we found. It halved the neuron updates at a small accuracy cost.
5. **Fixed costs remain.** Leakage (about 31 % of the power) and the per-step work of the filter networks do not
   shrink with sparsity. Only fewer cells reduce leakage.

## 11. Where D2 stands

D2 is Hyper Grey 3's design with sparse training applied to both of its learning parts.

- **Accuracy:** 0.77168 on test when trained on our computer, against 0.77532 for Hyper Grey 3's own recipe trained
  on the same computer (−0.0036).
- **Power:** 12.6 % lower than Hyper Grey 3 before layout (2.755 µW against 3.151 µW, mean of the three
  sessions, for the submitted build).
- **Against the published record:** D2 is more accurate than MASIHA's third entry (0.7625 at 5.20 µW after layout).
  Whether it also uses less power after layout can only be known after place and route.
- **Against Hyper Grey 3:** D2 uses less power, but its score is slightly lower. Under the rule that a power record
  must score "not below" the record, D2 does not displace Hyper Grey 3 if the organisers confirm Hyper Grey 3's
  score.

We submit D2 as an honest, reproducible low-power variant of the best published design, and as a record of what
sparse training achieves in this challenge.
