# Theory: decoding finger velocity from spikes, and which model to build

Part 1 of IrajPatel's NEAT tutorial: **the model**, in Python and floating point. The numbers in this file come from the
notebooks in this folder, run on 2026-12-09 on this laptop. Part 2 (later) turns the chosen model into integers and
Verilog.

---

## 1. The problem in one picture

```
96 electrodes ──► which fired in this 4 ms bin? (0/1 each) ──► DECODER ──► finger velocity (vx, vy) for this bin
                                                                  │
                                    must be causal: it may use this bin and the past, never the future
```

- **Input:** $x_t \in \{0,1\}^{96}$, one bit per electrode per bin. On average only 4–8 electrodes fire in a bin
  (notebook 01).
- **Output:** $\hat v_t = (\hat v_x, \hat v_y)$. The circuit outputs two integers and the host applies
  $v = a \cdot out + b$ per axis, which is just a rescale.
- **Three sessions** of the same monkey over seven months. The electrodes drift, so each session gets its own
  "loaded" numbers, but the circuit must be the same.

## 2. The score

$$R^2 = \frac12 \sum_{axis \in \{x,y\}} \left(1 - \frac{\sum_t (y_t - \hat y_t)^2}{N\,\mathrm{Var}(y)}\right)$$

1 is perfect and 0 means "always the mean". The challenge score is the mean over the 3 sessions of the test-block
$R^2$. We **choose settings on the validation block** and look at test only to compare with the leaderboard.

## 3. Why the decoder needs memory

Notebook 01 decodes $v_t$ from smoothed spikes of bin $t-L$ for many lags $L$:

| session | best lag | meaning |
|---|---|---|
| indy_20160622_01 | 25 bins = 100 ms | spikes lead the movement |
| indy_20170131_02 | 30 bins = 120 ms | spikes lead the movement |
| indy_20160630_01 | 0 bins | the useful information is closer to the present |

Motor cortex fires **before** the movement it commands, and the useful information is spread over roughly
**50–500 ms**. A decoder therefore needs a memory, and several time scales are better than one.

## 4. Building block: the leaky integrator

$$s_t = (1 - 2^{-K})\, s_{t-1} + x_t$$

- **Impulse response:** one spike at $t=0$ gives $s_n = (1-2^{-K})^n$, which fades exponentially.
- **Time constant:** $\tau \approx 2^K$ bins. For example K=5 gives about 32 bins = 128 ms.
- **Hardware:** `s <= s - (s >>> K) + x`, one register, one shift and two adders. **No multiplier.** This is why
  every design on the leaderboard uses it.

| K | memory | single-K linear decoder, mean validation R² |
|---|---|---|
| 3 | 32 ms | 0.274 |
| 4 | 64 ms | 0.372 |
| **5** | **128 ms** | **0.433** (the starter's choice) |
| 6 | 256 ms | 0.423 |
| 7 | 512 ms | 0.345 |

### Filter banks: several memories at once

- **Leaky bank:** the same integrator with several $K$ in parallel (e.g. K = 2…8). Each electrode then has a short,
  a medium and a long memory.
- **Cascade (gamma) bank,** J.d'Arc's idea: stage $i$ filters stage $i-1$:
  $s^{(i)}_t = s^{(i)}_{t-1} + 2^{-k_i}\,(s^{(i-1)}_t - s^{(i)}_{t-1})$. Each extra stage adds delay and smoothing, so
  the taps act like "what happened about 30 ms, 60 ms, 120 ms… ago". Its transfer function is
  $H_n(z) = \prod_{i\le n} \frac{g_i}{1-(1-g_i)z^{-1}}$ with $g_i = 2^{-k_i}$.
- **Boxcar history** (the classic Wiener filter): spike counts over the last $w$ bins. It works, but it needs a delay
  line of $w$ bits per electrode, which is expensive in hardware.

## 5. Linear decoders and ridge regression

$$\hat v_t = W^\top f(t) + b, \qquad W = (X^\top X + \alpha I)^{-1} X^\top Y$$

$X$ holds the standardised features of the training block (one row per bin), $Y$ the velocities, and $\alpha$ (the
ridge strength, which prevents overfitting) is chosen on validation. It's closed form: deterministic, seconds, no
random seed. That is ideal for the organisers' retraining.

**Results (notebook 02, per-session fits):**

| model | features | val R² | test R² |
|---|---|---|---|
| A. starter (K=5) | 96 | 0.433 | 0.411 |
| D. leaky bank K=3,5,7 | 288 | 0.518 | 0.472 |
| F. boxcar 1–64 bins | 672 | 0.502 | 0.468 |
| C. leaky bank K=2…8 | 672 | 0.542 | 0.493 |
| **E. cascade bank (3,4,5,6) + slow 8** | 480 | **0.548** | **0.498** |

**Lesson:** several time scales give **+0.09 to +0.11** over the starter, but **linear decoders stop near 0.50**.

## 6. Nonlinear decoders

Why nonlinear? Neurons have preferred directions and thresholds, and the velocity is a nonlinear combination of
their activity. A linear sum can't model "this neuron only matters when that one is silent".

### 6.1 MLP (multi-layer perceptron)

$$h_1 = \mathrm{ReLU}(W_1 f + b_1),\quad h_2 = \mathrm{ReLU}(W_2 h_1 + b_2),\quad \hat v = W_3 h_2 + b_3$$

$\mathrm{ReLU}(z) = \max(0,z)$. In hardware that's a comparison with 0, which is cheap. Trained with Adam on the
mean squared error. **G (notebook 03):** a per-session MLP 480→128→64→2 on the leaky bank gives
**val 0.739 / test 0.695**.

### 6.2 GamAM-style: share the expensive part

J.d'Arc's structure, which keeps the circuit **one circuit for all sessions**:

```
spikes (96) ──► projection P_s (20×96, PER SESSION, loaded) ──► filter bank (fixed) ──► MLP trunk (SHARED, hardwired) ──► read-out (PER SESSION, loaded)
```

The projection and the filters are both linear, so they commute: filtering then projecting gives the same result as
projecting then filtering. The circuit can therefore project each spike onto 20 channels (add 20 weights per spike)
and then filter only 20 channels instead of 96.

**H (notebook 03):** **val 0.733 / test 0.693** with only **2 018 parameters loaded per session** and 14 352 shared.
That's almost the accuracy of G, which has about 70 000 parameters *per session*.

### 6.3 Recurrent networks (GRU), the float cousin of the SNNs

A GRU keeps a hidden state $h_t$ and learns what to remember:

$$z_t = \sigma(W_z x_t + U_z h_{t-1}),\; r_t = \sigma(W_r x_t + U_r h_{t-1}),\; \tilde h_t = \tanh(W x_t + U (r_t \odot h_{t-1})),\; h_t = (1-z_t)\odot h_{t-1} + z_t \odot \tilde h_t$$

The leaderboard's **spiking networks** (SNN) are the hardware-cheap version of this idea. Each neuron is a leaky
integrator of weighted input spikes that fires and resets at a threshold:

$$u_t = u_{t-1} - (u_{t-1} \gg k) + \sum_j w_j\,x^{in}_{j,t} + \sum_i r_i\,z_{i,t-1},\qquad z_t = [u_t > \theta],\;\; u_t \leftarrow u_t - \theta z_t$$

There's no multiplier, because spikes are 0/1, so a weight is either added or not. That is why SNNs are popular
here. **I (notebook 03):** a shared GRU with 96 hidden units gives **val 0.709 / test 0.666**. It trains more slowly
(9 min) and benefits from more training.

### 6.4 Ensembles: two different decoders vote

$\hat v = \lambda \hat v_{MLP} + (1-\lambda)\hat v_{GRU}$, with $\lambda$ chosen per session on validation. Different
models make different mistakes, so averaging cancels part of them. **J:** MLP + GRU gives **val 0.762 / test 0.723**,
the best of notebook 03. This is the recipe of the current record (smallwave: SNN + filter-bank MLP).

## 7. Drift, and the final recipe

Every model scores about **0.04 lower on test than on validation**. The test block is the *last* quarter of each
recording, and recordings drift. Three remedies:

1. **Retrain on train + validation** with the settings fixed on validation (allowed: RULES §5). The validation block
   sits right before the test block.
2. **Output smoothing:** $\hat v_t \leftarrow \hat v_{t-1} + 2^{-k}(\hat v^{raw}_t - \hat v_{t-1})$, with k chosen on
   validation. Velocity is smooth (the label of bin t-1 alone gives R² 0.999), so jitter in the output only costs
   score.
3. The leaders also use a **slow high-pass** at the read-out (it removes slow offsets) and **weight recent data
   more** in training. **Tested in section 10:** neither helps our GamAM model (+0.001 and −0.003, inside the
   noise). Notebook 06 also showed the test drop is mostly the monkey moving less, not signal drift.

**Results of notebook 05** (settings from validation, retrained on train + validation, scored once on test):

| model | trained on train only (nb 03) | trained on train + val (nb 05) | gain |
|---|---|---|---|
| MLP (G → K) | 0.695 | **0.731** raw / 0.733 smoothed | **+0.036** |
| GRU (I → L) | 0.666 | **0.700** | **+0.034** |
| MLP + GRU ensemble (J → M) | 0.723 | **0.759** raw / 0.757 smoothed | **+0.036** |

- **Retraining on train + validation is the single biggest cheap gain: about +0.035 R² for every model.**
- Output smoothing helped the single MLP a little (+0.002, k = 1–2) but not the ensemble, which is already smoother.
- **Seed spread:** the same MLP recipe with seeds 0, 1, 2 gives test 0.733 / 0.728 / 0.731. Differences below
  about 0.01 are noise, which is why the rules ask for +0.01 for a record.

## 8. What each model would cost in hardware

The budget is 10 µW. The power comes from **switching** (work per bin), **leakage** (number of cells, always) and
**storage** of loaded weights (flip-flops or SRAM, which leak).

| model | loaded per session | shared (hardwired) | work per bin | hardware verdict |
|---|---|---|---|---|
| starter | 192 weights (8-bit) | – | a few adds per spike | tiny (0.6 µW) |
| cascade bank linear (E) | 960 weights | – | 480 filter updates + **960 multiplies** | multiplies are expensive; project first (as GamAM does) |
| MLP per session (G) | **~70 000 weights** | – | ~70 000 MACs | **does not fit**: 70 kB per session > 4 SRAM22 (32 kB) |
| **GamAM-style (H)** | **~2 000 weights** | ~14 000 (hardwired) | 20 adds per spike + 100 filters + 14 k shift-adds (PoT weights, delta updates) | **proven**: J.d'Arc, 0.745 at 6.4 µW |
| GRU (I) | ~9 400 | ~56 000 | ~56 000 MACs, sigmoid/tanh | too heavy as is; **an SNN is its hardware form** (baseline 0.726 at 6 µW) |
| ensemble (J) | sum of both | sum of both | sum of both | the record: SNN + GamAM at 8.7 µW |

Tricks the leaders use to make nonlinear models cheap:
- **Power-of-two weights** {0, ±1, ±2, ±4}: a multiply becomes a shift.
- **Sparsity:** zero weights need no hardware (MASIHA: 75 % zeros, 3.6 µW).
- **Delta updates:** only recompute what changed since the last bin.
- **Hardwire the shared weights** as logic (ROMs), and **load only small per-session parts** (projection, read-out).
- **Spike-rate penalties** in training: fewer spikes mean less switching (KS^2).

## 9. Results summary and the recommended model

All numbers are floating point, mean over the 3 sessions (notebook 04 has the full table).

| rank | model | val R² | test R² | can it become a ≤ 10 µW circuit? |
|---|---|---|---|---|
| 1 | **M: MLP + GRU ensemble, retrained on train+val** | 0.762* | **0.757** (0.759 unsmoothed) | yes, in its hardware form: **GamAM + SNN** = the record recipe |
| 2 | K: MLP, retrained on train+val | 0.739* | 0.733 | only as GamAM (shared trunk) |
| 3 | L: GRU, retrained on train+val | 0.709* | 0.700 | only as an SNN |
| 4 | J: MLP + GRU ensemble (train only) | 0.762 | 0.723 | |
| 5 | G: MLP per session | 0.739 | 0.695 | no (70 k weights per session) |
| 6 | H: GamAM-style | 0.733 | 0.693 | **yes** (2 k loaded + 14 k shared) |
| 7 | I: GRU | 0.709 | 0.666 | as an SNN |
| 8 | E: cascade filter bank, linear | 0.548 | 0.498 | yes, easily |
| 9 | A: starter | 0.433 | 0.411 | yes (the starter) |

\* validation estimate from the train-only run with the same settings.

**Compared with the leaderboard:** our float ensemble (0.757–0.759) is level with the record (0.761, integer
circuit), but the circuit version will lose some accuracy to integers and low-bit weights. To **beat 0.772** we need
better models *and* careful quantisation.

### The recommendation

1. **Architecture: GamAM-style filter-bank MLP + a recurrent (spiking) network, outputs averaged** (one weight λ
   per session; section 10 shows the average beats a joint read-out). It's the most accurate family here, it's the
   record's recipe, and both halves have proven ≤ 10 µW circuits.
2. **Always retrain on train + validation** with settings fixed on validation (+0.035 here; +0.047 for GamAM in
   notebook 09).
3. **Do first** (one circuit, fits the laptop, good learning path): **GamAM-style alone**, retrained on train+val.
   Expect about 0.73 in float (notebook 09: 0.726). Then make it hardware-friendly: integer filters, power-of-two
   weights, then Verilog.
4. **Ideas to push beyond the record:** tested in **section 10** (notebooks 06–09). Training longer,
   recent-data weighting, a slow high-pass, a Kalman read-out, drift tracking, electrode dropout, a bigger
   network and the cascade bank do **not** help GamAM. Combining GamAM with a recurrent network helps (+0.03), and
   plain averaging beats a joint read-out. Still open: spike-rate and sparsity penalties so the SNN half
   costs less power.

### Honest caveats
- These are **floating-point** results. The circuit will be lower until quantisation is tuned.
- Test numbers were looked at (allowed by the rules), but every **choice** was made on validation.
- The GRU and MLP are stand-ins: the circuit needs their hardware forms (SNN, GamAM with power-of-two weights).

## 10. Can we do better? Error analysis and 8 ideas, tested (notebooks 06–09)

### 10.1 How "better" is measured

- **The score:** R² (section 2): 1 − (squared error ÷ how much the velocity moves). 1 = perfect, 0 = guessing
  the average.
- **Three exams:** the training block is the *textbook*, validation the *practice exam*, test the *final exam*.
  Every choice is made on the practice exam; the final exam is taken **once**, at the end (notebook 09).
- **Seeds:** the same recipe trained from two random starts gives different scores. For GamAM the two seeds
  differ by **0.011** on the mean and by **0.03** on 20170131, the smallest session. So every configuration is
  trained twice and averaged.
- **Keep rule:** an idea is kept only if the mean validation gain is **≥ 0.01**, or **≥ 0.005 and positive in all
  three sessions**. Smaller gains are noise.

### 10.2 Error analysis (notebook 06): where does GamAM go wrong?

The reference R0 (GamAM, train block only) scores val 0.726 / test 0.680 with seed 0.

| Question | Answer | Consequence |
|---|---|---|
| Too small or offset? | best gain 0.89–1.05, fixing it adds +0.0035; offsets are < 1 % of the error | no gain or offset fix needed |
| Slow or fast movement? | the fastest 40 % of bins carry **94 %** of the error; at top speed the decoder reaches only 77–83 % of the true speed | the decoder is unsure when it matters, and plays safe |
| Late? | best shift −4 / +16 / 0 ms; on time at movement starts (20 ms late in 20160630) | no delay to fix |
| Jitter or wander? | about 30 % of the error power is above 2 Hz, but the **best possible** output filter (even one that sees the future) adds only **+0.027** | output filters (smoothing, Kalman, high-pass) can add little |
| Drift? | flat within validation; only 0–2 of ~90 electrodes change their rate more than 2× by the test block | little signal drift to fix |
| Why is test lower? | in the test block the monkey **moves less** (velocity variance 0.70–1.0× of validation) while the error stays the same size (0.86–1.06×) | R² falls because the "denominator" shrinks, not because the decoder breaks |

### 10.3 The ideas tested on GamAM (notebook 07, validation, 2 seeds)

Reference R0: mean validation R² **0.7314**.

| Idea | Gain | Verdict |
|---|---|---|
| 1. Recent-data weighting (newest training data counts 4×) | −0.0025 | drop |
| 2. Drift-tracking inputs (≈16 s or ≈65 s running mean removed) | −0.0047 / −0.0051 | drop |
| 4. Multi-speed read-out (h plus 2 slower copies) | +0.0024 | drop (noise) |
| 4. Slow high-pass on the output (k = 12) | +0.0014 | drop |
| 5. Kalman read-out (first grid / gentle grid) | −0.0099 / +0.0010 | drop |
| 5'. Plain output smoothing (k = 1) | +0.0012 | drop |
| 6. 20 epochs / bigger network (P = 32, 128-64) | −0.0092 / −0.0068 | drop: peaks at epoch 4–5, then overfits |
| 7. Electrode dropout (p = 0.15) | −0.0094 | drop |
| 8. Cascade (gamma) filter bank | +0.0015 | drop (+0.016 / −0.018 between sessions: noise) |

**Nothing passed.** This is what the error analysis predicted. The GamAM decoder is limited by the *information
in the spikes during fast movements*, not by drift, delay, offsets, training length or size. Tricks at the input
or output cannot add information that is not there. The Kalman filter even hurt at first, because the decoder's
errors are slow (correlated), not the independent noise a Kalman filter assumes, so it only added delay.

### 10.4 The GRU trained longer, and combining GamAM with the GRU (notebook 08)

| Experiment | val R² (2 seeds) | Verdict |
|---|---|---|
| GRU, 3000 steps (same as notebook 03) | 0.7086 | reference |
| 6. GRU, 6000 steps | 0.6898 (−0.019, worse in every session) | drop: overfits |
| GamAM alone | 0.7314 | reference |
| 3a. GamAM + GRU, **average** $\lambda \hat v_{GamAM} + (1-\lambda)\hat v_{GRU}$ | **0.7609 (+0.030)** | **KEEP**: positive in all sessions |
| 3b. GamAM + GRU, one **joint read-out** on all 144 hidden signals | 0.7583 (+0.027) | KEEP vs GamAM, but **not better than the average** (−0.003) |

- **Combining two different decoders is the only idea that works**, and it works well (+0.03, as much as retraining
  on train + validation). A filter-bank MLP and a recurrent network make different mistakes, and averaging cancels
  part of them. GamAM gets 50–70 % of the weight.
- The joint read-out loses to the plain average because it is fitted on the training block, which both networks have
  already learned: their hidden signals look more reliable there than on new data. λ is chosen on validation, which
  neither network has seen. The average is also the cheaper circuit (one extra weight per session).

### 10.5 The final exam (notebook 09: retrained on train + validation, scored once on test)

| Model | test R² (2 seeds) | gain |
|---|---|---|
| GamAM, train only | 0.679 | – |
| GamAM, train + val | 0.726 | **+0.047** from retraining |
| GRU, train + val | 0.694 | |
| **GamAM + GRU, averaged** | **0.750** (seeds 0.756 / 0.745) | **+0.024**, positive in all sessions |
| GamAM + GRU, joint read-out | 0.745 | −0.005 vs the average |
| notebook 05 M: MLP + GRU (MLP not buildable) | 0.757 | |
| leaderboard record (integer circuit) | 0.761 | |

Validation predicted test correctly: what it kept helped, and what it dropped lost on test too.

### 10.6 What this means for the design

1. **The plan stays: GamAM first, then a spiking recurrent half.** GamAM alone, retrained on train + validation,
   gives 0.726. Adding a recurrent decoder and **averaging** the two outputs (one weight λ per session) gives 0.750.
   Use the **average, not a joint read-out**: it scores higher and is the cheaper circuit.
2. **Skip the tweaks.** Drift tracking, recent-data weighting, Kalman/high-pass/smoothing read-outs, electrode
   dropout, longer training and a bigger network were all tested and give nothing. That saves design effort and
   power.
3. **Where the next gains are:** the error lives in **fast movements** (94 % of it). To beat 0.772 the decoders must
   follow fast movements better: a stronger recurrent/spiking half, a third *different* ensemble member, or better
   use of the training data. Not more filtering.
4. **Caveat:** floating point. The integer circuit will lose a little until quantisation is tuned, so a float score
   of about 0.75 means the circuit will probably land just under the record; beating it needs a better float model
   first.
