# The model contract: what the chip can run

D2 is not a free-form neural network. Every number the pipeline produces ends up in a fixed circuit, and the chip
computes with integers, bit for bit as the Python models in `pipeline/` do. This page says what a training change may
alter freely, what is generated automatically, and what needs circuit (RTL) work.

## 1. The three parts and their files

`pipeline/run_pipeline.sh train <data>` writes, in its models folder:

| File | Contents | Where it goes in the chip |
|---|---|---|
| `raw/model.pt` | the three spiking groups after training (PyTorch) | input of the refinement and the read-out fit |
| `fb_net.npz`, `fb_net_alt.npz` | the two filter networks after training | input of the read-out fit |
| `fb.npz` | both filter networks as the chip uses them, and per session the read-out | hardwired tables (`W1`, `W2`) and the configuration image (the rest) |
| `<session>/model.npz` | the spiking part as the chip uses it, and the session's read-out | hardwired tables (`W1`, `Wr`) and the configuration image (the rest) |

`pipeline/run_pipeline.sh generate <session>` turns these into `rtl/gen/<session>/` (Verilog constants and the
configuration image) and the session's output scaling in `submission.json`.

### `<session>/model.npz` (spiking part, D2 values)

| Field | Shape | Meaning and limits |
|---|---|---|
| `W1` | 96 × 240, int | input weights, electrode → neuron; multiples of 8 in −120..120; the same for all sessions (hardwired) |
| `Wr` | 240 × 240, int | recurrent weights; block-diagonal (3 groups of 80); multiples of 8; hardwired |
| `B` | 240, int8 | bias per neuron, −126..126; per session (loaded) |
| `W2` | 2 × 240 × 2 | read-out weights of two spike traces, 12-bit; per session (loaded) |
| `k1` | 240 | leak shift per neuron (4, 5, 6 for the three groups): v ← v − (v >> k1) each bin |
| `k2`, `s2`, `hp`, `Q` | | read-out trace leaks (3, 5), shifts, high-pass shift (11), output shifts |
| `v_bits`, `w_bits` | | 14-bit membranes (lower clamp at −8192), 12-bit read-out weights |
| `a`, `b` | 2 | final affine scaling (goes to `submission.json`) |

Neuron rule, per 4 ms bin (`pipeline/snn_m2.py`, class `M2`): add the input weight row of every electrode that fired,
add the bias, leak, fire if v ≥ 256 (then v ← 0), then add the recurrent row of every neuron that fired.

### `fb.npz` (filter networks)

| Field | Shape | Meaning |
|---|---|---|
| `W1`, `W1_alt` | 80 × 96 | first hidden layer of each network (powers of two); hardwired |
| `W2`, `W2_alt` | 96 × 48 | second hidden layer; hardwired |
| `<session>__Win`, `__Win_alt` | 96 × 20 | input projection, 4-bit; per session (loaded) |
| `<session>__V` | 3 × 96 × 2 | read-out weights of the filter features; per session |
| `<session>__Q`, `__a` | 2 | output shifts and scaling |

Filter path: 96 electrodes → 20 projections (4-bit) → 5 leaky filters each (shifts 3, 4, 5, 6, 8) → 4 views
(80 features, dead-bands 2, 2, 1, 2) → 96 → 48 → read-out. Model: `pipeline/fbs_int.py`.

## 2. What you can change, and what it costs

| Change | Needs RTL work? | Notes |
|---|---|---|
| Weight values, sparsity, losses, augmentation, steps, learning rates, seeds | **No** | flows to the chip through `generate`. Keep weights on the grid (multiples of 8 for `W1`, `Wr`). |
| Read-out fit settings (`pipeline/fit.py`, `pipeline/recipe.py`) | **No** | must stay within the bit widths above; `fit.py` checks the bounds |
| Neurons per group (`NEAT_H`, a multiple of 12) | **No**, regenerated | the configuration image grows about 2.25 words per neuron (limit 1024 words: 540 at 240, 648 at 288); cells and power grow |
| Switching neurons off (`PRUNE_WEAK`) | **No** | removed neurons disappear from the circuit |
| Filter sparsity (`FB_SPARS`) | **No** | zero weights simplify the hardwired tables |
| Number of groups, leak shifts per group | regenerated (`neat_config.vh`) | untested beyond 3 groups |
| A different neuron model (new nonlinearity, more state, multiplications) | **Yes** | the neuron is a 14-bit adder with a shift leak; anything else is circuit work |
| Filter network shapes, numbers of views or filters | **Yes** (and the generator) | `neat_fb.v` has these sizes as parameters, but they are untested |
| Floating-point anything at run time | **Not possible** | the chip has no floating point |

## 3. Power: what moves it

Estimate before layout for D2: about 2.76 µW (official measurement after layout typically 1.5 to 1.9 times more;
limit 10 µW; MASIHA's record 5.20 µW).

| Part of the chip | Share | Moved by |
|---|---|---|
| Spiking groups | about 45 % | membrane updates (nonzero weights × events and spikes), row cycles, live neurons |
| Filter networks | about 54 % | mostly fixed work every bin, whatever the spikes |
| Read-out | about 1 % | |
| Leakage (inside the above) | about 31 % | number of cells only |

`tools/power_proxy.py` counts the spiking groups' work in software (D2: 1307 membrane updates and 18.5 row cycles
per bin on validation). It is a guide, not a measurement: it does not see the filter networks or leakage. Only the
challenge's power estimate gives microwatts.

Rule of thumb from our tests: in the spiking part, −10 % membrane updates gave about −3 % chip power.

## 4. The accuracy rules

- Develop on `data/trainonly` and compare on the real validation block (`scripts/fair_eval.sh`).
- Score the test block once per final candidate (`scripts/final_test.sh`). The organisers retrain the pipeline on
  their computer, so only what the pipeline code does counts, not a saved checkpoint.
- A difference under about 0.002 on validation is noise for one seed; the spread between seeds of one recipe is
  about 0.01 on test.
- Validation has understated the test cost of power cuts before (D2: −0.0007 on validation, −0.0036 on test).
