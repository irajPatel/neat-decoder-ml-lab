# GamAM-HW (work in progress)

A decoder of finger velocity from the spikes of 96 electrodes for the NEAT Open Hardware Challenge: a sky130
circuit at no more than 10 µW. **Status: the Verilog is the whole network (step 4 done, 2026-12-17).** The
model, its integer version and the files of the circuit are ready (step 0). The Verilog has the ports, the bin
protocol, the clock gating, the configuration store, the event sums (step 1), the filter bank with its 100 features
(step 2), the two layers of the trunk (step 3) and the read-out (step 4). Its outputs equal `golden()` bit for bit
(BIT-EXACT on 200 bins of each session). Not done yet: the whole-block and power-window simulations, the synthesis
view, place and route and the power. The licence and the team name are still open.

**Power estimate before place and route (2026-12-17): too high.**
- Method: synthesis only, 100 bins of each session's power window, `tb/power_estimate.sh`.
- Result: **11.0 µW**, before the clock tree, the wires and the hold cells.
- The same method reads J.d'Arc's chip 1.9× too low (3.36 µW, against its measured 6.37 µW); MASIHA reported 1.3×.
  So the real power is probably **14–21 µW, over the 10 µW limit**.
- Where it goes:

  | part | share |
  |---|---|
  | layer 1 | 58 % |
  | control and wiring | 25 % |
  | layer 2 | 15 % |
  | filter bank | 2 % |
  | leakage | 0.3 µW |

- **The circuit must be made lean before place and route.**
- Lean tests in Python (`PROJECT_LOG.md` item 36):
  - a smaller brain costs too much score;
  - "only what changed", with thresholds (2, 1), cuts the estimate to about 4.6 µW before P&R, for −0.002 alone and
    −0.0002 in the triad.
  - The circuit change is next.

## The network

Per 4 ms bin, for one session:

1. **Projection on the events** (per session, loaded through the configuration port): each active channel adds its
   20 weights (6-bit) to 20 sums. No multiplier.
2. **Filter bank** (shared): each sum is centred and runs through 5 leaky integrators, `S = S - (S >>> k) + z` with
   k = 3, 4, 5, 6, 8 (32 ms to 1 s). A right shift turns each into an 8-bit feature: 100 features.
3. **Trunk** (shared, fixed in the circuit): an MLP 100 → 96 → 48 with ReLU and power-of-two weights
   (0, ±1, ±2, ±4), so every product is a shift.
4. **Read-out** (per session, loaded): 48 → 2 with 8-bit weights. The host turns the two outputs into a velocity
   with the constants `a`, `b` of `submission.json`.

The exact integer arithmetic, the specification of the Verilog, is the docstring of
[`pipeline/gamam_hw.py`](pipeline/gamam_hw.py) and its function `golden()`.

## The pipeline

```bash
NEAT_PYTHON=.venv/bin/python ravi_gamam/pipeline/run_pipeline.sh all data/prepared   # train + rtl/gen, about 5 min
.venv/bin/python ravi_gamam/pipeline/score_model.py data/prepared --test             # R² of the integer model
.venv/bin/python ravi_gamam/pipeline/check_bitexact.py <session> data/prepared/<session>.npz <out.txt>
```

`train` uses only the training and validation blocks, one CPU thread and deterministic PyTorch: two runs write the
same `models/gamam_hw.json`. `generate` writes `rtl/gen/<session>/`: the image `neat_weights.hex` (428 words: the
projection, the centring, the read-out) and the shared `neat_config.vh` and `neat_weights.vh` (the same in the
three folders).

## The circuit (`rtl/`)

| file | block |
|---|---|
| `neat_decoder.v` | the top module: ports, the controller, clock enables, `clk_req`, the result registers |
| `neat_cfg.v` | the numbers of the session (428 words), in flip-flops, one clock gate per word |
| `neat_ev.v` | the event front end: each event adds its channel's 20 weights to 20 sums, in the edge that accepts it |
| `neat_fb.v` | the filter bank: per bin, z = acc·2^8 − beta, 100 leaky filters, 100 features of 8 bits (`neat_fb` → 20 × `neat_fch` → 5 × `neat_flt`) |
| `neat_trunk.v` | layers 1 and 2 (100 → 96 → 48): one input per cycle broadcast to all neurons, power-of-two weights fixed in the logic, one clock gate per neuron (open only for a non-zero weight and input) |
| `neat_ro.v` | the read-out (48 → 2): one H2 per cycle, two 8×9 multipliers; skip-zero: an accumulator is clocked only when H2 and its weight are not 0. Its accumulators are the outputs |
| `neat_icg.v` | the clock gate: the sky130 cell `dlclkp` under synthesis, its behaviour in simulation |

**Clocking.** Only two flip-flops run on `clk` itself: `en_q` (the core needs its clock) and `tick_q` (the tick,
held until the core takes it). Everything else sits behind one of 433 clock gates and gets a clock edge only when
it changes:
- The 428 configuration words get one edge each during the load and none while decoding.
- The 100 filters get one edge per bin, all together.
- Outside that cycle the filters see an event sum of 0 (operand isolation), so their adders do not switch with
  every event.

`clk_req` falls as soon as the result is out, and the testbench then stops the clock until the next bin.

**Timing of a bin (step 4).** Every event is accepted at the first edge it is offered: 2 cycles per event, the
protocol's minimum. After the tick: FILT (the filters update), 100 cycles of layer 1, 96 of layer 2, 48 of the
read-out, then OUT. The result comes 247 cycles (49.4 µs) after the tick, then the clock stops: 261 to 267 cycles per
bin on average over 200 test bins. Real time allows 20 000 cycles.

## Tests (`tb/`)

```bash
tb/run_rtl.sh ravi_gamam <session> data/streams/<session>/test_full.hex work/x 200      # protocol + real time
ravi_gamam/tb/run_probe.sh <session> 200 work/p                                           # + values inside
.venv/bin/python ravi_gamam/tb/check_probe.py <session> work/p                           # bit for bit vs golden()
ravi_gamam/tb/run_synth_view_local.sh <session> 200 work/s                                # synthesis view, local Yosys
```

`run_probe.sh` compiles the challenge's testbench with a probe module (`probe.v`). The probe writes the stored
configuration and, for every bin, the event sums, the centred sums z, the 100 filter registers and the 100 features.
`check_probe.py` compares them with the trained model and with `golden()`, and reports how many features change per
bin. The `tb/` files are tests only. They are not part of the circuit, and they write files, which Verilog under
`rtl/` may not do.

## Credits

The layout of the pipeline and the environment lines of `run_pipeline.sh` come from the challenge's starter design
(`submission_template/`). The network is the GamAM-style decoder studied in `ML_APPROACH/notebooks` (notebooks 03–09),
rearranged for hardware in notebook 10.

The Verilog is our own, written after studying the published entries (Apache-2.0):
- From the challenge's baseline (`submissions/baseline`): the clock gate model (`neat_icg.v` is adapted from its
  `neat_clkgate.v`), the always-on enable and tick registers, and one clock gate per configuration word.
- From J.d'Arc's GamAM-MLP (`submissions/jdarc_1`), a related network: clock gates placed directly on `clk`, the
  event sums done in the edge that accepts the event, and one module per filter channel.
- From smallwave's SNN-FB (`submissions/smallwave_2`, `rtl/hyb_fb.v`) and J.d'Arc: operand isolation of the
  filter input.
