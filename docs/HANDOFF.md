# From an ML idea to a chip: who does what

The lab is built so that ML people never need chip tools. This page says where the ML work stops, what to hand
over, and what the hardware side then does.

## 1. What you can do with this lab alone (laptop or Google Colab)

| Step | Tool | Time |
|---|---|---|
| set up | `setup/setup.sh`, `setup/get_data.sh` | 5 minutes |
| build and train a model | your code, `neatkit.data.fair()` | minutes to an hour |
| score it fairly | `neatkit.metric.r2` on validation | seconds |
| estimate its power | `neatkit.work` counts → `neatkit.power.estimate` | seconds |
| compare with D2 and the records | `templates/compare.py`, `neatkit/power.py` | seconds |
| test once, at the end | `neatkit.data.final()` | minutes |

**Not possible here:** synthesis, place and route, the real power measurement, the Verilog simulation. Those need
the challenge's chip toolchain (Yosys, OpenROAD/LibreLane, OpenSTA, Verilator, the sky130 library) on Linux with
several GB of memory and hours per run.

## 2. What makes a model chip-friendly

| Rule | Why | Cheap way to meet it |
|---|---|---|
| causal: bin t uses only bins ≤ t | the chip runs live | leaky integrators, recurrent state |
| integers only at run time | no floating point on the chip | quantisation-aware training; shifts instead of multipliers (power-of-two weights) |
| one shared network for the 3 sessions | weights are wired into the logic | small per-session parts (input projection, read-out, biases) loaded at start, at most about 1024 words |
| little work per bin | energy is spent when registers change | zero weights the circuit skips (sparsity); send values only when they change (dead-bands); spikes |
| small | leakage grows with cells; limit 300 000 cells after layout | fewer, narrower registers; fewer nonzero hardwired weights |
| retrainable by the judges | they rerun your training on their computer | one script, fixed seeds, single thread, CPU, pinned versions |

The power numbers behind these rules: `neatkit/power.py` (estimator and the measured designs).

## 3. What to hand over

When a model looks good on validation **and** in the power estimate, the hardware person needs:

1. **The integer model in Python**: a function that turns a block of spikes into the chip's integer outputs, bin by
   bin, exactly as the circuit would compute (examples: `golden()` in `zoo/ml_approach/src/gamam_hw.py`,
   `M2.hidden_step` in `zoo/d2/pipeline/snn_m2.py`). This is the specification of the Verilog.
2. **The trained numbers** in a file (JSON or NPZ) with shapes and bit widths written down.
3. **The training script** that makes those numbers from the data folder, one command, deterministic.
4. **Your scores and work counts** (`results_local/<name>.json`).

If the model has the same structure as an existing circuit (D2's spiking groups and filter networks, or the GamAM
network) with new numbers, the existing generators turn it into Verilog with no circuit work:
`zoo/d2/docs/MODEL_CONTRACT.md` lists exactly what may change.

## 4. What the hardware side does (for reference)

1. Write or generate the Verilog from the integer model; simulate it against the Python model bit for bit
   (challenge: `tb/`, Verilator).
2. Synthesise and estimate power before layout (gate-level, first 100 bins of each session): hours.
3. Place and route with LibreLane, measure power after layout: the number that counts.
4. Package: `submission.json`, `rtl/`, `pipeline/`, `evaluate/subm.py --check`, public repository, e-mail to the
   organisers.

## 5. Environment

| Where | How | Note |
|---|---|---|
| Google Colab | `!git clone <repo>`, `%cd`, `!bash setup/setup.sh`, `!bash setup/get_data.sh` | uses Colab's numpy and torch: fine for exploring. For bit-exact reproduction run `setup/setup.sh --exact` and restart the session |
| Linux, macOS, Windows WSL | `bash setup/setup.sh` (makes `.venv` with the pins), `export PY=$PWD/.venv/bin/python` | Python 3.12; 8 GB of memory is enough for everything except D2's full pipeline (more than 3.5 GB for its filter-network training) |
| GPU | not needed | the models are small; the judges train on CPU, one thread |

Different processors (Intel vs AMD vs Apple) give slightly different trained weights with the same code. Compare
runs made on the same machine; the judges' own retraining acts like a new seed.
