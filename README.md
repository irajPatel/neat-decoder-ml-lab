# neat-decoder-ml-lab

**Find a better brain-signal decoder that is small enough to be a 10 µW chip.**

A monkey moves its finger while 96 electrodes in its motor cortex record. Every 4 ms the decoder gets 96 bits (which
electrodes fired) and must predict the finger's velocity. In the
[NEAT Open Hardware Challenge](https://github.com/neat-symposium/neat-open-hardware-challenge) the decoder must run
as a real chip (open sky130 process) at **at most 10 µW** and **300 000 cells**. The score is R² (higher is better).

This lab is for **ML people**: it holds every model we (team IrajPatel) tried, the numbers they got, and the tools to
build and judge **your own** model without any chip tools. You train, score and get a power estimate on a laptop
or in Google Colab; a hardware person turns the winner into a chip.

| Where things stand (December 2026) | R² (test) | Power |
|---|---|---|
| our submission D2 (Hyper Grey 3's circuit, trained sparse) | 0.7717 | 2.76 µW before layout (est.) |
| best claim on the board (Hyper Grey 3, in evaluation) | 0.7773 | about 3.15 µW before layout |
| confirmed record (MASIHA 3) | 0.7625 | 5.20 µW after layout |
| to set a new record | ≥ 0.773, or ≥ 0.7625 at ≤ 4.67 µW after layout | |

Our evidence says the data limits accuracy near 0.78 (`zoo/README.md`, section 5): the open question is a **different
model family** that reaches it with less work, or one that breaks it.

---

## Start in 3 steps

**Google Colab:** open `colab/quickstart.ipynb` (File → Open notebook → GitHub) and run it top to bottom.

**Your computer** (Linux, macOS, WSL; Python 3.12):

```bash
bash setup/setup.sh && export PY=$PWD/.venv/bin/python     # environment (pinned versions)
bash setup/get_data.sh                                     # data: 1.5 GB download once, then data/ is ready
$PY templates/my_model.py --name first_try                 # a first model: score + power estimate in minutes
```

Then copy `templates/my_model.py`, put your model into `build_and_fit()` and its chip cost into `chip_work()`, and
compare runs with `$PY templates/compare.py`.

---

## What is in the lab

```
neat-decoder-ml-lab/
├── README.md               this page
├── colab/quickstart.ipynb  the whole loop in one notebook
├── setup/                  setup.sh (laptop or Colab), get_data.sh, check_env.py
├── neatkit/                the shared toolkit for new models
│   ├── data.py             the three sessions with honest splits: fair() for development, final() for the end
│   ├── metric.py           the challenge's R²
│   ├── features.py         chip-friendly features (leaky integrators) and a ridge read-out
│   ├── work.py             counts the chip's work per bin: weight additions, values sent, neuron updates
│   └── power.py            power ESTIMATE from those counts, calibrated on 5 chips we measured (±3 %)
├── templates/              my_model.py (copy me), compare.py
├── zoo/                    every model we tried, runnable, with results; zoo/README.md is the catalogue
│   ├── ml_approach/        model study: 10 notebooks (linear → MLP, GRU, GamAM → integer chip model)
│   ├── gamam_lean_chip/    a complete chip made from a model (pipeline, Verilog, testbench)
│   ├── d2/                 our submitted design: pipeline, exact scorer, experiment scripts
│   ├── final_try/          ceiling test, spiking power lab, timing checks
│   └── triad_mix/          mixing decoders of several teams
├── docs/
│   ├── HANDOFF.md          rules for chip-friendly models; what ML hands to hardware; environments
│   └── PREVIOUS_KNOWLEDGE.md  the full history, in plain words, with every number
├── data_tools/             the organisers' data preparation scripts and make_trainonly.py
└── LICENSE, NOTICE, requirements.txt
```

## The power estimate: useful, but not the truth

`neatkit/power.py` turns work counts into microwatts using constants measured on our own chips (gate-level
estimates before layout). On those chips it lands within 3 % (`python -m neatkit.power`). But:

- it has only seen two circuit families (spiking groups as in D2, and a filter-bank network as in GamAM); a new kind
  of circuit can be off by a factor of 2;
- the official number is measured after layout, typically **1.3–1.9 ×** the estimate before layout;
- so use it to **rank ideas and drop hopeless ones early**. The real number needs synthesis and the challenge's
  power flow, done by the hardware side (`docs/HANDOFF.md`).

## Honest evaluation

- Develop with `data.fair()`: fit on the training block, score the validation block.
- Use `data.final()` (fit on training + validation, score test) **once per final candidate**. Never tune on it.
- One seed moves validation R² by about ±0.002 and test by up to ±0.005: a gain smaller than that is noise.
- The judges retrain your pipeline on their own computer; only what the code does counts.

## What we learned (short)

| Worked | Did not work |
|---|---|
| leaky-integrator features (cheapest memory on a chip) | Kalman filters, plain GRUs, bigger or longer-trained networks |
| a small non-linear network on them (+0.2 over linear) | drift removal, recency weighting, output smoothing or high-pass |
| mixing two different decoders (+0.02 to +0.03) | 12-bit neurons, firing penalties (weaker than sparsity) |
| sparse training: half the neuron updates for −0.002 to −0.004 | larger spiking groups: their extra power ate the gain |
| sending only values that changed (−59 % power on GamAM) | unlimited float networks: still below 0.78 |

Details and every number: `zoo/README.md` and `docs/PREVIOUS_KNOWLEDGE.md`.

## Ideas nobody has tried yet

1. Block-structured sparsity (whole electrode rows or neuron groups off) so the circuit can gate whole blocks.
2. Slow filters updated every few bins instead of every bin (multi-rate).
3. Distillation of a big float model (0.757 alone, 0.775 in mixes) into a chip-sized student.
4. Per-session weighting: session `indy_20160630_01` is always weakest (about 0.69) and pulls the mean down.
5. Learned (not random or magnitude) sparsity masks for the spiking part, which caused most of D2's accuracy loss.

## References

- J. Yik et al., "The neurobench framework for benchmarking neuromorphic computing algorithms and systems",
  *Nature Communications* 16, 1545 (2025): the R² metric.
- BioCAS 2024 Neural Decoding Grand Challenge, doi:10.1109/BioCAS61083.2024.10798373.
- J. E. O'Doherty, M. M. B. Cardoso, J. G. Makin, P. N. Sabes, "Nonhuman Primate Reaching with Multichannel
  Sensorimotor Cortex Electrophysiology", Zenodo 583331 (2017), CC-BY 4.0: the data.
- J. G. Makin et al., "Superior arm-movement decoding from cortex with a new, unsupervised-learning algorithm",
  *J. Neural Eng.* 15(2), 026010 (2018).
- NEAT Open Hardware Challenge: rules, data scripts, evaluation and leaderboard,
  github.com/neat-symposium/neat-open-hardware-challenge.

## Licence and credits

Apache License 2.0 (`LICENSE`); details of what came from whom in `NOTICE`. The lab builds on open work of other
teams of the challenge: **Hyper Grey** (D2's pipeline and circuit), **MASIHA** (spiking circuit, sparse training),
**J.d'Arc** (GamAM-MLP filter network), **Akshobhya** (spiking training recipe), **smallwave** (filter ROM columns),
**KS²** (firing-rate penalty), and the **NEAT organisers** (challenge, data preparation, evaluation). The recordings
are by O'Doherty, Cardoso, Makin and Sabes (CC-BY 4.0).
