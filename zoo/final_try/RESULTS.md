# ravi_Final_Try results (2026-12-19)

Protocol: settings chosen on the validation block with models trained on the training block only; the final models
trained on train + validation; the test block scored once (`pred_test.py`, `mix_test.py`). Spiking scores are of the
float network with integer weights (snn_train.py), members averaged; not yet the exported circuit model.

## Screening, 1000 steps, validation (members averaged)
| run | val | | run | val |
|---|---|---|---|---|
| Hyper Grey recipe 3×80 (aug 0.3, recency 120k) | 0.7326 | | 3×128 | 0.7435 |
| no aug | 0.7365 | | 3×128 aug 0.15 | **0.7459** |
| no recency | 0.7295 | | 3×128 no aug | 0.7441 |
| aug 0.5 | 0.7255 | | 3×192 | 0.7424 |
| speed weighting | 0.7261 | | 5×80 | 0.7398 |
| channel dropout 0.1 | 0.6962 | | k1 3,5,7 | 0.7312 |

## Full length (3000 steps), validation, trained on the training block
| run | spiking alone | 50/50 with our GamAM (0.7515 alone) |
|---|---|---|
| Hyper Grey recipe 3×80 | 0.7556 | 0.7820 |
| 3×128 aug 0.15, seeds 801–803 | 0.7584 | 0.7850 |
| 3×128 aug 0.15, seeds 811–813 | 0.7537 | 0.7827 |

## Test, once (trained on train + validation)
| run | spiking alone | + our GamAM 50/50 | + our GamAM + J.d'Arc (thirds) |
|---|---|---|---|
| Hyper Grey recipe 3×80 | 0.7351 | 0.7657 | 0.7744 |
| 3×128 aug 0.15, A | 0.7429 | 0.7687 | 0.7758 |
| 3×128 aug 0.15, B | 0.7445 | 0.7692 | **0.7766** (0.834 / 0.702 / 0.793) |
References: J.d'Arc + masiha_1 + our GamAM 0.7728; Hyper Grey 3 chip 0.7773.

## Session 0630 (analysis_0630.py, lag_check.py, lead_fix.py, ahead_readout.py)
- x axis 0.616 vs y 0.788 on test, low from the first window.
- Movements shrink and slow down: x spread 0.327 → 0.274, median speed 0.103 → 0.040 (train → test); spikes 5.49 → 4.88 per bin.
- Prediction 16 ms late in 0630 only (validation and test). Lead correction and an anticipating read-out, chosen on
  validation, give nothing: the lag comes from smoothing a noisy input.
