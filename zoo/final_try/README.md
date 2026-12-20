# ravi_Final_Try: pushing the spiking decoder towards R² 0.80

Experiments only (not a submission). Started 2026-12-19.

## Taken from others (Apache-2.0)
`pipeline/snn_train.py`, `snn_m2.py`, `warm_grid8.py`, `export.py`, `fit.py`, `recipe.py`: Hyper Grey's pipeline,
commit fe948f3 of github.com/Pulkit-10-0/hyper-grey-neat (licence in `pipeline/LICENSE.hypergrey`), itself built on
Akshobhya's and smallwave's SNN-FB, MASIHA's hybrid and J.d'Arc's GamAM-MLP. Changes of ours are marked in the files.

## Rules kept
Training on the training block only while choosing settings (score: validation block); the final model on train +
validation; the test block scored once at the end. No test data in any training.
