# KT Fairness

Behavioral Fairness in Deep Knowledge Tracing: A Multi-Dimensional Analysis with Calibration and Confound Control.

## Installation

```bash
pip install -r requirements.txt
```

## Datasets

Datasets are not included in this repository due to size. Download them separately and place under `Datasets/`:

| Dataset | Source | Students |
|---------|--------|----------|
| ASSIST2009 | [ASSISTments](https://sites.google.com/site/assistmentsdata/) | ~4K |
| EdNet | [EdNet](https://github.com/riiid/ednet) | ~5K |
| junyi | [Junyi Academy](https://github.com/junyiacademy/junyi-dataset) | ~191K |

Expected directory structure:
```
Datasets/
├── ASSIST2009/
│   ├── train_test/train_all_feature.txt, test_all_feature.txt
│   ├── graph/ques_skill.csv, ques_hierarchy.csv
│   └── encode/
├── EdNet/
│   ├── train_test/
│   ├── graph/
│   └── encode/
└── junyi/
    ├── train_test/
    └── graph/
```

## Project Structure

```
├── ms_kt_opt/          # Core library (models, data loading, metrics, IRT, BKT)
├── scripts/            # Experiment scripts
├── tools/              # Figure generation and utilities
├── results/            # Pre-computed experiment results (JSON)
│   ├── fairness/       # Full fairness + 5-fold CV results
│   ├── mitigation/     # Mitigation method results
│   ├── statistical/    # Significance tests + power analysis
│   ├── confound/       # Confound control + root cause analysis
│   └── robustness/     # Robustness checks + BKT comparison
├── figures/            # Paper figures
└── paper/              # Paper draft
```

## Reproducing Experiments

All experiment scripts are in `scripts/`. They write results to `results/` subdirectories.

```bash
# Full fairness analysis (all models, all dimensions)
python scripts/run_full_fairness.py --dataset ASSIST2009

# 5-fold cross-validation fairness
python scripts/run_5fold_fairness.py --dataset ASSIST2009

# Controlled fairness (stratified by IRT theta)
python scripts/run_controlled_fairness_v2.py --dataset ASSIST2009

# Mitigation: IRT-adaptive reweighting
python scripts/run_mitigation_cv.py --dataset ASSIST2009

# Mitigation: adversarial debiasing
python scripts/run_adversarial_debiasing.py --dataset ASSIST2009

# Mitigation: fairness-constrained loss
python scripts/run_fairness_loss_mitigation.py --dataset ASSIST2009

# Mitigation: posthoc calibration
python scripts/run_posthoc_calibration.py --dataset ASSIST2009

# Statistical significance tests
python scripts/run_statistical_tests.py

# BKT fairness comparison
python scripts/run_bkt_fairness.py --dataset ASSIST2009

# Generate paper figures
python tools/generate_figures.py
```

## Core Library (`ms_kt_opt/`)

- `data.py` — Data loading (6-line format, KTDataset)
- `model.py` — KT models (DKT-LSTM, AKT, LPKT, SAINT, SAKT, GIKT, simpleKT)
- `train.py` — Training loop
- `metrics.py` — ECE, AUC gap, calibration fairness, bootstrap CI, permutation tests
- `irt.py` — IRT theta estimation (Rasch model)
- `bkt.py` — Bayesian Knowledge Tracing baseline

## License

MIT
