# Fairness with Adaptive Weights

> A modular, reproducible implementation of **Chai & Wang (ICML 2022) — *Fairness with Adaptive Weights*** on the **Bank Marketing** (UCI #222) and **COMPAS** (ProPublica) classification tasks.

This repository accompanies a course-project reproduction of the paper. It provides (i) a clean re-implementation of the closed-form per-subgroup weight solver (Theorem 3.1) and the iterative training procedure (Algorithm 1), (ii) three pre-wired empirical studies — a main 4-method comparison, an α-sensitivity sweep, and a group-dependent label-noise robustness analysis — and (iii) a fully environment-variable–driven CLI so every figure and table in the report can be regenerated from a single command.

**Author.** Pranav Raghuram, IIT Madras (Foundations of Machine Learning bonus assignment).

---

## Table of contents
1. [Highlights](#1-highlights)
2. [Method recap](#2-method-recap)
3. [Datasets](#3-datasets)
4. [Repository layout](#4-repository-layout)
5. [Installation](#5-installation)
6. [Quickstart](#6-quickstart)
7. [Detailed usage](#7-detailed-usage)
8. [Outputs](#8-outputs)
9. [Programmatic API](#9-programmatic-api)
10. [Reproducibility checklist](#10-reproducibility-checklist)
11. [Citation](#11-citation)

---

## 1. Highlights

- **Faithful re-implementation.** Theorem 3.1 closed-form solver and Algorithm 1 iterative reweighing loop are implemented from the paper, with the same per-sample binary cross-entropy objective and the largest-subgroup-size constraint `c = max_k |G_k|`.
- **Two datasets, four methods, five seeds.** Bank Marketing (UCI #222) and COMPAS (ProPublica) × {LR, DT, KNN, LR + Adaptive} × seeds {0, 1, 2, 3, 4}, all in one command.
- **Three reproducible studies.** (a) Main fairness/accuracy comparison, (b) α-sensitivity (paper Figure 4 analogue), (c) group-dependent label-flip noise robustness (paper Figure 3 analogue).
- **Single-folder output.** Every CSV, every figure, and every per-run log is written under `results/`. Nothing leaks elsewhere.
- **Env-var-driven CLI.** All parameters (datasets, seeds, α values, noise grid, experiment selector) read from `.env`; no code edits required to sweep configurations.

---

## 2. Method recap

The paper proposes a sample-reweighing scheme that, given a base classifier $f_\theta$, alternates between two steps until convergence:

**(i) Per-subgroup weight update** — for each subgroup $G_k$ indexed by `(label, sensitive)`, solve

$$
\max_{w_{G_k}}\ \sum_{i\in G_k} w_i\,\ell_i\ -\ \alpha\,\|w_{G_k}\|_2^2
\quad
\text{s.t.}\ \sum_{i\in G_k} w_i = c,\ w_i \ge 0,
$$

where $\ell_i$ is the per-sample binary cross-entropy of $f_\theta$ on point $i$ and $c = \max_k |G_k|$. The paper's Theorem 3.1 gives this a one-shot closed-form solution in $\mathcal{O}(|G_k| \log |G_k|)$ via the threshold $\lambda^\star$. We implement it directly in [src/methods/weight_solver.py](src/methods/weight_solver.py).

**(ii) Reweighted refit** — refit $f_\theta$ on $(X, y)$ using the new sample weights. We use scikit-learn's `LogisticRegression(sample_weight=…)`.

Both steps are wrapped by [src/methods/adaptive_reweigh.py](src/methods/adaptive_reweigh.py) (Algorithm 1) with convergence on the relative L2 change in `w`.

**Evaluation metrics** ([src/helpers/metrics.py](src/helpers/metrics.py)):

| Metric              | Definition                                                  |
|---------------------|-------------------------------------------------------------|
| Accuracy            | $\Pr[\hat y = y]$                                           |
| Disparate Impact    | $\lvert \Pr[\hat y = 1\mid s=0] - \Pr[\hat y = 1\mid s=1]\rvert$ |
| Disparate TPR (Equal Opportunity gap) | $\lvert \text{TPR}_{s=0} - \text{TPR}_{s=1}\rvert$ |
| Disparate TNR (paired with TPR → Equalised Odds gap) | $\lvert \text{TNR}_{s=0} - \text{TNR}_{s=1}\rvert$ |

---

## 3. Datasets

Both loaders fetch data online at runtime — no manual download required.

| Key              | Source                                                  | n      | Sensitive attribute (s)                       | Target (y)                          |
|------------------|---------------------------------------------------------|--------|-----------------------------------------------|-------------------------------------|
| `bank_marketing` | `ucimlrepo.fetch_ucirepo(id=222)`                       | 7,842  | age > 25 (majority, s=1) vs age ≤ 25 (s=0)    | subscribed to term deposit (yes=1)  |
| `compas`         | ProPublica `compas-scores-two-years.csv` (GitHub raw)   | 5,278  | Caucasian (s=1) vs African-American (s=0)     | two-year recidivism (yes=1)         |

**Preprocessing.** Bank Marketing: drop the `duration` column (it leaks the target, per the dataset authors). COMPAS: apply the standard Zafar et al. (2017) filter (`|days_b_screening_arrest| ≤ 30`, `is_recid ≠ -1`, `c_charge_degree ≠ 'O'`, `score_text ≠ 'N/A'`), restrict to Caucasian + African-American. Both: one-hot encode remaining categoricals, then `StandardScaler`-normalise.

---

## 4. Repository layout

```
Fairness-with-Adaptive-Weights/
├── main.py                       # CLI entry-point — reads .env, dispatches experiment
├── .env.example                  # all configuration knobs (copy to .env)
├── requirements.txt
├── README.md
├── src/
│   ├── AdaptiveReweigh.py        # the paper's method (Algorithm 1) as a class
│   ├── Baselines.py              # LR / DT / KNN baseline runner as a class
│   ├── datasets/
│   │   ├── bank_marketing.py     # UCI #222 loader
│   │   └── compas.py             # ProPublica COMPAS loader
│   ├── methods/
│   │   ├── weight_solver.py      # Theorem 3.1 closed-form solver
│   │   ├── adaptive_reweigh.py   # Algorithm 1 reweigh → refit loop
│   │   └── classifiers.py        # sklearn classifier factories
│   ├── experiments/
│   │   ├── main_comparison.py    # 4-method × N-seed comparison + summary table + figures
│   │   ├── alpha_sweep.py        # α sensitivity of LR + Adaptive
│   │   └── noise_robustness.py   # label-noise sweep across all 4 methods
│   └── helpers/
│       ├── metrics.py            # accuracy, disparate impact / TPR / TNR
│       ├── noise.py              # group-dependent label flip
│       └── plotting.py           # all four figures
├── experiments/                  # original notebook (untouched, source of truth)
│   └── fairness_adaptive_weights_nb2_final.ipynb
├── data/                         # local UCI dump (not used at runtime — see §3)
├── info/                         # paper PDF
└── results/                      # *** every output lands here (auto-created) ***
    ├── raw_results.csv
    ├── summary_table.csv
    ├── alpha_sweep.csv
    ├── noise_robustness.csv
    ├── accuracy_vs_fairness.png
    ├── fairness_gaps.png
    ├── alpha_sensitivity.png
    ├── noise_robustness.png
    └── logs/<timestamp>.log
```

---

## 5. Installation

```bash
# 1. Clone
git clone <this-repo-url>
cd Fairness-with-Adaptive-Weights

# 2. (Recommended) create an isolated environment
python3 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy and (optionally) edit the configuration
cp .env.example .env
```

**Dependencies.** `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `ucimlrepo`, `python-dotenv`. Python 3.9+ recommended.

---

## 6. Quickstart

Reproduce the main result from a clean checkout:

```bash
EXPERIMENT=main python main.py
```

After ~2–4 minutes you'll have, under `results/`:

| File                              | Contents                                                        |
|-----------------------------------|-----------------------------------------------------------------|
| `raw_results.csv`                 | One row per (dataset, method, seed). All four metrics.          |
| `summary_table.csv`               | Mean ± std aggregated across seeds.                             |
| `accuracy_vs_fairness.png`        | Trade-off scatter (one panel per dataset).                      |
| `fairness_gaps.png`               | Grouped bar chart of all three fairness gaps.                   |

A LaTeX-formatted summary table is also printed to stdout.

---

## 7. Detailed usage

The four experiment modes are selected by setting `EXPERIMENT`. Everything else is configurable via `.env` (or one-shot env-var overrides on the command line).

### 7.1 `EXPERIMENT=main` — 4-method comparison

Runs LR, DT, KNN, LR + Adaptive on every dataset listed in `DATASETS`, repeated across `SEEDS`. Writes the four files above.

```bash
EXPERIMENT=main python main.py
```

### 7.2 `EXPERIMENT=alpha_sweep` — α sensitivity (paper Figure 4 analogue)

Sweeps the adaptive method's regulariser α across `ALPHAS_SWEEP`, all seeds, all datasets.

```bash
EXPERIMENT=alpha_sweep python main.py
```

Writes `results/alpha_sweep.csv` and `results/alpha_sensitivity.png`.

### 7.3 `EXPERIMENT=noise` — group-dependent label-noise robustness (paper Figure 3 analogue)

Flips a `NOISE_RATIOS` fraction of training labels independently inside each sensitive group, runs all four methods at each noise level.

```bash
EXPERIMENT=noise python main.py
```

Writes `results/noise_robustness.csv` and `results/noise_robustness.png`.

### 7.4 `EXPERIMENT=all` — everything end-to-end

Runs §7.1, §7.2, §7.3 in sequence.

```bash
EXPERIMENT=all python main.py
```

### 7.5 Configuration reference (`.env`)

| Variable          | Example default                                       | Purpose                                                            |
|-------------------|-------------------------------------------------------|--------------------------------------------------------------------|
| `DATASETS`        | `bank_marketing,compas`                               | Comma-separated dataset keys to evaluate.                          |
| `SEEDS`           | `0,1,2,3,4`                                           | Random seeds for stratified train/test split (one trial per seed). |
| `TEST_SIZE`       | `0.2`                                                 | Held-out fraction.                                                 |
| `EXPERIMENT`      | `main`                                                | `main` / `alpha_sweep` / `noise` / `all`.                          |
| `ALPHA_BANK`      | `10.0`                                                | Adaptive-reweigh α for Bank Marketing (main experiment).           |
| `ALPHA_COMPAS`    | `5.0`                                                 | Adaptive-reweigh α for COMPAS (main experiment).                   |
| `ALPHAS_SWEEP`    | `0.1,0.5,1.0,2.0,5.0,10.0,20.0,50.0`                  | α grid for the sensitivity sweep.                                  |
| `NOISE_RATIOS`    | `0.0,0.05,0.1,0.15,0.2,0.25,0.3`                      | Label-flip ratios for the noise experiment.                        |
| `NOISE_ALPHA`     | `10.0`                                                | α used by LR + Adaptive inside the noise experiment.               |

### 7.6 Common overrides

Any variable can be overridden inline without editing `.env`:

```bash
# Only COMPAS, ten seeds, main experiment
DATASETS=compas SEEDS=0,1,2,3,4,5,6,7,8,9 EXPERIMENT=main python main.py

# Different α for Bank Marketing
ALPHA_BANK=2.0 EXPERIMENT=main python main.py

# A finer α-sweep
ALPHAS_SWEEP=0.05,0.1,0.2,0.5,1,2,5,10,20,50,100 EXPERIMENT=alpha_sweep python main.py

# Stress-test noise robustness up to 45%
NOISE_RATIOS=0.0,0.1,0.2,0.3,0.4,0.45 EXPERIMENT=noise python main.py
```

---

## 8. Outputs

Every artefact lives under `results/`. The folder is auto-created on first run and is git-ignored.

```
results/
├── raw_results.csv            # main experiment, long format (seed × method × dataset)
├── summary_table.csv          # mean ± std aggregated by (dataset, method)
├── alpha_sweep.csv            # α sweep, long format
├── noise_robustness.csv       # noise sweep, long format
├── accuracy_vs_fairness.png   # main experiment scatter
├── fairness_gaps.png          # main experiment grouped bar
├── alpha_sensitivity.png      # 2-row grid: accuracy & disparate FPR vs α
├── noise_robustness.png       # 4-row grid: 4 metrics × N datasets
└── logs/
    └── <unix-timestamp>.log   # one file per `python main.py` invocation
```

CSV / PNG files are overwritten on each run; log files accumulate (each carries a Unix timestamp).

---

## 9. Programmatic API

Every component is importable; you can drop into a notebook and call pieces directly.

**Just the algorithm:**

```python
from src.methods import adaptive_reweigh_fit, lr_factory, solve_subgroup_weights
from src.datasets import load_bank_marketing
from src.helpers import fairness_metrics

X, y, s = load_bank_marketing()
clf, weights, history = adaptive_reweigh_fit(
    X, y, s, base_factory=lr_factory, alpha=10.0
)
print(fairness_metrics(y, clf.predict(X), s))
```

**Whole experiments:**

```python
from src.experiments import run_main_comparison, run_alpha_sweep, run_noise_robustness

run_main_comparison(
    datasets=['bank_marketing', 'compas'],
    seeds=[0, 1, 2, 3, 4],
    test_size=0.2,
    alpha_per_dataset={'bank_marketing': 10.0, 'compas': 5.0},
)

run_alpha_sweep(
    datasets=['compas'],
    seeds=[0, 1, 2, 3, 4],
    test_size=0.2,
    alphas=[0.1, 1.0, 10.0, 100.0],
)
```

---

## 10. Reproducibility checklist

- **Random seeds.** All randomness flows through `SEEDS` (train/test split + noise injection). With the default `SEEDS=0,1,2,3,4` runs are bit-identical across machines modulo BLAS non-determinism.
- **Data versioning.** Bank Marketing is pinned to UCI repo id 222. COMPAS is pulled from the ProPublica `compas-scores-two-years.csv` raw URL (commit-pinned upstream).
- **Hyperparameters.** Classifier factories are in [src/methods/classifiers.py](src/methods/classifiers.py); they match the notebook exactly (`LR`: `max_iter=1000, solver='liblinear'`; `DT`: `max_depth=8, min_samples_leaf=10, random_state=0`; `KNN`: `n_neighbors=15`). The adaptive-reweigh loop runs at most 15 iterations with relative-L2 tolerance `1e-3`.
- **Logging.** Each run writes pipeline configuration + per-stage timing to `results/logs/<timestamp>.log`.
- **Original notebook.** The exploratory work that this pipeline modularises is kept verbatim at [experiments/fairness_adaptive_weights_nb2_final.ipynb](experiments/fairness_adaptive_weights_nb2_final.ipynb) for cross-checking.

---

## 11. Citation

If you use this code or refer to the reproduction in your work, please cite the original paper:

```bibtex
@inproceedings{chai2022fairness,
  title     = {Fairness with Adaptive Weights},
  author    = {Chai, Junyi and Wang, Xiaoqian},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  year      = {2022}
}
```

The paper PDF is included at [info/Reweighting_Paper_1.pdf](info/Reweighting_Paper_1.pdf).
