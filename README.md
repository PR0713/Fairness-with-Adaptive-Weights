# Fairness with Adaptive Weights

Modular reproduction of **Chai & Wang, ICML 2022 — "Fairness with Adaptive Weights"** on the **Bank Marketing** (UCI #222) and **COMPAS** (ProPublica) datasets.

The pipeline runs three experiments end-to-end:
1. **Main comparison** — Logistic Regression, Decision Tree, K-Nearest Neighbours, and LR + Adaptive Reweighing across 5 random seeds.
2. **α-sensitivity sweep** — how the adaptive method's accuracy / disparate-FPR change with the regulariser α.
3. **Noise robustness** — group-dependent label-flip noise injected at 0–30 %, all four methods compared.

The full exploratory work lives in [experiments/fairness_adaptive_weights_nb2_final.ipynb](experiments/fairness_adaptive_weights_nb2_final.ipynb); the `src/` package is the modular refactor of that notebook.

---

## 1. Repository layout

```
.
├── main.py                       # CLI entry-point — reads .env, dispatches experiment
├── .env.example                  # all configuration knobs (copy to .env)
├── requirements.txt
├── src/
│   ├── AdaptiveReweigh.py        # the paper's method (Algorithm 1 wrapped as a class)
│   ├── Baselines.py              # LR / DT / KNN baseline runner
│   ├── datasets/
│   │   ├── bank_marketing.py     # UCI #222 loader
│   │   └── compas.py             # ProPublica COMPAS loader
│   ├── methods/
│   │   ├── weight_solver.py      # closed-form solver for Theorem 3.1
│   │   ├── adaptive_reweigh.py   # Algorithm 1 (per-sample log-loss → reweigh → refit loop)
│   │   └── classifiers.py        # sklearn classifier factories
│   ├── experiments/
│   │   ├── main_comparison.py    # 4-method × N-seed comparison + summary table + plots
│   │   ├── alpha_sweep.py        # α sensitivity of LR + Adaptive
│   │   └── noise_robustness.py   # label-noise sweep across all 4 methods
│   └── helpers/
│       ├── metrics.py            # accuracy, disparate impact, disparate TPR, disparate TNR
│       ├── noise.py              # group-dependent label flip
│       └── plotting.py           # all four figures
├── experiments/                  # original notebook (untouched, source of truth)
├── data/                         # local data dumps (not used at runtime — see §3)
├── info/                         # paper PDF
├── results/                      # CSVs written by main.py
├── artifacts/                    # PNGs written by main.py
└── logs/                         # per-run log files
```

---

## 2. Installation

```bash
# 1. (recommended) create a fresh virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. copy the example config — edit if you want different defaults
cp .env.example .env
```

Dependencies (all pinned-free, latest compatible versions): `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `ucimlrepo`, `python-dotenv`.

---

## 3. Datasets

Both loaders fetch data online, so no manual download is needed:

| Dataset key       | Source                                                  | Sensitive attribute              | Target                              |
|-------------------|---------------------------------------------------------|----------------------------------|-------------------------------------|
| `bank_marketing`  | `ucimlrepo.fetch_ucirepo(id=222)`                       | `age > 25` (majority) vs `≤ 25`  | term deposit subscription (yes/no)  |
| `compas`          | ProPublica `compas-scores-two-years.csv` (GitHub raw)   | Caucasian (1) vs African-American (0) | two-year recidivism (yes/no)  |

Preprocessing follows the paper / standard fairness literature: drop the `duration` column from Bank Marketing (it leaks the target), filter COMPAS to the Zafar-et-al. 2017 cohort, one-hot encode categoricals, and `StandardScaler`-normalise.

The `data/` folder contains a raw UCI dump but is **not** used by the pipeline — it's just a backup. The loaders fetch fresh data each run.

---

## 4. Configuration (`.env`)

Every knob is set via `.env`. The example file ships with paper defaults; only edit what you want to change.

| Variable          | Default                                       | Purpose                                                       |
|-------------------|-----------------------------------------------|---------------------------------------------------------------|
| `DATASETS`        | `bank_marketing,compas`                      | Comma-separated list of dataset keys to run.                  |
| `SEEDS`           | `0,1,2,3,4`                                   | Random seeds for the train/test split (one trial per seed).   |
| `TEST_SIZE`       | `0.2`                                         | Held-out fraction (stratified on the label).                  |
| `EXPERIMENT`      | `main`                                        | Which experiment to run: `main` / `alpha_sweep` / `noise` / `all`. |
| `ALPHA_BANK`      | `10.0`                                        | Adaptive-reweighing α for Bank Marketing in the main experiment. |
| `ALPHA_COMPAS`    | `5.0`                                         | Adaptive-reweighing α for COMPAS in the main experiment.      |
| `ALPHAS_SWEEP`    | `0.1,0.5,1.0,2.0,5.0,10.0,20.0,50.0`          | List of α values for the sensitivity sweep.                   |
| `NOISE_RATIOS`    | `0.0,0.05,0.1,0.15,0.2,0.25,0.3`              | Label-flip ratios for the noise experiment.                   |
| `NOISE_ALPHA`     | `10.0`                                        | α used by LR + Adaptive in the noise experiment.              |

---

## 5. Usage

All commands are run from the repository root. The behaviour is fully controlled by `.env` — re-export an env var inline to override for a single run.

### 5.1 Run the main 4-method comparison

```bash
EXPERIMENT=main python main.py
```

Produces:
- `results/raw_results.csv` — per-seed, per-method, per-dataset metrics.
- `results/summary_table.csv` — mean ± std table aggregated across seeds.
- LaTeX-formatted summary table printed to stdout (paste straight into a paper / report).
- `artifacts/accuracy_vs_fairness.png` — accuracy vs equal-opportunity-gap scatter.
- `artifacts/fairness_gaps.png` — grouped bar chart of all three fairness gaps.

### 5.2 Run the α-sensitivity sweep

```bash
EXPERIMENT=alpha_sweep python main.py
```

Produces:
- `results/alpha_sweep.csv` — per-(α, seed, dataset) metrics for LR + Adaptive only.
- `artifacts/alpha_sensitivity.png` — accuracy and disparate-FPR vs α (log scale), one column per dataset.

### 5.3 Run the noise robustness experiment

```bash
EXPERIMENT=noise python main.py
```

Produces:
- `results/noise_robustness.csv` — per-(noise, seed, method, dataset) metrics.
- `artifacts/noise_robustness.png` — 4 × N-dataset grid (accuracy + three fairness gaps vs noise %).

### 5.4 Run all three back-to-back

```bash
EXPERIMENT=all python main.py
```

### 5.5 Common overrides

```bash
# only COMPAS, 10 seeds
DATASETS=compas SEEDS=0,1,2,3,4,5,6,7,8,9 EXPERIMENT=main python main.py

# different α for Bank Marketing
ALPHA_BANK=2.0 EXPERIMENT=main python main.py

# finer α-sweep
ALPHAS_SWEEP=0.05,0.1,0.2,0.5,1,2,5,10,20,50,100 EXPERIMENT=alpha_sweep python main.py
```

---

## 6. Output files

Every run writes a fresh log to `logs/<unix-timestamp>.log` with pipeline configuration, per-stage timing, and per-trial metric printouts. CSVs in `results/` and PNGs in `artifacts/` are overwritten on each run.

All three output folders (`results/`, `artifacts/`, `logs/`) are git-ignored — they're regenerated by `main.py`.

---

## 7. Reusing the modules programmatically

Each piece is importable on its own if you want to use it from a notebook or script:

```python
from src.datasets import load_bank_marketing, load_compas
from src.methods import adaptive_reweigh_fit, lr_factory, solve_subgroup_weights
from src.helpers import fairness_metrics, inject_noise

X, y, s = load_bank_marketing()
clf, weights, history = adaptive_reweigh_fit(X, y, s, base_factory=lr_factory, alpha=10.0)
```

Or run the experiments directly:

```python
from src.experiments import run_main_comparison

run_main_comparison(
    datasets=['bank_marketing', 'compas'],
    seeds=[0, 1, 2, 3, 4],
    test_size=0.2,
    alpha_per_dataset={'bank_marketing': 10.0, 'compas': 5.0},
)
```

---

## 8. Paper reference

> Chai, J. & Wang, X. (2022). **Fairness with Adaptive Weights.** *International Conference on Machine Learning (ICML)*.

The PDF is in [info/Reweighting_Paper_1.pdf](info/Reweighting_Paper_1.pdf).
