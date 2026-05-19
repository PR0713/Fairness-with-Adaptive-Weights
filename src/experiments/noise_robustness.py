import os
import logging
import time
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from ..datasets import get_loader, pretty_name
from ..methods import get_factory, adaptive_reweigh_fit, lr_factory
from ..helpers.metrics import fairness_metrics
from ..helpers.noise import inject_noise
from ..helpers.plotting import plot_noise_robustness

FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent.parent

logger = logging.getLogger(__name__)

ALL_METHODS = ['LR', 'DT', 'KNN', 'LR+Adaptive']


def _train_eval(method, X_tr, y_tr, s_tr, X_te, y_te, s_te, alpha):
    if method == 'LR+Adaptive':
        clf, _, _ = adaptive_reweigh_fit(X_tr, y_tr, s_tr,
                                         base_factory=lr_factory, alpha=alpha)
    else:
        clf = get_factory(method)()
        clf.fit(X_tr, y_tr)
    y_hat = clf.predict(X_te)
    return fairness_metrics(y_te, y_hat, s_te)


def run_noise_robustness(datasets, seeds, test_size, noise_ratios, alpha=10.0):
    """For each dataset, sweep label-noise ratios; train all 4 methods at each."""
    start = time.time()
    frames = []
    for ds in datasets:
        logger.info(f"::> noise robustness on {ds} with ratios={noise_ratios}")
        X, y, s = get_loader(ds)()
        dataset_label = pretty_name(ds)
        for noise in noise_ratios:
            for seed in seeds:
                X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
                    X, y, s, test_size=test_size, random_state=seed, stratify=y,
                )
                y_tr_noisy = inject_noise(y_tr, noise, s_tr, seed=seed) if noise > 0 else y_tr
                for m in ALL_METHODS:
                    metrics = _train_eval(m, X_tr, y_tr_noisy, s_tr,
                                          X_te, y_te, s_te, alpha=alpha)
                    metrics.update({
                        'noise'  : noise,
                        'method' : m,
                        'seed'   : seed,
                        'dataset': dataset_label,
                    })
                    frames.append(metrics)
            print(f'  {dataset_label} | noise={noise:.0%} done')

    noise_all = pd.DataFrame(frames)

    results_dir = ROOT_DIR / 'results'
    artifacts_dir = ROOT_DIR / 'artifacts'
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    csv_path = results_dir / 'noise_robustness.csv'
    noise_all.to_csv(csv_path, index=False)
    logger.info(f"::> Saved {csv_path}")

    pretty_datasets = [pretty_name(d) for d in datasets]
    plot_noise_robustness(noise_all, pretty_datasets,
                          artifacts_dir / 'noise_robustness.png')
    logger.info(f"::> noise robustness finished in {time.time() - start:.2f}s.\n\n")
    return noise_all
