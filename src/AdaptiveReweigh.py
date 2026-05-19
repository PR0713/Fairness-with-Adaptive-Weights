import time
import logging
import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from .datasets import get_loader, pretty_name
from .methods import adaptive_reweigh_fit, lr_factory
from .helpers.metrics import fairness_metrics

FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent

logger = logging.getLogger(__name__)


class AdaptiveReweigh:
    """The paper's method: Logistic Regression trained with adaptive sample weights
    that solve a per-subgroup constrained max problem (Theorem 3.1, Algorithm 1).
    """

    METHOD_NAME = 'LR+Adaptive'

    def __init__(self, dataset, seeds, test_size, alpha=10.0,
                 max_iter=15, tol=1e-3, base_factory=None):
        self.dataset = dataset
        self.seeds = list(seeds)
        self.test_size = float(test_size)
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.base_factory = base_factory or lr_factory

        self.X = None
        self.y = None
        self.s = None

    def load(self):
        st = time.time()
        loader = get_loader(self.dataset)
        self.X, self.y, self.s = loader()
        logger.info(
            f"::> Loaded {self.dataset}: X={self.X.shape}, "
            f"y mean={self.y.mean():.3f}, s mean={self.s.mean():.3f}. "
            f"Time taken: {time.time() - st:.2f}s."
        )
        return self

    def _fit_predict(self, X_tr, y_tr, s_tr, X_te, alpha):
        clf, _, _ = adaptive_reweigh_fit(
            X_tr, y_tr, s_tr,
            base_factory=self.base_factory,
            alpha=alpha,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        return clf.predict(X_te)

    def run(self, alpha=None):
        if self.X is None:
            self.load()
        a = float(alpha) if alpha is not None else self.alpha

        dataset_label = pretty_name(self.dataset)
        rows = []
        global_start = time.time()
        for seed in self.seeds:
            X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
                self.X, self.y, self.s, test_size=self.test_size,
                random_state=seed, stratify=self.y,
            )
            y_hat = self._fit_predict(X_tr, y_tr, s_tr, X_te, a)
            metrics = fairness_metrics(y_te, y_hat, s_te)
            metrics.update({
                'dataset': dataset_label,
                'method' : self.METHOD_NAME,
                'seed'   : seed,
                'alpha'  : a,
            })
            rows.append(metrics)
            print(f'{dataset_label:15s} | seed={seed} | {self.METHOD_NAME:14s} '
                  f'acc={metrics["acc"]:.4f}  DI={metrics["disp_impact"]:.4f}  '
                  f'dTPR={metrics["disp_tpr"]:.4f}  dTNR={metrics["disp_tnr"]:.4f}')
        logger.info(f"::> AdaptiveReweigh done in {time.time() - global_start:.2f}s.")
        return pd.DataFrame(rows)

    def alpha_sweep(self, alphas):
        """Run the full method across a list of alpha values, all seeds."""
        if self.X is None:
            self.load()
        frames = []
        for a in alphas:
            df = self.run(alpha=a)
            frames.append(df)
        return pd.concat(frames, ignore_index=True)
