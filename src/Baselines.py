import time
import logging
import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from .datasets import get_loader, pretty_name
from .methods import get_factory
from .helpers.metrics import fairness_metrics

FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent

logger = logging.getLogger(__name__)


class Baselines:
    """Vanilla classifier baselines: Logistic Regression, Decision Tree, K-Nearest Neighbours."""

    BASELINE_METHODS = ['LR', 'DT', 'KNN']

    def __init__(self, dataset, seeds, test_size):
        self.dataset = dataset
        self.seeds = list(seeds)
        self.test_size = float(test_size)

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

    def _fit_predict(self, method, X_tr, y_tr, s_tr, X_te):
        factory = get_factory(method)
        clf = factory()
        clf.fit(X_tr, y_tr)
        return clf.predict(X_te)

    def run(self, methods=None):
        if self.X is None:
            self.load()
        methods = methods or self.BASELINE_METHODS

        dataset_label = pretty_name(self.dataset)
        rows = []
        global_start = time.time()
        for seed in self.seeds:
            X_tr, X_te, y_tr, y_te, s_tr, s_te = train_test_split(
                self.X, self.y, self.s, test_size=self.test_size,
                random_state=seed, stratify=self.y,
            )
            for m in methods:
                y_hat = self._fit_predict(m, X_tr, y_tr, s_tr, X_te)
                metrics = fairness_metrics(y_te, y_hat, s_te)
                metrics.update({'dataset': dataset_label, 'method': m, 'seed': seed})
                rows.append(metrics)
                print(f'{dataset_label:15s} | seed={seed} | {m:14s} '
                      f'acc={metrics["acc"]:.4f}  DI={metrics["disp_impact"]:.4f}  '
                      f'dTPR={metrics["disp_tpr"]:.4f}  dTNR={metrics["disp_tnr"]:.4f}')
        logger.info(f"::> Baselines done in {time.time() - global_start:.2f}s.")
        return pd.DataFrame(rows)
