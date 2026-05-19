import os
import logging
import time
from pathlib import Path
import pandas as pd

from ..AdaptiveReweigh import AdaptiveReweigh
from ..datasets import pretty_name
from ..helpers.plotting import plot_alpha_sensitivity

FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent.parent

logger = logging.getLogger(__name__)


def run_alpha_sweep(datasets, seeds, test_size, alphas):
    """For each dataset, run LR+Adaptive at each alpha across all seeds."""
    start = time.time()
    sweep_by_dataset = {}
    all_frames = []
    for ds in datasets:
        logger.info(f"::> alpha sweep on {ds} with alphas={alphas}")
        adap = AdaptiveReweigh(
            dataset=ds, seeds=seeds, test_size=test_size,
        )
        df = adap.alpha_sweep(alphas)
        sweep_by_dataset[pretty_name(ds)] = df
        all_frames.append(df)

    all_sweep = pd.concat(all_frames, ignore_index=True)

    results_dir = ROOT_DIR / 'results'
    artifacts_dir = ROOT_DIR / 'artifacts'
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    csv_path = results_dir / 'alpha_sweep.csv'
    all_sweep.to_csv(csv_path, index=False)
    logger.info(f"::> Saved {csv_path}")

    plot_alpha_sensitivity(sweep_by_dataset, artifacts_dir / 'alpha_sensitivity.png')
    logger.info(f"::> alpha sweep finished in {time.time() - start:.2f}s.\n\n")
    return all_sweep
