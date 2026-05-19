import os
import logging
import time
from pathlib import Path
import pandas as pd

from ..AdaptiveReweigh import AdaptiveReweigh
from ..Baselines import Baselines
from ..datasets import pretty_name
from ..helpers.plotting import plot_accuracy_vs_fairness, plot_fairness_gaps

FILE_DIR = Path(__file__).resolve().parent
ROOT_DIR = FILE_DIR.parent.parent

logger = logging.getLogger(__name__)


def _summarise(df):
    g = df.groupby(['dataset', 'method'])
    mean = g[['acc', 'disp_impact', 'disp_tpr', 'disp_tnr']].mean()
    std  = g[['acc', 'disp_impact', 'disp_tpr', 'disp_tnr']].std()
    out = mean.copy()
    for col in mean.columns:
        out[col] = mean[col].round(4).astype(str) + ' +/- ' + std[col].round(4).astype(str)
    order = ['LR', 'DT', 'KNN', 'LR+Adaptive']
    out = out.reset_index()
    out['method'] = pd.Categorical(out['method'], categories=order, ordered=True)
    return out.sort_values(['dataset', 'method']).reset_index(drop=True)


def run_main_comparison(datasets, seeds, test_size, alpha_per_dataset):
    """Run LR, DT, KNN, LR+Adaptive across the given datasets.

    datasets          : list[str] of dataset keys (e.g. ['bank_marketing', 'compas']).
    seeds             : list[int] random seeds for train/test split.
    test_size         : float, fraction held out.
    alpha_per_dataset : dict mapping dataset key -> alpha for adaptive reweighing.
    """
    start = time.time()
    frames = []
    for ds in datasets:
        logger.info(f"::> Main comparison on dataset: {ds}")
        base = Baselines(dataset=ds, seeds=seeds, test_size=test_size).load()
        adap = AdaptiveReweigh(
            dataset=ds, seeds=seeds, test_size=test_size,
            alpha=alpha_per_dataset.get(ds, 10.0),
        )
        adap.X, adap.y, adap.s = base.X, base.y, base.s

        df_base = base.run()
        df_adap = adap.run()
        frames.append(pd.concat([df_base, df_adap], ignore_index=True))

    all_results = pd.concat(frames, ignore_index=True)

    results_dir = ROOT_DIR / 'results'
    artifacts_dir = ROOT_DIR / 'artifacts'
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    raw_path = results_dir / 'raw_results.csv'
    all_results.to_csv(raw_path, index=False)
    logger.info(f"::> Saved {raw_path}")

    summary = _summarise(all_results)
    summary_csv = results_dir / 'summary_table.csv'
    summary.to_csv(summary_csv, index=False)
    logger.info(f"::> Saved {summary_csv}")

    print('\n=== LaTeX summary table ===')
    print(summary.to_latex(index=False))

    pretty_datasets = [pretty_name(d) for d in datasets]
    plot_accuracy_vs_fairness(all_results, pretty_datasets,
                              artifacts_dir / 'accuracy_vs_fairness.png')
    plot_fairness_gaps(all_results, pretty_datasets,
                       artifacts_dir / 'fairness_gaps.png')

    logger.info(f"::> Main comparison finished in {time.time() - start:.2f}s.\n\n")
    return all_results, summary
