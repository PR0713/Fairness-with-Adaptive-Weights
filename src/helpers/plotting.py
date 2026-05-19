import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


METHOD_ORDER = ['LR', 'DT', 'KNN', 'LR+Adaptive']

METHOD_STYLES = {
    'LR'          : dict(color='steelblue',   marker='o', ls='-',  label='LR (Baseline)'),
    'DT'          : dict(color='darkorange',  marker='s', ls='--', label='DT'),
    'KNN'         : dict(color='forestgreen', marker='^', ls=':',  label='KNN'),
    'LR+Adaptive' : dict(color='crimson',     marker='D', ls='-',  label='LR+Adaptive (Ours)'),
}

_MARKERS = {'LR': 'o', 'DT': 'D', 'KNN': '^', 'LR+Adaptive': '*'}
_COLORS  = {'LR': 'C0', 'DT': 'C1', 'KNN': 'C2', 'LR+Adaptive': 'C3'}


def _ensure_dir(path):
    os.makedirs(Path(path).parent, exist_ok=True)


def plot_accuracy_vs_fairness(all_results, datasets, save_path):
    """Mean accuracy vs disparate-TPR scatter, one panel per dataset."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.5 * len(datasets), 5))
    if len(datasets) == 1:
        axes = [axes]
    for ax, dataset in zip(axes, datasets):
        sub = all_results[all_results['dataset'] == dataset]
        for m in METHOD_ORDER:
            d = sub[sub['method'] == m]
            if len(d) == 0:
                continue
            ax.errorbar(d['disp_tpr'].mean(), d['acc'].mean(),
                        xerr=d['disp_tpr'].std(), yerr=d['acc'].std(),
                        fmt=_MARKERS[m], color=_COLORS[m],
                        markersize=12 if m == 'LR+Adaptive' else 9,
                        capsize=4, label=m, linewidth=1.5)
        ax.set_xlabel('Disparate TPR (equal opportunity gap) <- lower is fairer')
        ax.set_ylabel('Accuracy ^')
        ax.set_title(dataset)
        ax.grid(alpha=0.3)
        ax.legend(loc='best')
    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_fairness_gaps(all_results, datasets, save_path):
    """Grouped bar chart of all three fairness gaps per method."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(7 * len(datasets), 5))
    if len(datasets) == 1:
        axes = [axes]
    gap_cols = ['disp_impact', 'disp_tpr', 'disp_tnr']
    gap_labels = ['Disp. Impact', 'Disp. TPR', 'Disp. TNR']
    bar_width = 0.2
    for ax, dataset in zip(axes, datasets):
        sub = all_results[all_results['dataset'] == dataset]
        x = np.arange(len(gap_cols))
        for i, m in enumerate(METHOD_ORDER):
            d = sub[sub['method'] == m]
            if len(d) == 0:
                continue
            means = [d[c].mean() for c in gap_cols]
            stds  = [d[c].std()  for c in gap_cols]
            ax.bar(x + i * bar_width, means, bar_width, yerr=stds,
                   label=m, capsize=3, alpha=0.85)
        ax.set_xticks(x + 1.5 * bar_width)
        ax.set_xticklabels(gap_labels)
        ax.set_ylabel('Gap (lower = fairer)')
        ax.set_title(dataset)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_alpha_sensitivity(sweep_by_dataset, save_path):
    """sweep_by_dataset: dict[dataset_name -> DataFrame with cols alpha,acc,disp_tnr]."""
    datasets = list(sweep_by_dataset.keys())
    fig, axes = plt.subplots(2, len(datasets), figsize=(6 * len(datasets), 8))
    if len(datasets) == 1:
        axes = axes.reshape(2, 1)
    for col, name in enumerate(datasets):
        sweep = sweep_by_dataset[name]
        g = sweep.groupby('alpha').agg(
            acc_mean=('acc', 'mean'),       acc_std=('acc', 'std'),
            tnr_mean=('disp_tnr', 'mean'),  tnr_std=('disp_tnr', 'std'),
        )

        ax = axes[0, col]
        ax.errorbar(g.index, g['acc_mean'], yerr=g['acc_std'],
                    marker='o', color='steelblue', capsize=4,
                    linewidth=2, markersize=6)
        ax.set_xscale('log')
        ax.set_title(f'{name} - Accuracy vs alpha', fontsize=12, weight='bold')
        ax.set_xlabel('Values of alpha', fontsize=10)
        ax.set_ylabel('Accuracy', fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=9)

        ax = axes[1, col]
        ax.errorbar(g.index, g['tnr_mean'], yerr=g['tnr_std'],
                    marker='s', color='crimson', capsize=4,
                    linewidth=2, markersize=6)
        ax.set_xscale('log')
        ax.set_title(f'{name} - Disparate FPR vs alpha', fontsize=12, weight='bold')
        ax.set_xlabel('Values of alpha', fontsize=10)
        ax.set_ylabel('Disparate FPR', fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=9)

    plt.tight_layout()
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_noise_robustness(noise_all, datasets, save_path):
    """4 metrics x N datasets grid; paper Figure 3 style."""
    metrics_plot = [
        ('acc',         'Classification Accuracy'),
        ('disp_impact', 'Disparate Impact'),
        ('disp_tpr',    'Disparate TPR'),
        ('disp_tnr',    'Disparate TNR'),
    ]
    fig, axes = plt.subplots(len(metrics_plot), len(datasets),
                             figsize=(6.5 * len(datasets), 4 * len(metrics_plot)))
    if len(datasets) == 1:
        axes = axes.reshape(-1, 1)
    for col, dataset in enumerate(datasets):
        sub = noise_all[noise_all['dataset'] == dataset]
        for row, (metric, label) in enumerate(metrics_plot):
            ax = axes[row, col]
            for m, style in METHOD_STYLES.items():
                d = sub[sub['method'] == m]
                if len(d) == 0:
                    continue
                g = d.groupby('noise')[metric].agg(['mean', 'std'])
                ax.errorbar(
                    g.index * 100,
                    g['mean'],
                    yerr=g['std'],
                    marker=style['marker'],
                    color=style['color'],
                    linestyle=style['ls'],
                    label=style['label'],
                    capsize=3,
                    linewidth=2,
                    markersize=5,
                )
            ax.set_xlabel('Noise Ratio (%)', fontsize=9)
            ax.set_ylabel(label, fontsize=9)
            ax.set_title(f'{label}: {dataset}', fontsize=10, weight='bold')
            ax.legend(fontsize=7.5, loc='best')
            ax.grid(alpha=0.3, linestyle='--')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.tick_params(labelsize=8)

    plt.tight_layout(h_pad=2.5)
    _ensure_dir(save_path)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
