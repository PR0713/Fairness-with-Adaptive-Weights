import numpy as np
from .weight_solver import solve_subgroup_weights


def per_sample_logloss(clf, X, y):
    """Per-sample binary cross-entropy."""
    p = clf.predict_proba(X)[:, 1]
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def adaptive_reweigh_fit(X, y, s, base_factory, alpha=10.0,
                         max_iter=15, tol=1e-3, verbose=False):
    """Algorithm 1 from the paper.

    X, y, s        : training arrays.
    base_factory   : callable -> fresh sklearn classifier with sample_weight support.
    alpha          : regulariser on ||w||_2^2 inside Theorem 3.1.
    Returns        : (trained_clf, final_weights, history).
    """
    n = len(X)
    y = y.astype(int)
    s = s.astype(int)

    subgroup_idx = {}
    for yy in [0, 1]:
        for ss in [0, 1]:
            mask = (y == yy) & (s == ss)
            if mask.sum() > 0:
                subgroup_idx[(yy, ss)] = np.where(mask)[0]

    c = max(len(ix) for ix in subgroup_idx.values())

    w = np.ones(n)
    clf = base_factory()
    clf.fit(X, y, sample_weight=w)

    history = []
    new_w = w
    for it in range(max_iter):
        losses = per_sample_logloss(clf, X, y)
        new_w = np.zeros(n)
        for key, idx in subgroup_idx.items():
            new_w[idx] = solve_subgroup_weights(losses[idx], alpha=alpha, c=c)
        if new_w.sum() < 1e-9:
            new_w = np.ones(n)

        clf = base_factory()
        clf.fit(X, y, sample_weight=new_w)

        delta = np.linalg.norm(new_w - w) / (np.linalg.norm(w) + 1e-9)
        history.append({'iter': it, 'delta': float(delta)})
        if verbose:
            print(f'  iter {it:02d}  dW={delta:.5f}')
        if delta < tol:
            break
        w = new_w

    return clf, new_w, history
