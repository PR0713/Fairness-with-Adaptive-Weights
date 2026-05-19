import numpy as np
from sklearn.metrics import accuracy_score


def fairness_metrics(y_true, y_pred, s):
    """Return dict of: accuracy, disp_impact, disp_tpr, disp_tnr.
       disp_impact = |P(yhat=1 | s=0) - P(yhat=1 | s=1)|   (stat. parity gap)
       disp_tpr    = |TPR_{s=0} - TPR_{s=1}|                (equal opportunity gap)
       disp_tnr    = |TNR_{s=0} - TNR_{s=1}|                (paired w/ TPR -> eq. odds)
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    s = np.asarray(s, dtype=int)

    def rate(mask):
        return y_pred[mask].mean() if mask.sum() else 0.0

    def tpr(mask):
        m = mask & (y_true == 1)
        return y_pred[m].mean() if m.sum() else 0.0

    def tnr(mask):
        m = mask & (y_true == 0)
        return (1 - y_pred[m]).mean() if m.sum() else 0.0

    s0, s1 = (s == 0), (s == 1)
    return {
        'acc'        : float(accuracy_score(y_true, y_pred)),
        'disp_impact': float(abs(rate(s0) - rate(s1))),
        'disp_tpr'   : float(abs(tpr(s0) - tpr(s1))),
        'disp_tnr'   : float(abs(tnr(s0) - tnr(s1))),
    }
