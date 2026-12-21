"""Descriptive post-hoc diagnostics. The held-out labels never enter model fitting."""

import numpy as np
from sklearn.metrics import roc_auc_score


def fixed_model_checks(truth, pred):
    """Delete each positive once, with the original predictions held fixed."""
    auc_values = [
        roc_auc_score(np.delete(truth, i), np.delete(pred, i))
        for i in np.flatnonzero(truth)
    ]
    return {
        "auc_minus_one": [float(min(auc_values)), float(max(auc_values))],
        "p05_p95": np.quantile(pred, [0.05, 0.95]).tolist(),
    }


def paired_loss_influence(truth, predictions, baseline, extended):
    """Omit one positive test case from both fixed predictions at a time."""
    y = np.asarray(truth)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Both binary outcomes are required")

    def losses(name):
        p = np.asarray(predictions[name], dtype=float)
        if p.shape != y.shape or not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Expected one probability per test participant")
        eps = np.finfo(float).eps
        p = np.clip(p, eps, 1 - eps)
        return -np.where(y == 1, np.log(p), np.log1p(-p))

    diff = losses(extended) - losses(baseline)
    # All negatives remain in every comparison. The denominator drops by one.
    omitted = (diff.sum() - diff[y == 1]) / (len(y) - 1)
    return {
        "baseline": baseline,
        "extended": extended,
        "n": len(y),
        "events": len(omitted),
        "delta": float(diff.mean()),
        "min_delta": float(omitted.min()),
        "max_delta": float(omitted.max()),
        "improved": int((omitted < 0).sum()),
    }
