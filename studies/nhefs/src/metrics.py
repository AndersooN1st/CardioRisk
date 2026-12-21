"""Probability scores, a non-clinical operating point and paired uncertainty."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from .data import SEED


def scores(y, p):
    return {
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "logloss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
    }


def operating(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    return {
        "threshold": t,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp) if tp + fp else np.nan,
    }


def reliability(y, p):
    """Three equally sized groups. Wilson intervals describe grouped proportions."""
    for group, idx in enumerate(np.array_split(np.argsort(p, kind="stable"), 3), 1):
        n = len(idx)
        obs = y[idx].mean()
        z = 1.959964
        center = (obs + z * z / (2 * n)) / (1 + z * z / n)
        radius = (
            z * np.sqrt(obs * (1 - obs) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        )
        yield {
            "group": group,
            "n": n,
            "events": int(y[idx].sum()),
            "predicted": p[idx].mean(),
            "observed": obs,
            "lower": center - radius,
            "upper": center + radius,
        }


def bootstrap(y, predictions, primary, n=2000):
    """Within-class paired resampling; same people across all compared scores.

    The contribution to AUC of each positive/negative pair is 1, 1/2 or 0.
    Class-wise multiplicities avoid sorting all predictions for every draw.
    """
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(SEED)

    def counts(k):
        return rng.multinomial(k, np.full(k, 1 / k), size=n).astype(float)

    wp, wn = counts(len(pos)), counts(len(neg))
    metrics = {}
    for key in dict.fromkeys([primary, "Exam", "Chol", "LR-0.1", "AgeSex", "Prior"]):
        p = np.clip(predictions[key], 1e-12, 1 - 1e-12)
        a, b = p[pos, None], p[None, neg]
        concordance = (a > b).astype(float) + 0.5 * (a == b)
        auc = ((wp @ concordance) * wn).sum(axis=1) / (len(pos) * len(neg))
        ll = -(wp @ np.log(p[pos]) + wn @ np.log1p(-p[neg])) / len(y)
        br = (wp @ (1 - p[pos]) ** 2 + wn @ p[neg] ** 2) / len(y)
        metrics[key] = {"auc": auc, "logloss": ll, "brier": br}
    for model, ref in [
        (primary, None),
        ("LR-0.1", "Exam"),
        ("Chol", "Exam"),
        ("LR-0.1", "Chol"),
        (primary, "AgeSex"),
        (primary, "Prior"),
    ]:
        for metric, vals in metrics[model].items():
            value = scores(y, predictions[model])[metric]
            if ref:
                vals = vals - metrics[ref][metric]
                value -= scores(y, predictions[ref])[metric]
            lo, hi = np.quantile(vals, [0.025, 0.975])
            yield {
                "contrast": model if not ref else model + " minus " + ref,
                "metric": metric,
                "estimate": value,
                "lower": lo,
                "upper": hi,
            }
