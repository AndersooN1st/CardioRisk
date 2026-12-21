"""Post-hoc comparison of the fasting-measurement indicator and its value."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from .data import ENDPOINTS, REPORTS, SEED, cohort
from .metrics import scores
from .models import candidates


def inputs(x):
    """Compute the indicator before training-median imputation in the pipeline."""
    base = x.drop(columns="glucose")
    marked = base.assign(fasting_available=x.glucose.notna().astype(float))
    return {"A": base, "B": marked, "C": marked.assign(glucose=x.glucose)}


def differences(y, predictions, draws=2000):
    """Paired, stratified, fixed-model bootstrap of individual loss differences."""
    rng = np.random.default_rng(SEED)
    values = np.column_stack([predictions[name] for name in "ABC"])
    p = np.clip(values, 1e-12, 1 - 1e-12)
    loss = -np.where(y[:, None] == 1, np.log(p), np.log1p(-p))
    diff = loss[:, [1, 2, 2]] - loss[:, [0, 1, 0]]
    samples = np.zeros((draws, 3))
    for label in (1, 0):
        group = diff[y == label]
        weights = rng.multinomial(
            len(group), np.full(len(group), 1 / len(group)), size=draws
        )
        samples += weights @ group / len(y)
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        name: [float(diff[:, i].mean()), *bounds[:, i].tolist()]
        for i, name in enumerate(("B-A", "C-B", "C-A"))
    }


def analyze(x, labels, dev):
    _, cols, pipeline = next(row for row in candidates() if row[0] == "LR-0.01")
    sets = inputs(x[cols])
    test_y = labels.loc[~dev].to_numpy(dtype=int)
    preds, report = {}, {}
    for key, frame in sets.items():
        clf = clone(pipeline).fit(frame.loc[dev], labels.loc[dev])
        preds[key] = clf.predict_proba(frame.loc[~dev])[:, 1]
        report[key] = scores(test_y, preds[key])
    return {"models": report, "contrasts": differences(test_y, preds)}


def main():
    x, y, d = cohort()
    dev = d.ELIPS.eq(0)
    original = pd.read_csv(REPORTS / "test.csv").set_index(["endpoint", "model"])
    results, rows = {}, []
    with threadpool_limits(limits=1):
        for k in ENDPOINTS:
            result = analyze(x, y[k], dev)
            groups = []
            for phase, mask in (("early", dev), ("late", ~dev)):
                for available in (False, True):
                    group = mask & x.glucose.notna().eq(available)
                    groups.append(
                        {
                            "phase": phase,
                            "fasting": available,
                            "n": int(group.sum()),
                            "events": int(y.loc[group, k].sum()),
                        }
                    )
            result["groups"] = groups
            results[k] = result
            np.testing.assert_allclose(
                result["models"]["A"]["logloss"],
                original.loc[(k, "Chol"), "logloss"],
                atol=1e-9,
            )
            for name, metrics in result["models"].items():
                rows.append(dict(endpoint=k, model=name, **metrics))
            print(k, result)
    pd.DataFrame(rows).to_csv(
        REPORTS / "availability.csv",
        index=False,
        float_format="%.12g",
        lineterminator="\n",
    )
    (REPORTS / "supplement.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
