"""Post-hoc diagnostics for fixed models. No access to held-out rows during CV."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .data import REPORTS, SEED, cohort, split
from .metrics import operating, scores
from .models import CANDIDATES
from .predict import predict_raw, read_model

STEPS = ("AgeSex", "Exam", "Chol", "LR-0.1")
REPEATS = 30


def repeat(x_dev, outcome_dev, seed):
    """Pool one out-of-fold prediction per participant and configuration."""
    if not x_dev.index.equals(outcome_dev.index) or not x_dev.index.is_unique:
        raise ValueError("Check alignment and uniqueness before resampling")
    y = outcome_dev.status.eq(1).to_numpy(dtype=int)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    configs = {c.name: c for c in CANDIDATES if c.name in ("Exam", "LR-0.1")}
    predictions = {name: np.full(len(y), np.nan) for name in configs}
    seen = np.zeros(len(y), dtype=int)
    for train, valid in cv.split(x_dev, y):
        if np.intersect1d(train, valid).size:
            raise ValueError("Fold overlap")
        seen[valid] += 1
        for name, cfg in configs.items():
            fitted = cfg.fit(x_dev.iloc[train], outcome_dev.iloc[train])
            predictions[name][valid] = fitted.predict_proba(
                x_dev.iloc[valid][list(cfg.cols)]
            )[:, 1]
    if not (seen == 1).all():
        raise ValueError("Missing or repeated out-of-fold prediction")
    exam, panel = (log_loss(y, predictions[k]) for k in ("Exam", "LR-0.1"))
    return {
        "seed": seed,
        "n": len(y),
        "events": int(y.sum()),
        "exam": exam,
        "panel": panel,
        "delta": panel - exam,
    }


def stroke_definitions(x_test, outcomes, test_table):
    """Change the case definition only. Keep the exported model and cutoff fixed."""
    if not x_test.index.equals(outcomes.index):
        raise ValueError("Unaligned outcomes")
    model = read_model()
    name = model["targets"]["stroke"]["name"]
    reference = test_table.loc[("stroke", name)]
    prob = np.array(
        [
            predict_raw(r, model)["stroke"]["probability"]
            for r in x_test.to_dict("records")
        ]
    )
    labels = outcomes.status.eq(1)
    narrow = outcomes.narrow_stroke
    if (narrow & ~labels).any():
        raise ValueError("Narrow events must be a subset of the primary events")
    rows = []
    for definition, truth in (("primary", labels), ("no_436", narrow)):
        y = truth.to_numpy(int)
        op = operating(y, prob, reference.threshold)
        rows.append(
            dict(
                definition=definition,
                model=name,
                n=len(y),
                events=int(y.sum()),
                selected=int(op["tp"] + op["fp"]),
                auc=float(scores(y, prob)["auc"]),
                **op,
            )
        )
    for k in ("tp", "fp", "tn", "fn", "auc"):
        np.testing.assert_allclose(rows[0][k], reference[k], atol=1e-9, rtol=0)
    return rows


def main():
    x, events, _ = cohort()
    dev, test = split(events)
    if np.intersect1d(dev, test).size:
        raise ValueError("Holdout contaminated")
    # The staircase displays the original test table without another round of fitting.
    table = pd.read_csv(REPORTS / "test.csv").set_index(["endpoint", "model"])
    rows, results = [], {}
    with threadpool_limits(limits=1):
        for key, outcomes in events.items():
            levels = []
            for name in STEPS:
                record = table.loc[key, name]
                value = float(record.logloss)
                levels.append(
                    {
                        "model": name,
                        "loss": value,
                        "auc": float(record.auc),
                        "delta": value - levels[-1]["loss"] if levels else None,
                    }
                )
            runs = [
                repeat(x.iloc[dev], outcomes.iloc[dev], SEED + i)
                for i in range(1, REPEATS + 1)
            ]
            values = [float(run["delta"]) for run in runs]
            results[key] = {
                "steps": levels,
                "deltas": values,
                "median": float(np.median(values)),
                "improved": sum(d < 0 for d in values),
                "n": len(dev),
            }
            rows.extend(dict(endpoint=key, **run) for run in runs)
            print(
                key,
                min(values),
                np.median(values),
                max(values),
                results[key]["improved"],
            )
    definitions = pd.DataFrame(
        stroke_definitions(x.iloc[test], events["stroke"].iloc[test], table)
    )
    definitions.to_csv(
        REPORTS / "stroke_definitions.csv",
        index=False,
        float_format="%.12g",
        lineterminator="\n",
    )
    results["stroke"]["definitions"] = definitions.to_dict("records")
    steps = results["mi"]["steps"]
    results["mi"]["relative_reduction"] = 1 - steps[3]["loss"] / steps[1]["loss"]
    pd.DataFrame(rows).to_csv(
        REPORTS / "repeats.csv", index=False, float_format="%.12g", lineterminator="\n"
    )
    (REPORTS / "supplement.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
