"""Diagnostics for the discharge cohort. Never select a model on the later phase."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss

from src.stability import fixed_model_checks

from .data import ENDPOINTS, REPORTS
from .models import REGULARIZATION, candidates
from .predict import predict_raw, read_model

PRIMARY_C = 0.01


def describe_phase(x, y, d, mask):
    short = mask & d.last_fup_days.lt(365) & d.death.eq(0)
    history = mask & x.prior_stroke.eq(1)
    return {
        "n": int(mask.sum()),
        "events": {k: int(y.loc[mask, k].sum()) for k in ENDPOINTS},
        "fasting": int(x.loc[mask, "glucose"].count()),
        "random": int((mask & d.glucose_cond_bln.eq(2) & d.glucose_bln.notna()).sum()),
        "early_contact": int(short.sum()),
        "through_330_among_early": int((short & d.last_fup_days.ge(330)).sum()),
        "prior_stroke": int(history.sum()),
        "stroke_after_prior": int(y.loc[history, "stroke"].sum()),
    }


def matched_pairs(x, y, dev):
    """Matched L2 fits, with imputation and scaling learned on the early phase only.

    Only C=0.01 is the primary contrast. The remaining C values were examined
    after the test was seen. These rows do not enter the model selection logs.
    """
    for k in ENDPOINTS:
        train, test = y.loc[dev, k], y.loc[~dev, k]
        for c in REGULARIZATION:
            name = f"LR-{c}"
            _, cols, pipeline = next(row for row in candidates() if row[0] == name)
            losses = []
            for inputs in ([col for col in cols if col != "glucose"], cols):
                fit = clone(pipeline).fit(x.loc[dev, inputs], train)
                p = fit.predict_proba(x.loc[~dev, inputs])[:, 1]
                losses.append(float(log_loss(test, p)))
            yield {
                "endpoint": k,
                "C": c,
                "analysis": "primary" if c == PRIMARY_C else "post_hoc",
                "without": losses[0],
                "with_glucose": losses[1],
                "delta": losses[1] - losses[0],
            }


def site_summary(x, d):
    """Fasting test coverage and the original comparison scored without each site."""
    omissions = pd.read_csv(REPORTS / "site_omissions.csv").set_index(
        ["endpoint", "omitted_site"], verify_integrity=True
    )
    rows = []
    for site in sorted(d.site.unique()):
        row = {"site": int(site)}
        for phase, name in [(0, "early"), (1, "late")]:
            mask = d.ELIPS.eq(phase) & d.site.eq(site)
            row[name] = {
                "n": int(mask.sum()),
                "fasting": int(x.loc[mask, "glucose"].count()),
            }
        row["omitted"] = {k: float(omissions.at[(k, site), "delta"]) for k in ENDPOINTS}
        rows.append(row)
    return rows


def experiment(x, y, d):
    dev = d.ELIPS.eq(0)
    exported = read_model()
    pairs = list(matched_pairs(x, y, dev))
    test = pd.read_csv(REPORTS / "test.csv").set_index(["endpoint", "model"])
    cv = pd.read_csv(REPORTS / "validation.csv").set_index(["endpoint", "model"])
    folds = pd.read_csv(REPORTS / "folds.csv")
    intervals = pd.read_csv(REPORTS / "intervals.csv").set_index(
        ["endpoint", "contrast", "metric"]
    )
    sensitivity = pd.read_csv(REPORTS / "sensitivity.csv").set_index(
        ["endpoint", "subset", "model"]
    )
    calibration = pd.read_csv(REPORTS / "calibration.csv")
    result = {
        "early": describe_phase(x, y, d, dev),
        "late": describe_phase(x, y, d, ~dev),
        "primary_C": PRIMARY_C,
        "pairs": pairs,
        "sites": site_summary(x, d),
        "outcomes": {},
    }
    predictions = [predict_raw(row, exported) for row in x[~dev].to_dict("records")]
    for k in ENDPOINTS:
        model = exported["targets"][k]["name"]
        score = test.loc[k]
        pred = np.array([row[k]["probability"] for row in predictions])
        truth = y.loc[~dev, k].to_numpy()
        np.testing.assert_allclose(
            log_loss(truth, pred), score.at[model, "logloss"], atol=1e-9
        )
        primary = next(p for p in pairs if p["endpoint"] == k and p["C"] == PRIMARY_C)
        row = intervals.loc[(k, "LR-0.01 minus Chol", "logloss")]
        np.testing.assert_allclose(
            [primary["without"], primary["with_glucose"], primary["delta"]],
            [score.at["Chol", "logloss"], score.at["LR-0.01", "logloss"], row.estimate],
            atol=1e-9,
        )
        checks = {}
        for subset in ("fasting", "both_labs", "all_features", "day330", "complete365"):
            ref = sensitivity.loc[(k, subset, "Chol")]
            full = sensitivity.loc[(k, subset, "LR-0.01")]
            checks[subset] = {
                "n": int(ref.n),
                "events": int(ref.events),
                "without": float(ref.logloss),
                "with_glucose": float(full.logloss),
            }
        selected = folds.loc[(folds.endpoint == k) & (folds.model == model)]
        result["outcomes"][k] = {
            "delta_interval": [float(row.lower), float(row.upper)],
            "selected": model,
            "cv_winner": cv.loc[k].logloss.idxmin(),
            "fold_events": selected.sort_values("fold").events.tolist(),
            "models": {
                name: {
                    "cv_auc": float(cv.loc[(k, name), "auc"]),
                    "test_auc": float(score.at[name, "auc"]),
                    "cv_loss": float(cv.loc[(k, name), "logloss"]),
                    "test_loss": float(score.at[name, "logloss"]),
                }
                for name in ("Prior", "AgeSex", model, "Forest")
            },
            "auc_interval": intervals.loc[
                (k, model, "auc"), ["lower", "upper"]
            ].tolist(),
            "sensitivity": checks,
            "tertiles": calibration.loc[
                calibration.endpoint == k, ["n", "events", "predicted", "observed"]
            ].to_dict("records"),
            **fixed_model_checks(truth, pred),
        }
    pd.DataFrame(pairs).to_csv(
        REPORTS / "glucose_pairs.csv",
        index=False,
        float_format="%.12g",
        lineterminator="\n",
    )
    (REPORTS / "experiment.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result
