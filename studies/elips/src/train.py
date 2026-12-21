"""Five-fold internal validation and a locked later-phase test."""

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from src.stability import paired_loss_influence

from .data import FEATURES, REPORTS, SEED, cohort, event
from .metrics import bootstrap, operating, reliability, scores
from .models import FULL, candidates, export
from .predict import LABELS, MODEL, predict_raw


def save(name, records):
    pd.DataFrame(records).to_csv(
        REPORTS / (name + ".csv"),
        index=False,
        lineterminator="\n",
        float_format="%.10g",
    )


def develop(x, y, endpoint, logs):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y))
    candidates_fit = {}
    loss = {}
    for name, cols, clf in candidates():
        frame = x[cols]
        oof = np.full(len(frame), np.nan)
        rows = []
        for fold, (a, b) in enumerate(folds, 1):
            trained = clone(clf).fit(frame.iloc[a], y[a])
            oof[b] = trained.predict_proba(frame.iloc[b])[:, 1]
            row = scores(y[b], oof[b])
            rows.append(row)
            logs["folds"].append(
                dict(
                    model=name,
                    endpoint=endpoint,
                    fold=fold,
                    events=int(y[b].sum()),
                    n=len(b),
                    **row,
                )
            )
        mean = pd.DataFrame(rows).mean().to_dict()
        loss[name] = mean["logloss"]
        logs["validation"].append(dict(model=name, endpoint=endpoint, **mean))
        candidates_fit[name] = (cols, clf.fit(frame, y), np.quantile(oof, 0.8))
    return candidates_fit, min(FULL, key=loss.get)


def evaluate(x, y, d, k, fitted, primary, model, logs):
    predictions = {}
    for name, (cols, clf, threshold) in fitted.items():
        p = clf.predict_proba(x[cols])[:, 1]
        predictions[name] = p
        logs["test"].append(
            dict(
                model=name,
                endpoint=k,
                **scores(y, p),
                mean_risk=p.mean(),
                observed=y.mean(),
                **(operating(y, p, threshold) if name != "Prior" else {}),
            )
        )
    influence = paired_loss_influence(y, predictions, "Chol", "LR-0.01")
    logs["loss_influence"].append({"endpoint": k, **influence})
    for row in bootstrap(y, predictions, primary):
        logs["intervals"].append(dict(endpoint=k, **row))
    p = predictions[primary]
    threshold = fitted[primary][2]
    for row in reliability(y, p):
        logs["calibration"].append(dict(endpoint=k, **row))

    # Follow-up sensitivity uses unchanged scores, not refitted shorter-horizon models.
    observed = d.last_fup_days.ge(330) | d.death.eq(1)
    for subset, mask, target in (
        ("fasting", x.glucose.notna(), y),
        ("both_labs", x[["glucose", "cholesterol"]].notna().all(axis=1), y),
        ("all_features", x.notna().all(axis=1), y),
        ("day330", observed, event(d, k, 330).to_numpy()),
        ("complete365", d.last_fup_days.ge(365) | d.death.eq(1), y),
    ):
        for name in dict.fromkeys(["Exam", "Chol", "LR-0.01", primary]):
            logs["sensitivity"].append(
                dict(
                    endpoint=k,
                    model=name,
                    subset=subset,
                    n=mask.sum(),
                    events=target[mask].sum(),
                    **scores(target[mask], predictions[name][mask]),
                )
            )
    # Remove a site from scoring only. The original development set and fits are fixed.
    for site in sorted(d.site.unique()):
        keep = d.site.ne(site).to_numpy()
        without, with_glucose = (
            log_loss(y[keep], predictions[name][keep], labels=[0, 1])
            for name in ("Chol", "LR-0.01")
        )
        logs["site_omissions"].append(
            {
                "endpoint": k,
                "omitted_site": int(site),
                "n": int(keep.sum()),
                "events": int(y[keep].sum()),
                "without": without,
                "with_glucose": with_glucose,
                "delta": with_glucose - without,
            }
        )
    phi = []
    for row in x.to_dict("records"):
        result = predict_raw(row, model)[k]
        phi.append(result["log_odds_shap"])
    np.testing.assert_allclose(
        np.array(model["targets"][k]["base"]) + pd.DataFrame(phi).sum(axis=1),
        np.log(p / (1 - p)),
        atol=1e-9,
    )
    for feature, mean in pd.DataFrame(phi).abs().mean().items():
        logs["importance"].append(
            {"endpoint": k, "feature": feature, "mean_abs_shap": mean}
        )
    for flag, mask in (
        ("TN", (p < threshold) & (y == 0)),
        ("FP", (p >= threshold) & (y == 0)),
        ("FN", (p < threshold) & (y == 1)),
        ("TP", (p >= threshold) & (y == 1)),
    ):
        a = x.loc[mask]
        logs["errors"].append(
            {
                "endpoint": k,
                "group": flag,
                "n": mask.sum(),
                "age": a.age.median(),
                "systolic": a.systolic.median(),
                "fasting_n": a.glucose.count(),
                "glucose": a.glucose.median(),
                "median_score": np.median(p[mask]) if mask.any() else np.nan,
            }
        )


def main():
    x, y, d = cohort()
    REPORTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    dev = d.ELIPS.eq(0)
    logs = {
        k: []
        for k in (
            "folds",
            "validation",
            "test",
            "intervals",
            "loss_influence",
            "calibration",
            "sensitivity",
            "site_omissions",
            "importance",
            "errors",
        )
    }
    model = {"features": FEATURES, "targets": {}}
    fitted = {}
    for k in LABELS:
        fits, name = develop(x[dev], y[k][dev].to_numpy(), k, logs)
        model["targets"][k] = export(fits[name][1], name)
        fitted[k] = fits, name
        print(k, name)
    for k, (fits, name) in fitted.items():
        evaluate(x[~dev], y[k][~dev].to_numpy(), d[~dev], k, fits, name, model, logs)
    for key, data in logs.items():
        save(key, data)
    save(
        "features",
        x.describe().T.assign(missing=x.isna().sum()).reset_index(names="feature"),
    )
    MODEL.write_text(
        "const CARDIO = " + json.dumps(model, indent=2) + ";\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
