"""Run both endpoints from the same participant split; output only aggregates."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from src.stability import paired_loss_influence

from .data import FEATURES, REPORTS, ROOT, cohort, folds, split
from .metrics import bootstrap, operating, reliability, scores
from .models import CANDIDATES


def evaluate_cv(x, table, dev):
    y = table.status.eq(1).astype(int).to_numpy()
    splits = folds(dev, y)
    history, summary = [], []
    for config in CANDIDATES:
        oof = np.full(len(x), np.nan)
        results = []
        for fold, (train, valid) in enumerate(splits, 1):
            fitted = config.fit(x.iloc[train], table.iloc[train])
            prob = fitted.predict_proba(x.iloc[valid][list(config.cols)])[:, 1]
            oof[valid] = prob
            results.append(scores(y[valid], prob))
            history.append(
                {
                    "model": config.name,
                    "fold": fold,
                    "n_train": len(train),
                    "n_valid": len(valid),
                    "events": y[valid].sum(),
                    **results[-1],
                }
            )
        assert np.isfinite(oof).sum() == len(dev) and np.isfinite(oof[dev]).all()
        cv = pd.DataFrame(results)
        summary.append(
            {
                "model": config.name,
                **cv.mean().to_dict(),
                "logloss_sd": cv.logloss.std(ddof=1),
                "cut": np.quantile(oof[dev], 0.8),
            }
        )
        print(config.name, "CV log loss", round(cv.logloss.mean(), 5), flush=True)
    summary = pd.DataFrame(summary).set_index("model")
    primary = summary.loc[summary.index.str.startswith("LR-"), "logloss"].idxmin()
    print(
        "Frozen logistic", primary, "best overall", summary.logloss.idxmin(), flush=True
    )
    return primary, summary, pd.DataFrame(history)


def logistic_export(fitted, x, test, p, primary):
    imp, scaler, lr = fitted.steps[0][1], fitted.steps[1][1], fitted.steps[2][1]
    z = scaler.transform(imp.transform(x))
    coef = lr.coef_[0] / scaler.scale_
    center = scaler.mean_
    base = float(lr.intercept_[0])
    # Exact interventional linear SHAP in log-odds space, background = development sample.
    filled = imp.transform(test)
    phi = (filled - center) * coef
    np.testing.assert_allclose(expit(base + phi.sum(axis=1)), p, atol=1e-11)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=1e-11)
    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "mean_abs_shap": np.abs(phi).mean(axis=0),
            "coef_per_unit": coef,
        }
    )
    return {
        "name": primary,
        "center": center.tolist(),
        "coef": coef.tolist(),
        "base": base,
        "medians": imp.statistics_.tolist(),
    }, importance


def write_csv(name, frame):
    frame.to_csv(
        REPORTS / (name + ".csv"),
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )


def train():
    REPORTS.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    x, events, info = cohort()
    dev, test = split(events)
    print("Cohort", info, flush=True)
    info.update(dev=len(dev), test=len(test))
    info["both"] = int(
        (events["mi"].status.eq(1) & events["stroke"].status.eq(1)).sum()
    )
    desc = x.describe().T
    desc["missing"] = len(x) - desc["count"]
    write_csv("features", desc.rename_axis("feature").reset_index())
    # Freeze all choices before evaluating either held-out endpoint.
    validations = {key: evaluate_cv(x, table, dev) for key, table in events.items()}
    models = {"features": FEATURES, "targets": {}}
    combined = {
        name: []
        for name in [
            "folds",
            "validation",
            "test",
            "intervals",
            "loss_influence",
            "calibration",
            "importance",
            "subgroups",
        ]
    }
    for key, table in events.items():
        primary, cv, fold_log = validations[key]
        combined["folds"].append(fold_log.assign(endpoint=key))
        combined["validation"].append(cv.reset_index().assign(endpoint=key))
        y = table.status.eq(1).astype(int).to_numpy()[test]
        info[key] = {
            "primary": primary,
            "best_cv": cv.logloss.idxmin(),
            "development_events": int(table.iloc[dev].status.eq(1).sum()),
            "test_events": int(y.sum()),
            "competing_deaths": int(table.status.eq(2).sum()),
        }
        results, preds = [], {}
        for config in CANDIDATES:
            fitted = config.fit(x.iloc[dev], table.iloc[dev])
            p = fitted.predict_proba(x.iloc[test][list(config.cols)])[:, 1]
            preds[config.name] = p
            perf = {
                "model": config.name,
                **scores(y, p),
                "mean_risk": p.mean(),
                "observed": y.mean(),
            }
            if config.kind != "dummy":
                perf.update(operating(y, p, cv.loc[config.name, "cut"]))
            results.append(perf)
            if config.name == primary:
                exported, importance = logistic_export(
                    fitted, x.iloc[dev], x.iloc[test], p, primary
                )
                models["targets"][key] = exported
                combined["importance"].append(importance.assign(endpoint=key))
        combined["test"].append(pd.DataFrame(results).assign(endpoint=key))
        combined["calibration"].append(
            pd.DataFrame(reliability(y, preds[primary])).assign(endpoint=key)
        )
        combined["intervals"].append(
            pd.DataFrame(bootstrap(y, preds, primary)).assign(endpoint=key)
        )
        influence = paired_loss_influence(y, preds, "Exam", "LR-0.1")
        combined["loss_influence"].append(
            pd.DataFrame([influence]).assign(endpoint=key)
        )
        subgroups = []
        for name, mask in [
            ("women", x.iloc[test].SEX == 0),
            ("men", x.iloc[test].SEX == 1),
            ("age_under_55", x.iloc[test].AGE < 55),
            ("age_55plus", x.iloc[test].AGE >= 55),
        ]:
            v = mask.to_numpy()
            subgroups.append(
                {
                    "group": name,
                    "n": v.sum(),
                    "events": y[v].sum(),
                    "predicted": preds[primary][v].mean(),
                    "observed": y[v].mean(),
                }
            )
        combined["subgroups"].append(pd.DataFrame(subgroups).assign(endpoint=key))
        print(key, primary, scores(y, preds[primary]), flush=True)
    for name, tables in combined.items():
        write_csv(name, pd.concat(tables, ignore_index=True))
    (REPORTS / "cohort.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (ROOT / "models" / "coefficients.js").write_text(
        "const CARDIO = " + json.dumps(models, indent=2) + ";\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
