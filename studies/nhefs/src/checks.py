"""Exploratory checks after the primary analysis. No model selection here."""

import numpy as np
import pandas as pd

from src.stability import fixed_model_checks

from .data import LABS, REPORTS, cohort, split
from .metrics import scores
from .models import CANDIDATES
from .predict import predict_raw, read_model


def main():
    x, events, _ = cohort()
    dev, test = split(events)
    has_labs = x.iloc[test][LABS].notna().all(axis=1).to_numpy()
    years = events["mi"].exam_year
    available = x[LABS].groupby(years).count()
    available.insert(0, "people", years.value_counts())
    available.to_csv(REPORTS / "lab_years.csv", lineterminator="\n")
    early = dev[years.iloc[dev].to_numpy() < 1974]
    late = test[years.iloc[test].to_numpy() >= 1974]
    # Reuse the exported, fixed full regressions for a post-hoc influence check.
    exported = read_model()
    predictions = [
        predict_raw(row, exported) for row in x.iloc[test].to_dict("records")
    ]
    influence = []
    rows = []
    for key, table in events.items():
        sub = table.iloc[test]
        y = sub.status.eq(1).to_numpy(dtype=int)
        scores_fixed = np.array([p[key]["probability"] for p in predictions])
        lo, hi = fixed_model_checks(y, scores_fixed)["auc_minus_one"]
        influence.append(
            {
                "endpoint": key,
                "model": exported["targets"][key]["name"],
                "events": int(y.sum()),
                "auc_min": lo,
                "auc_max": hi,
            }
        )
        all_rows = np.ones_like(has_labs)
        checks = [
            ("original", all_rows, y),
            ("three_labs", has_labs, y),
            ("no_missing_abstract", sub.all_abstracts.to_numpy(), y),
        ]
        if key == "stroke":
            checks.append(("no_436", all_rows, sub.narrow_stroke.to_numpy(dtype=int)))
        for config in CANDIDATES:
            if config.name not in ("Exam", "Chol", "LR-0.1"):
                continue
            model = config.fit(x.iloc[dev], table.iloc[dev])
            p = model.predict_proba(x.iloc[test][list(config.cols)])[:, 1]
            for group, mask, labels in checks:
                rows.append(
                    dict(
                        endpoint=key,
                        subset=group,
                        model=config.name,
                        n=mask.sum(),
                        events=labels[mask].sum(),
                        **scores(labels[mask], p[mask]),
                    )
                )
            # Additional stress test proposed AFTER inspecting year-wise missingness.
            earlier = config.fit(x.iloc[early], table.iloc[early])
            later = earlier.predict_proba(x.iloc[late][list(config.cols)])[:, 1]
            target = table.iloc[late].status.eq(1).to_numpy(dtype=int)
            rows.append(
                dict(
                    endpoint=key,
                    subset="earlier_dev_later_test",
                    model=config.name,
                    n=len(late),
                    events=target.sum(),
                    **scores(target, later),
                )
            )
    pd.DataFrame(influence).to_csv(
        REPORTS / "event_influence.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )
    result = pd.DataFrame(rows)
    print("Earlier development sample:", len(early))
    print(result.to_string(index=False))
    result.to_csv(
        REPORTS / "sensitivity.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )


if __name__ == "__main__":
    main()
