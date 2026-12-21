"""Recheck the published contrasts from raw cohort loaders, without changing outputs.

Uses a separate implementation of the preprocessing and scoring, with the same
estimators and inclusion rules. Reports aggregates only. Run after src.train.
"""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from studies.elips.src import data as elips
from studies.nhefs.src import data as nhefs


def loss_vector(x, y, train, test, c):
    values = x.to_numpy(dtype=float)
    a, b = values[train], values[test]
    median = np.nanmedian(a, axis=0)
    a = np.where(np.isnan(a), median, a)
    b = np.where(np.isnan(b), median, b)
    mu, sigma = a.mean(0), a.std(0)
    if not np.all(sigma > 0):
        raise ValueError("Constant column")
    clf = LogisticRegression(C=c, tol=1e-8, max_iter=1000)
    clf.fit((a - mu) / sigma, y[train])
    z = clf.decision_function((b - mu) / sigma)
    return np.logaddexp(0, z) - z * y[test]


def check_delta(y_test, diff, expected):
    # Independent aggregation of paired loss differences in the same draws.
    rng = np.random.default_rng(42)
    boot = np.zeros(2000)
    for label in (1, 0):
        g = diff[y_test == label]
        weights = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=2000)
        boot += weights @ g / len(diff)
    result = [diff.mean(), *np.quantile(boot, [0.025, 0.975])]
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-8)
    return " ".join(f"{n:+.7f}" for n in result)


def check_loss_influence(reports, endpoint, truth, diff):
    """Check the closed-form update by explicitly dropping each case."""
    row = (
        pd.read_csv(reports / "loss_influence.csv").set_index("endpoint").loc[endpoint]
    )
    deleted = np.array([np.delete(diff, i).mean() for i in np.flatnonzero(truth)])
    np.testing.assert_array_equal(
        [len(truth), len(deleted), (deleted < 0).sum()],
        [row.n, row.events, row.improved],
    )
    np.testing.assert_allclose(
        [diff.mean(), deleted.min(), deleted.max()],
        [row.delta, row.min_delta, row.max_delta],
        rtol=0,
        atol=1e-10,
    )
    print(f"   omit one event: {row.improved}/{row.events} improved")


def run():
    x, events, _ = nhefs.cohort()
    dev, test = nhefs.split(events)
    np.testing.assert_array_equal(np.sort(np.r_[dev, test]), np.arange(len(x)))
    table = pd.read_csv(nhefs.REPORTS / "intervals.csv")
    saved = json.loads((nhefs.REPORTS / "supplement.json").read_text())
    for k, outcomes in events.items():
        labels = outcomes.status.eq(1).to_numpy(int)
        vectors = [
            loss_vector(x.iloc[:, :j], labels, dev, test, 0.1) for j in (2, 6, 7, 9)
        ]
        np.testing.assert_allclose(
            [v.mean() for v in vectors],
            [r["loss"] for r in saved[k]["steps"]],
            rtol=0,
            atol=1e-8,
        )
        check_loss_influence(nhefs.REPORTS, k, labels[test], vectors[-1] - vectors[1])
        row = table[
            (table.endpoint == k)
            & (table.metric == "logloss")
            & (table.contrast == "LR-0.1 minus Exam")
        ]
        print(
            "NHEFS",
            k,
            check_delta(
                labels[test],
                vectors[-1] - vectors[1],
                row[["estimate", "lower", "upper"]].to_numpy().reshape(3),
            ),
        )

    gain = saved["mi"]
    match = gain["steps"]
    reduction = 1 - match[3]["loss"] / match[1]["loss"]
    np.testing.assert_allclose(reduction, gain["relative_reduction"], atol=1e-10)
    print(f"NHEFS mi relative log loss reduction {reduction:.4%}")

    x, events, records = elips.cohort()
    if not records.sjid.is_unique or records.sjid.isna().any():
        raise ValueError("Participant ID")
    dev = records.ELIPS.eq(0).to_numpy()
    test = ~dev
    avail = records.glucose_bln.notna() & records.glucose_cond_bln.eq(1)
    np.testing.assert_array_equal(avail, x.glucose.notna())
    saved = json.loads((elips.REPORTS / "supplement.json").read_text())
    primary = json.loads((elips.REPORTS / "experiment.json").read_text())
    for k in elips.ENDPOINTS:
        days = records[k + "_days"]
        labels = (records[k + "_365d"].eq(1) & days.gt(records.dis_days)).to_numpy(int)
        np.testing.assert_array_equal(labels, events[k].to_numpy())
        base = x.iloc[:, :7]
        plus_flag = base.assign(observed=avail.astype(int))
        vectors = [
            loss_vector(frame, labels, dev, test, 0.01)
            for frame in (base, plus_flag, plus_flag.assign(value=x.glucose), x)
        ]
        ref = next(
            p
            for p in primary["pairs"]
            if p["endpoint"] == k and p["analysis"] == "primary"
        )
        print(
            "ELIPS",
            k,
            check_delta(
                labels[test],
                vectors[3] - vectors[0],
                [ref["delta"], *primary["outcomes"][k]["delta_interval"]],
            ),
        )
        # Score the unchanged pair, using original measurement flags before imputation.
        diff = vectors[3] - vectors[0]
        check_loss_influence(elips.REPORTS, k, labels[test], diff)
        for name, mask in (
            ("both_labs", avail & records.cholesterol_bln.notna()),
            ("all_features", x.notna().all(axis=1)),
        ):
            group = primary["outcomes"][k]["sensitivity"][name]
            use = mask.to_numpy()[test]
            assert (
                group["n"] == use.sum() and group["events"] == labels[test][use].sum()
            )
            np.testing.assert_allclose(
                [v[use].mean() for v in (vectors[0], vectors[3])],
                [group["without"], group["with_glucose"]],
                atol=1e-8,
                rtol=0,
            )
            print("  ", name, int(use.sum()), f"{diff[use].mean():+.9f}")
        for site in primary["sites"]:
            keep = records.site.ne(site["site"]).to_numpy()[test]
            np.testing.assert_allclose(
                diff[keep].mean(), site["omitted"][k], atol=1e-8, rtol=0
            )
        for i, j, pair in [(1, 0, "B-A"), (2, 1, "C-B"), (2, 0, "C-A")]:
            print(
                "  ",
                pair,
                check_delta(
                    labels[test], vectors[i] - vectors[j], saved[k]["contrasts"][pair]
                ),
            )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
