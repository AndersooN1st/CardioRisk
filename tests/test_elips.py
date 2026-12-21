"""Integration checks against the open article supplement and fitted reports."""

import contextlib
import io
import json
import shutil
import subprocess
import unittest

import numpy as np
import pandas as pd

from src.bundle import build
from studies.elips.src.data import FEATURES, REPORTS, ROOT, cohort, eligible, event, raw
from studies.elips.src.metrics import operating, scores
from studies.elips.src.models import FULL, candidates
from studies.elips.src.predict import (
    DEFAULT,
    LABELS,
    MODEL,
    convert,
    predict_raw,
    read_model,
)
from studies.elips.src.report import results_table


class TestElips(unittest.TestCase):
    def test_availability(self):
        from sklearn.base import clone

        from studies.elips.src.supplement import inputs

        data = inputs(self.x)
        self.assertEqual([len(x.columns) for x in data.values()], [7, 8, 9])
        self.assertNotIn("glucose", data["B"])
        np.testing.assert_array_equal(
            data["B"].fasting_available, self.x.glucose.notna()
        )
        np.testing.assert_array_equal(data["C"].glucose, self.x.glucose)
        report = json.loads((REPORTS / "supplement.json").read_text())
        clf = next(pipe for name, _, pipe in candidates() if name == "LR-0.01")
        for key, row in report.items():
            for m, x in data.items():
                fit = clone(clf).fit(x[self.dev], self.y.loc[self.dev, key])
                prob = fit.predict_proba(x[~self.dev])[:, 1]
                for metric, value in scores(
                    self.y.loc[~self.dev, key].to_numpy(), prob
                ).items():
                    self.assertAlmostEqual(row["models"][m][metric], value)
            for pair, (val, lo, hi) in row["contrasts"].items():
                a, b = pair.split("-")
                self.assertAlmostEqual(
                    val, row["models"][a]["logloss"] - row["models"][b]["logloss"]
                )
                self.assertLess(lo, val)
                self.assertGreater(hi, val)
            for group in row["groups"]:
                mask = self.x.glucose.notna().eq(group["fasting"]) & self.dev.eq(
                    group["phase"] == "early"
                )
                self.assertEqual(group["n"], mask.sum())
                self.assertEqual(group["events"], self.y.loc[mask, key].sum())

    @classmethod
    def setUpClass(cls):
        cls.x, cls.y, cls.d = cohort()
        cls.dev = cls.d.ELIPS.eq(0)
        cls.test = pd.read_csv(REPORTS / "test.csv")
        cls.model = read_model()
        cls.example = json.loads(DEFAULT.read_text(encoding="utf-8"))

    def test_population(self):
        r = raw()
        self.assertEqual(len(r), r.sjid.nunique())
        self.assertEqual(r.glucose_bln.count(), 2161)
        self.assertEqual(r[["mi_365d", "stroke_365d"]].sum().tolist(), [89, 33])
        self.assertEqual(
            self.y.groupby(self.d.ELIPS).sum().values.tolist(), [[31, 11], [34, 8]]
        )
        self.assertEqual([self.dev.sum(), (~self.dev).sum()], [1185, 1254])
        self.assertFalse(set(self.d.sjid[self.dev]) & set(self.d.sjid[~self.dev]))

    def test_time_order(self):
        self.assertTrue((self.d.last_fup_days > self.d.dis_days).all())
        for k in LABELS:
            cases = self.d[self.y[k] == 1]
            self.assertTrue((cases[k + "_days"] > cases.dis_days).all())
            self.assertTrue((cases[k + "_days"] <= 365).all())
            self.assertTrue((cases[k + "_days"] <= cases.last_fup_days).all())
            self.assertTrue(
                (cases.death.eq(0) | (cases[k + "_days"] <= cases.death_days)).all()
            )

    def test_boundary_and_competing_event(self):
        trial = pd.DataFrame(
            {
                "mi": [1] * 6,
                "mi_days": [3, 4, 365, 366, 40, 400],
                "stroke": [0] * 6,
                "stroke_days": [0] * 6,
                "last_fup_days": [380] * 6,
                "dis_days": [3] * 6,
                "death": [0, 0, 0, 0, 1, 0],
                "death_days": [380, 380, 380, 380, 20, 380],
            }
        )
        self.assertEqual(
            eligible(trial).tolist(), [False, True, True, True, False, False]
        )
        self.assertEqual(event(trial.iloc[:4], "mi").tolist(), [0, 1, 1, 0])

    def test_fasting(self):
        self.assertEqual(self.x.glucose.count(), 1951)
        valid = self.d.glucose_cond_bln.eq(1) & self.d.glucose_bln.notna()
        self.assertTrue(valid.equals(self.x.glucose.notna()))
        self.assertEqual(
            list(self.x),
            [
                "age",
                "male",
                "systolic",
                "diabetes",
                "prior_mi",
                "prior_stroke",
                "cholesterol",
                "glucose",
            ],
        )
        for spec in self.model["targets"].values():
            np.testing.assert_allclose(spec["medians"], self.x[self.dev].median())

    def test_cv_selection(self):
        cv = pd.read_csv(REPORTS / "validation.csv")
        folds = pd.read_csv(REPORTS / "folds.csv")
        self.assertEqual((len(cv), len(folds), len(self.test)), (18, 90, 18))
        for k in LABELS:
            avg = folds[folds.endpoint == k].groupby("model").logloss.mean()
            score = cv[cv.endpoint == k].set_index("model").logloss
            np.testing.assert_allclose(score, avg[score.index], atol=1e-9)
            self.assertEqual(score[FULL].idxmin(), self.model["targets"][k]["name"])

    def test_refit_and_metrics(self):
        actual = [
            predict_raw(row, self.model) for row in self.x[~self.dev].to_dict("records")
        ]
        for k, spec in self.model["targets"].items():
            clf = next(m for name, _, m in candidates() if name == spec["name"])
            fitted = clf.fit(self.x[self.dev], self.y[k][self.dev])
            p = fitted.predict_proba(self.x[~self.dev])[:, 1]
            np.testing.assert_allclose(
                p, [r[k]["probability"] for r in actual], atol=1e-9
            )
            y = self.y[k][~self.dev].to_numpy()
            r = self.test[
                (self.test.endpoint == k) & (self.test.model == spec["name"])
            ].iloc[0]
            for metric, val in {**scores(y, p), **operating(y, p, r.threshold)}.items():
                self.assertAlmostEqual(r[metric], val, places=8)

    def test_inputs(self):
        for key, value in [
            ("glucose", 120),
            ("diabetes", 2),
            ("age", True),
            ("cholesterol", None),
            ("systolic", float("nan")),
            ("extra", 1),
        ]:
            with self.assertRaises(ValueError):
                convert({**self.example, key: value})

    def test_single_feature(self):
        a = predict_raw(convert(self.example), self.model)
        b = predict_raw(convert(dict(self.example, glucose=9.3)), self.model)
        for k, values in {"mi": [2.58, 2.60], "stroke": [0.43, 0.47]}.items():
            self.assertEqual(
                [round(s[k]["probability"] * 100, 2) for s in [a, b]], values
            )
            for name in set(FEATURES) - {"glucose"}:
                self.assertEqual(
                    a[k]["log_odds_shap"][name], b[k]["log_odds_shap"][name]
                )

    def test_primary_contrast_and_post_hoc_pairs(self):
        from studies.elips.src.experiment import matched_pairs

        table = pd.read_csv(REPORTS / "glucose_pairs.csv")
        actual = pd.DataFrame(matched_pairs(self.x, self.y, self.dev))
        pd.testing.assert_frame_equal(actual, table, atol=1e-10, rtol=1e-9)
        self.assertEqual(len(table), 6)
        np.testing.assert_allclose(
            table.delta, table.with_glucose - table.without, atol=1e-10
        )
        primary = table[table.analysis == "primary"].set_index("endpoint")
        self.assertEqual(len(primary), 2)
        self.assertTrue(primary.C.eq(0.01).all())
        for endpoint in LABELS:
            row = self.test[self.test.endpoint == endpoint].set_index("model")
            self.assertAlmostEqual(
                primary.at[endpoint, "without"], row.at["Chol", "logloss"]
            )
            self.assertAlmostEqual(
                primary.at[endpoint, "with_glucose"], row.at["LR-0.01", "logloss"]
            )
            self.assertTrue((table.loc[table.endpoint == endpoint, "delta"] > 0).all())

    def test_experiment_population_and_fixed_model(self):
        r = json.loads((REPORTS / "experiment.json").read_text(encoding="utf-8"))
        self.assertEqual(r["early"]["n"] - r["early"]["fasting"], 176)
        self.assertEqual(r["late"]["n"] - r["late"]["fasting"], 312)
        self.assertEqual(r["early"]["prior_stroke"], 30)
        self.assertEqual(r["early"]["stroke_after_prior"], 0)
        self.assertEqual(r["late"]["early_contact"], 355)
        self.assertEqual(r["late"]["through_330_among_early"], 353)
        stroke = r["outcomes"]["stroke"]
        self.assertEqual(stroke["fold_events"], [2, 2, 2, 2, 3])
        self.assertEqual(stroke["sensitivity"]["fasting"]["events"], 5)
        self.assertEqual(stroke["cv_winner"], "LR-0.1")
        self.assertEqual(r["outcomes"]["mi"]["cv_winner"], "Prior")
        self.assertGreater(
            stroke["models"]["LR-0.1"]["test_loss"],
            stroke["models"]["Prior"]["test_loss"],
        )
        np.testing.assert_allclose(
            stroke["auc_minus_one"], [0.44462, 0.57762], atol=1e-5
        )
        a = predict_raw(convert(self.example), self.model)["stroke"]
        b = predict_raw(convert(dict(self.example, prior_stroke=1)), self.model)[
            "stroke"
        ]
        self.assertEqual(
            [round(s["probability"] * 100, 2) for s in (a, b)], [0.43, 0.19]
        )
        diff = [k for k in FEATURES if a["log_odds_shap"][k] != b["log_odds_shap"][k]]
        self.assertEqual(diff, ["prior_stroke"])

    def test_evidence(self):
        script = (ROOT / "web/evidence.js").read_text(encoding="utf-8")
        evidence = json.loads(
            script.strip().removeprefix("const EVIDENCE = ").removesuffix(";")
        )
        intervals = pd.read_csv(REPORTS / "intervals.csv")
        for k in LABELS:
            row = self.test[self.test.endpoint == k].set_index("model")
            np.testing.assert_allclose(
                evidence[k]["loss"], row.loc[["Exam", "Chol", "LR-0.01"], "logloss"]
            )
            delta = intervals[
                (intervals.metric == "logloss")
                & (intervals.endpoint == k)
                & (intervals.contrast == "LR-0.01 minus Chol")
            ]
            np.testing.assert_allclose(
                evidence[k]["deltas"][2],
                delta[["estimate", "lower", "upper"]].values[0],
            )
            self.assertAlmostEqual(evidence[k]["rate"], self.y[k][~self.dev].mean())

    def test_standalone(self):
        html = build()
        for token in (
            "fetch(",
            "XMLHttpRequest",
            "<script src=",
            "http://",
            "https://",
        ):
            self.assertNotIn(token, html)
        self.assertEqual(html.count("data:image/png;base64,"), 4)
        self.assertEqual(html.count("data:font/woff2;base64,"), 2)
        self.assertIn("NHEFS", html)
        self.assertIn("8 инсультов", html)

    def test_readme(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            results_table()
        self.assertIn(
            output.getvalue().strip(), (ROOT / "README.md").read_text(encoding="utf-8")
        )

    def test_observed_subgroups(self):
        checks = json.loads((REPORTS / "experiment.json").read_text())["outcomes"]
        both = (
            self.d.glucose_cond_bln.eq(1)
            & self.d.glucose_bln.notna()
            & self.d.cholesterol_bln.notna()
        )
        whole = self.x.notna().all(axis=1)
        self.assertFalse((whole & ~both).any())
        for label, contained, n in (
            ("both_labs", both, 858),
            ("all_features", whole, 850),
        ):
            mask = contained & ~self.dev
            self.assertEqual(mask.sum(), n)
            self.assertEqual(self.y.loc[mask, ["mi", "stroke"]].sum().tolist(), [20, 4])
            for k in LABELS:
                group = checks[k]["sensitivity"][label]
                self.assertEqual(group["n"], n)
                self.assertEqual(group["events"], self.y.loc[mask, k].sum())
                self.assertGreater(group["with_glucose"], group["without"])

    def test_site_omissions(self):
        self.assertNotIn("site", FEATURES)
        sites = json.loads((REPORTS / "experiment.json").read_text())["sites"]
        rows = pd.read_csv(REPORTS / "site_omissions.csv")
        self.assertEqual(len(rows), 8)
        self.assertEqual([s["site"] for s in sites], [1, 2, 3, 4])
        for site in sites:
            same = self.d.site.eq(site["site"])
            for name, phase in (("early", self.dev), ("late", ~self.dev)):
                self.assertEqual(site[name]["n"], (phase & same).sum())
                self.assertEqual(
                    site[name]["fasting"], self.x.loc[phase & same, "glucose"].count()
                )
            for key in LABELS:
                row = rows.set_index(["endpoint", "omitted_site"]).loc[
                    (key, site["site"])
                ]
                self.assertEqual(row.n, (~self.dev & ~same).sum())
                self.assertEqual(row.events, self.y.loc[~self.dev & ~same, key].sum())
                self.assertAlmostEqual(row.delta, row.with_glucose - row.without)
                self.assertAlmostEqual(row.delta, site["omitted"][key])

    def test_sensitivity_table(self):
        rows = pd.read_csv(REPORTS / "sensitivity.csv")
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for (subset, endpoint), part in rows.groupby(["subset", "endpoint"]):
            loss = part.set_index("model").logloss
            pair = f"{loss['Chol']:.5f} → {loss['LR-0.01']:.5f}".replace(".", ",")
            self.assertIn(pair, text, (subset, endpoint))

    @unittest.skipUnless(shutil.which("node"), "Node.js required for JS parity")
    def test_browser_engine(self):
        js = MODEL.read_text(encoding="utf-8") + (ROOT / "web/engine.js").read_text(
            encoding="utf-8"
        )
        js += """
const batch = JSON.parse(require("fs").readFileSync(0,"utf8"));
console.log(JSON.stringify([evaluate(convert(batch.example)),...batch.rows.map(evaluate)]));
"""
        test = self.x[~self.dev]
        batch = {
            "example": self.example,
            "rows": json.loads(test.to_json(orient="records", double_precision=15)),
        }
        results = json.loads(
            subprocess.check_output(
                ["node", "-e", js], input=json.dumps(batch).encode("utf-8")
            )
        )
        self.assertEqual(len(results), 1255)
        for r, features in zip(results, [self.example] + test.to_dict("records")):
            expected = predict_raw(features, self.model)
            for k in LABELS:
                self.assertAlmostEqual(
                    r[k]["probability"], expected[k]["probability"], places=10
                )
                for col in FEATURES:
                    self.assertAlmostEqual(
                        r[k]["log_odds_shap"][col],
                        expected[k]["log_odds_shap"][col],
                        places=10,
                    )


if __name__ == "__main__":
    unittest.main()
