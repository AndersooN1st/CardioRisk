"""Regression tests. No individual records are written to disk by the tests."""

import json
import shutil
import subprocess
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.bundle import build
from studies.nhefs.src.data import (
    FEATURES,
    HORIZON,
    REPORTS,
    ROOT,
    SEED,
    cohort,
    day,
    diagnosis,
    folds,
    follow_up,
    measurement,
    outcome,
    split,
)
from studies.nhefs.src.metrics import bootstrap, operating, scores
from studies.nhefs.src.models import CANDIDATES
from studies.nhefs.src.predict import DEFAULT, MODEL, convert, predict_raw, read_model


class LabelTests(unittest.TestCase):
    def test_follow_up_boundaries_and_same_day_death(self):
        self.assertEqual(outcome(HORIZON, None), (1, HORIZON))
        self.assertEqual(outcome(HORIZON + 1, None), (0, HORIZON))
        self.assertEqual(outcome(350, 350), (1, 350))
        self.assertEqual(outcome(351, 350), (2, 350))
        self.assertEqual(outcome(None, 350), (2, 350))
        self.assertEqual(outcome(0, None), (0, HORIZON))

    def test_code_prefixes(self):
        for raw in [
            "P4109 ",
            "R4109 ",
            " 41092",
            " 435  ",
            " 43400",
            " 438  ",
            "999999",
            "      ",
        ]:
            self.assertIsNone(diagnosis(raw))
        self.assertEqual(diagnosis(" 4109 "), "mi")
        for code in [" 4349 ", " 430  ", " 431  ", " 436  ", " 43401"]:
            self.assertEqual(diagnosis(code), "stroke")

    def test_use_original_measurements_only(self):
        for missing in ["88880", "99990", "01781", "77777", "     "]:
            self.assertTrue(np.isnan(measurement(missing, 1, 4, 5)))
        self.assertEqual(measurement("01780", 1, 4, 5), 178)
        self.assertEqual(measurement("17350", 1, 4, 5, 1000), 1.735)

    def test_followup(self):
        v = list(" " * 272)
        v[16] = "1"
        v[32:40] = "01017545"
        self.assertEqual(follow_up("".join(v)), "first_interview")
        v[108:114] = "010183"
        v[116:118] = "01"
        self.assertEqual(follow_up("".join(v)), "short_followup")
        v[165:171] = "050187"
        v[173:175] = "01"
        self.assertEqual(follow_up("".join(v)), (day("010175"), None))
        v[16] = "3"
        self.assertEqual(follow_up("".join(v)), "death_date")
        v[60:66] = "021080"
        self.assertEqual(follow_up("".join(v)), (day("010175"), day("021080")))
        self.assertIsNone(day("029999"))


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.example = json.loads(DEFAULT.read_text(encoding="utf-8"))

    def test_units(self):
        data = convert(self.example)
        self.assertEqual(data["ALBUMIN"], 43)
        self.assertEqual(data["HGB"], 146)
        self.assertAlmostEqual(data["TOTCHOL"], 224.286)
        self.assertAlmostEqual(data["BMI"], 81 / 1.78**2)
        self.assertEqual(list(data), FEATURES)

    def test_invalid_inputs(self):
        for bad in (
            {"male": True},
            {"age": 75},
            {"age": 42.2},
            {"hemoglobin": 14},
            {"systolic": 84, "diastolic": 84},
            {"albumin": 4},
            {"weight": 40, "height": 200},
            {"albumin": float("nan")},
            {"cholesterol": 214},
            {"extra": "abc"},
            {"pulse": None},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                convert(self.example | bad)
        with self.assertRaises(ValueError):
            convert({})

    def test_offline(self):
        page = build()
        self.assertEqual(page.count("data:image/png;base64,"), 4)
        for tag in ["fetch(", "XMLHttpRequest", "<script src=", "https://", "http://"]:
            self.assertNotIn(tag, page)
        self.assertEqual(page.count("data:font/woff2;base64,"), 2)
        self.assertIn("const EVIDENCE = ", page)
        self.assertIn("const anatomy = ", page)
        self.assertIn(MODEL.read_text(encoding="utf-8").strip(), page)

    def test_demo_predictions(self):
        p = predict_raw(convert(self.example), read_model())
        self.assertEqual(f"{p['mi']['probability']:.2%}", "3.43%")
        self.assertEqual(f"{p['stroke']['probability']:.2%}", "1.21%")


class Estimates(unittest.TestCase):
    def test_bootstrap_against_explicit_resampling(self):
        y = np.array([0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0])
        p = np.array([0.1, 0.5, 0.5, 0.6, 0.6, 0.6, 0.5, 0.45, 0.4, 0.7, 0.1])
        q = np.full_like(p, y.mean())
        draws = 100
        predictions = {
            "LR": p,
            "Exam": q,
            "LR-0.1": p,
            "Chol": p,
            "AgeSex": q,
            "Prior": q,
        }
        stats = list(bootstrap(y, predictions, "LR", n=draws))
        rng = np.random.default_rng(SEED)
        indices = []
        for group in [1, 0]:
            idx = np.flatnonzero(y == group)
            n = len(idx)
            mult = rng.multinomial(n, np.full(n, 1 / n), size=draws)
            indices.append([np.repeat(idx, m) for m in mult])
        a = np.array([roc_auc_score(y[i], p[i]) for i in np.hstack(indices)])
        np.testing.assert_allclose(
            [stats[0]["lower"], stats[0]["upper"]], np.quantile(a, [0.025, 0.975])
        )
        np.testing.assert_allclose(
            [stats[3]["lower"], stats[3]["upper"]], np.quantile(a - 0.5, [0.025, 0.975])
        )


class HeldOut(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.events, cls.info = cohort()
        cls.dev, cls.test = split(cls.events)
        cls.models = read_model()
        cls.rows = cls.x.iloc[cls.test].to_dict("records")
        cls.out = [predict_raw(row, cls.models) for row in cls.rows]

    def test_fixed_model_stroke_labels(self):
        saved = json.loads((REPORTS / "supplement.json").read_text())
        rows = pd.read_csv(REPORTS / "stroke_definitions.csv")
        self.assertEqual(list(rows.definition), ["primary", "no_436"])
        self.assertEqual(rows.model.tolist(), ["LR-1", "LR-1"])
        self.assertEqual(rows.threshold.nunique(), 1)
        prob = np.array([o["stroke"]["probability"] for o in self.out])
        selected = prob >= rows.threshold.iloc[0]
        self.assertEqual(selected.sum(), 604)
        event = self.events["stroke"].iloc[self.test]
        for i, truth in enumerate((event.status.eq(1), event.narrow_stroke)):
            actual = truth.to_numpy(bool)
            row = rows.iloc[i]
            self.assertEqual(
                (actual.sum(), actual[selected].sum()), [(56, 39), (25, 18)][i]
            )
            self.assertEqual(row.selected, selected.sum())
            self.assertEqual(row.tp, actual[selected].sum())
            self.assertEqual(row.fn, actual[~selected].sum())
            self.assertEqual(row.fp, (~actual[selected]).sum())
            self.assertAlmostEqual(row.ppv, actual[selected].mean())
            self.assertAlmostEqual(row.auc, roc_auc_score(actual, prob))
            for key in ("ppv", "auc", "threshold", "selected", "events", "tp", "fp"):
                self.assertAlmostEqual(row[key], saved["stroke"]["definitions"][i][key])

    def test_relative_loss_reduction(self):
        saved = json.loads((REPORTS / "supplement.json").read_text())
        table = pd.read_csv(REPORTS / "test.csv").set_index(["endpoint", "model"])
        loss = table.loc["mi", "logloss"]
        ratio = (loss["Exam"] - loss["LR-0.1"]) / loss["Exam"]
        self.assertAlmostEqual(ratio, saved["mi"]["relative_reduction"])
        self.assertEqual(round(100 * ratio, 2), 2.87)

    def test_repeated_out_of_fold(self):
        from studies.nhefs.src.supplement import repeat

        frame = pd.read_csv(REPORTS / "repeats.csv")
        saved = json.loads((REPORTS / "supplement.json").read_text())
        original = pd.read_csv(REPORTS / "test.csv").set_index(["endpoint", "model"])
        for k, table in self.events.items():
            runs = frame[frame.endpoint == k]
            self.assertEqual(list(runs.seed), list(range(43, 73)))
            self.assertTrue((runs.n == len(self.dev)).all())
            self.assertTrue(
                (runs.events == table.iloc[self.dev].status.eq(1).sum()).all()
            )
            np.testing.assert_allclose(runs.delta, runs.panel - runs.exam, atol=1e-10)
            np.testing.assert_allclose(saved[k]["deltas"], runs.delta)
            self.assertAlmostEqual(saved[k]["median"], runs.delta.median())
            self.assertEqual(saved[k]["improved"], sum(runs.delta < 0))
            for step in saved[k]["steps"]:
                self.assertAlmostEqual(
                    original.loc[(k, step["model"]), "logloss"], step["loss"]
                )
            for i in [0, -1]:
                ref = repeat(
                    self.x.iloc[self.dev], table.iloc[self.dev], int(runs.iloc[i].seed)
                )
                self.assertAlmostEqual(ref["delta"], runs.iloc[i].delta, places=10)

    def test_flow_and_features(self):
        self.assertEqual(self.info["people"], 14407)
        self.assertEqual(sum(self.info["excluded"].values()), 3058)
        self.assertEqual(self.x.shape, (11349, 9))
        self.assertEqual(list(self.x), self.models["features"])
        self.assertEqual(len(set(self.dev) & set(self.test)), 0)
        self.assertEqual(len(np.union1d(self.dev, self.test)), len(self.x))
        self.assertEqual(self.x.ALBUMIN.isna().sum(), 2816)
        self.assertEqual(self.x.TOTCHOL.isna().sum(), 334)
        self.assertEqual(
            set(self.x.columns),
            {
                "AGE",
                "SEX",
                "SYSBP",
                "DIABP",
                "BMI",
                "HEARTRTE",
                "TOTCHOL",
                "ALBUMIN",
                "HGB",
            },
        )

    def test_defence_counts(self):
        self.assertEqual(self.info["hospital_abstracts"], 34127)
        self.assertEqual(self.info["stroke_without_436"], 93)
        self.assertEqual(self.info["all_labs"], 7826)
        self.assertEqual(self.info["incomplete_history"], 5007)
        for key, deaths in [("mi", 1437), ("stroke", 1451)]:
            table = self.events[key]
            self.assertEqual(table.status.eq(2).sum(), deaths)
            self.assertTrue(table.days.between(1, HORIZON).all())
            self.assertTrue((table.loc[table.status.eq(0), "days"] == HORIZON).all())
        self.assertTrue(
            self.events["stroke"]
            .loc[self.events["stroke"].narrow_stroke, "status"]
            .eq(1)
            .all()
        )

    def test_documented_tables_and_links(self):
        import contextlib
        import io
        import re

        from studies.nhefs.src.report import results_table

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            results_table()
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(output.getvalue().strip(), readme)
        for href in re.findall(r"\]\(([^)]+)\)", readme):
            if not href.startswith("https://"):
                path, _, anchor = href.partition("#")
                target = ROOT / path if path else ROOT / "README.md"
                self.assertTrue(target.is_file(), href)
                if anchor:
                    text = target.read_text(encoding="utf-8")
                    headings = re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE)
                    slugs = {
                        re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")
                        for h in headings
                    }
                    self.assertIn(anchor, slugs, href)

    def test_event_influence(self):
        from src.stability import fixed_model_checks

        table = pd.read_csv(REPORTS / "event_influence.csv").set_index("endpoint")
        model = read_model()
        predicted = [
            predict_raw(row, model) for row in self.x.iloc[self.test].to_dict("records")
        ]
        for k in ("mi", "stroke"):
            truth = self.events[k].iloc[self.test].status.eq(1).to_numpy(dtype=int)
            pred = np.array([r[k]["probability"] for r in predicted])
            self.assertEqual(table.at[k, "events"], truth.sum())
            self.assertEqual(table.at[k, "model"], model["targets"][k]["name"])
            np.testing.assert_allclose(
                fixed_model_checks(truth, pred)["auc_minus_one"],
                [table.at[k, "auc_min"], table.at[k, "auc_max"]],
                atol=1e-9,
            )

    def test_no_fold_leakage(self):
        for key, (n, n_test) in {"mi": (311, 78), "stroke": (226, 56)}.items():
            ev = self.events[key].status
            self.assertFalse((ev == -1).any())
            y = ev.eq(1).to_numpy()
            self.assertEqual(y.sum(), n)
            self.assertEqual(y[self.test].sum(), n_test)
            seen = []
            for train, val in folds(self.dev, y):
                self.assertFalse(set(train) & set(val))
                self.assertEqual(set(train) | set(val), set(self.dev))
                seen.extend(val)
                model = CANDIDATES[5].fit(
                    self.x.iloc[train], self.events[key].iloc[train]
                )
                np.testing.assert_allclose(
                    model[0].statistics_, self.x.iloc[train].median()
                )
            self.assertCountEqual(seen, self.dev.tolist())

    def test_reconstruct_metrics_and_selection(self):
        cv = pd.read_csv(REPORTS / "validation.csv")
        runs = pd.read_csv(REPORTS / "folds.csv")
        performance = pd.read_csv(REPORTS / "test.csv")
        self.assertEqual(len(runs), 120)
        self.assertEqual(len(performance), 24)
        for key, m in self.models["targets"].items():
            table = cv[cv.endpoint == key].set_index("model")
            means = runs.loc[runs.endpoint == key].groupby("model").logloss.mean()
            np.testing.assert_allclose(table.logloss, means[table.index], atol=1e-9)
            choices = table[table.index.str.startswith("LR-")]
            self.assertEqual(choices.logloss.idxmin(), m["name"])
            r = performance[
                (performance.endpoint == key) & (performance.model == m["name"])
            ].iloc[0]
            y = self.events[key].status.eq(1).to_numpy(dtype=int)[self.test]
            p = np.array([row[key]["probability"] for row in self.out])
            self.assertAlmostEqual(r.threshold, table.loc[m["name"], "cut"])
            for name, value in (scores(y, p) | operating(y, p, r.threshold)).items():
                self.assertAlmostEqual(r[name], value, places=8)
            cfg = next(c for c in CANDIDATES if c.name == m["name"])
            refit = cfg.fit(self.x.iloc[self.dev], self.events[key].iloc[self.dev])
            np.testing.assert_allclose(
                refit.predict_proba(self.x.iloc[self.test])[:, 1], p, atol=1e-8
            )

    def test_linear_shap_against_library(self):
        import shap

        for key, m in self.models["targets"].items():
            dev = self.x.iloc[self.dev].to_numpy()
            test = self.x.iloc[self.test].to_numpy()
            d = np.where(np.isnan(dev), m["medians"], dev)
            t = np.where(np.isnan(test), m["medians"], test)
            w = np.array(m["coef"])
            model = (w, m["base"] - w @ np.array(m["center"]))
            explainer = shap.LinearExplainer(
                model, shap.maskers.Independent(d, max_samples=len(d))
            )
            expected = explainer(t)
            contributions = [
                list(row[key]["log_odds_shap"].values()) for row in self.out
            ]
            np.testing.assert_allclose(expected.values, contributions, atol=1e-10)
            np.testing.assert_allclose(expected.base_values, m["base"], atol=1e-10)

    @unittest.skipUnless(shutil.which("node"), "Node.js optional for JS parity")
    def test_javascript(self):
        # Scores travel through a local pipe, never a network or a row-level file.
        js = MODEL.read_text(encoding="utf-8") + (ROOT / "web" / "engine.js").read_text(
            encoding="utf-8"
        )
        js += """
const fs = require('node:fs');
const {rows,profile} = JSON.parse(fs.readFileSync(0,'utf-8'));
const all = [...rows,convert(profile)].map(row => {
  const out = evaluate(row);
  return [out.mi.probability,out.stroke.probability];
});
console.log(JSON.stringify(all));
"""
        raw = json.loads(
            self.x.iloc[self.test].to_json(orient="records", double_precision=15)
        )
        example = json.loads(DEFAULT.read_text(encoding="utf-8"))
        result = subprocess.run(
            ["node", "-e", js],
            input=json.dumps({"rows": raw, "profile": example}),
            text=True,
            encoding="utf-8",
            capture_output=True,
            check=True,
        )
        py = self.out + [predict_raw(convert(example), self.models)]
        np.testing.assert_allclose(
            json.loads(result.stdout),
            [[row[key]["probability"] for key in ["mi", "stroke"]] for row in py],
            atol=1e-10,
            rtol=0,
        )


if __name__ == "__main__":
    unittest.main()
