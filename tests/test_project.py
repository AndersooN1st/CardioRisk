"""Integration checks with the standard library only. No raw files or network."""

import csv
import json
import math
import re
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from src import ROOT, STUDIES
from src.bundle import browser_data, build, read
from src.predict import predict


class Integration(unittest.TestCase):
    def test_experiment_without_patient_or_ml_packages(self):
        args = [sys.executable, "-X", "utf8", "-S", "-m", "src.experiment"]
        report = json.loads(read("studies/elips/reports/experiment.json"))
        public = json.loads(
            subprocess.check_output([*args, "--json"], cwd=ROOT, encoding="utf-8")
        )
        self.assertEqual(report, public)
        js = read("studies/elips/web/evidence.js").strip()
        ui = json.loads(js.removeprefix("const EVIDENCE = ").removesuffix(";"))
        self.assertEqual(public, ui["experiment"])
        text = subprocess.check_output(args, cwd=ROOT, encoding="utf-8")
        for value in ("+0.000136", "+0.000030", "событий 8", "включают ноль"):
            self.assertIn(value, text)
        for k in ("mi", "stroke"):
            esm = public["outcomes"][k]
            self.assertLess(esm["delta_interval"][0], 0)
            self.assertGreater(esm["delta_interval"][1], 0)
            self.assertEqual(esm["delta_interval"], ui[k]["deltas"][2][1:])
            self.assertEqual(sum(esm["fold_events"]), public["early"]["events"][k])
            self.assertEqual(
                sum(r["events"] for r in esm["tertiles"]), public["late"]["events"][k]
            )
            self.assertEqual(
                len(
                    [
                        r
                        for r in public["pairs"]
                        if r["endpoint"] == k and r["analysis"] == "primary"
                    ]
                ),
                1,
            )

    def test_cli_profiles(self):
        for study, expected, horizon in [
            ("nhefs", (3.43, 1.21), {"horizon_days": 3652}),
            ("elips", (2.58, 0.43), {"end_day_from_study_baseline": 365}),
        ]:
            with self.subTest(study=study):
                args = [] if study == "nhefs" else ["--study", study]
                output = subprocess.check_output(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-S",
                        "-m",
                        "src.predict",
                        "--json",
                        *args,
                    ],
                    cwd=ROOT,
                    encoding="utf-8",
                )
                result = json.loads(output)
                self.assertEqual(study, result["study"])
                self.assertIn(study.upper(), result["notice"])
                self.assertEqual(
                    {k: v for k, v in result.items() if "day" in k}, horizon
                )
                for endpoint, percent in zip(("mi", "stroke"), expected):
                    self.assertAlmostEqual(
                        result["results"][endpoint]["probability"] * 100,
                        percent,
                        places=2,
                    )

    def test_no_cross_study_profiles(self):
        for study, other in [("elips", "nhefs"), ("nhefs", "elips")]:
            with self.assertRaises(ValueError):
                predict(study, ROOT / "studies" / other / "profiles" / "example.json")
        with self.assertRaises(ValueError):
            predict("all")

    def test_web_data_up_to_date(self):
        self.assertEqual(browser_data(), read("web/studies.js"))
        html = build()
        self.assertIn(browser_data(), html)
        self.assertIn('id="nhefs" aria-pressed="true"', html)
        for study in STUDIES:
            self.assertIn(f'id="{study}Report"', html)
            self.assertIn(read(f"studies/{study}/models/coefficients.js").strip(), html)
        for token in (
            "localStorage",
            "sessionStorage",
            "sendBeacon",
            "<script src=",
            "http://",
            "https://",
        ):
            self.assertNotIn(token, html)

    def test_main_results_match_reports(self):
        summary = (
            read("README.md").split("## Главный результат", 1)[1].split("\n## ", 1)[0]
        )
        rows = [
            line.split("|")
            for line in summary.splitlines()
            if line.startswith(("| NHEFS |", "| ELIPS |"))
        ]
        self.assertEqual(len(rows), 4)
        for study, contrast, decimals in [
            ("nhefs", "LR-0.1 minus Exam", 5),
            ("elips", "LR-0.01 minus Chol", 6),
        ]:
            path = ROOT / "studies" / study / "reports" / "intervals.csv"
            with path.open(encoding="utf-8", newline="") as stream:
                report = {
                    r["endpoint"]: r
                    for r in csv.DictReader(stream)
                    if r["metric"] == "logloss" and r["contrast"] == contrast
                }
            for endpoint, label in [("mi", "инфаркт"), ("stroke", "инсульт")]:
                with self.subTest(study=study, endpoint=endpoint):
                    (row,) = [
                        r
                        for r in rows
                        if r[1].strip().lower() == study and label in r[3].lower()
                    ]
                    values = [
                        f"{float(report[endpoint][k]):+.{decimals}f}".replace(
                            ".", ","
                        ).replace("-", "−")
                        for k in ("estimate", "lower", "upper")
                    ]
                    self.assertEqual(row[4].strip(), values[0])
                    self.assertEqual(row[5].strip(), f"[{values[1]}, {values[2]}]")

    def test_review_results_and_download(self):
        docs = read("README.md")
        self.assertIn(
            "https://github.com/AndersooN1st/CardioRisk/archive/refs/heads/main.zip",
            docs,
        )
        for token in ("2,87%", "858", "6,46%", "2,98%"):
            for name in ("README.md", "DEFENSE.md", "docs/AUDIT.md"):
                self.assertIn(token, read(name))
        for path in ("models/coefficients.js", "reports/cohort.json"):
            self.assertNotIn(b"\r", (ROOT / "studies/nhefs" / path).read_bytes())

    def test_loss_influence_matches_reports(self):
        for study, baseline, extended in (
            ("nhefs", "Exam", "LR-0.1"),
            ("elips", "Chol", "LR-0.01"),
        ):
            folder = ROOT / "studies" / study / "reports"
            with (folder / "test.csv").open(encoding="utf-8", newline="") as stream:
                test = {(r["endpoint"], r["model"]): r for r in csv.DictReader(stream)}
            with (folder / "loss_influence.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertCountEqual([r["endpoint"] for r in rows], ["mi", "stroke"])
            for row in rows:
                key = row["endpoint"]
                self.assertEqual(
                    (row["baseline"], row["extended"]), (baseline, extended)
                )
                ref, full = test[key, baseline], test[key, extended]
                delta = float(full["logloss"]) - float(ref["logloss"])
                self.assertAlmostEqual(float(row["delta"]), delta, places=9)
                self.assertEqual(int(row["events"]), int(full["tp"]) + int(full["fn"]))
                self.assertEqual(
                    int(row["n"]),
                    sum(int(full[col]) for col in ("tp", "fp", "tn", "fn")),
                )
                values = [
                    f"{float(row[col]):+.6f}".replace(".", ",").replace("-", "−")
                    for col in ("delta", "min_delta", "max_delta")
                ]
                values.append(f"{row['improved']} из {row['events']}")
                for name in ("README.md", "docs/AUDIT.md"):
                    self.assertIn(" | ".join(values), read(name))

    def test_profile_walkthrough(self):
        from studies.nhefs.src.predict import DEFAULT, convert, predict_raw, read_model

        profile = json.loads(DEFAULT.read_text(encoding="utf-8"))
        features = convert(profile)
        self.assertAlmostEqual(features["BMI"], 25.56, places=2)
        self.assertAlmostEqual(features["TOTCHOL"], 224.286, places=3)
        model = read_model()
        score = predict_raw(features, model)["mi"]
        phi = score["log_odds_shap"]
        self.assertAlmostEqual(phi["TOTCHOL"], 0.01921, places=5)
        self.assertAlmostEqual(sum(phi.values()), 0.76864, places=5)
        logit = model["targets"]["mi"]["base"] + sum(phi.values())
        self.assertAlmostEqual(logit, -3.33836, places=5)
        self.assertAlmostEqual(1 / (1 + math.exp(-logit)), score["probability"])
        self.assertEqual(f"{score['probability']:.2%}", "3.43%")
        changed = predict_raw(convert({**profile, "cholesterol": 7.8}), model)["mi"]
        self.assertEqual(f"{changed['probability']:.2%}", "5.66%")

    def test_supplements_and_materials(self):
        for study in STUDIES:
            extra = read(f"studies/{study}/reports/supplement.json")
            self.assertIn(extra.strip(), browser_data())
            self.assertEqual(set(json.loads(extra)), {"mi", "stroke"})
        questions = re.findall(
            r"^### (\d+)\. ", read("docs/QUESTIONS.md"), re.MULTILINE
        )
        self.assertEqual(list(map(int, questions)), list(range(1, 56)))
        self.assertEqual(
            len(re.findall(r"^## \d+ /", read("docs/GUIDE.md"), re.MULTILINE)), 12
        )
        with zipfile.ZipFile(ROOT / "docs/CardioRisk.pptx") as deck:
            self.assertIsNone(deck.testzip())
            props = ET.fromstring(deck.read("docProps/app.xml"))
            self.assertEqual(props.findtext("{*}Slides"), "18")
            self.assertEqual(props.findtext("{*}Notes"), "18")
            size = ET.fromstring(deck.read("ppt/presentation.xml")).find("{*}sldSz")
            self.assertEqual(9 * int(size.get("cx")), 16 * int(size.get("cy")))
            self.assertEqual(size.get("type"), "screen16x9")
            self.assertEqual(
                len(
                    [
                        s
                        for s in deck.namelist()
                        if re.fullmatch(r"ppt/slides/slide\d+\.xml", s)
                    ]
                ),
                18,
            )
            for i in range(1, 19):
                note = ET.fromstring(deck.read(f"ppt/notesSlides/notesSlide{i}.xml"))
                self.assertGreater(len("".join(note.itertext())), 70)

    def test_notebooks_are_ready_to_read(self):
        readme = read("README.md")
        for name in ("01_nhefs_eda", "02_elips_eda"):
            path = f"notebooks/{name}.ipynb"
            with self.subTest(notebook=name):
                self.assertIn(f"]({path})", readme)
                cells = json.loads(read(path))["cells"]
                code = [cell for cell in cells if cell["cell_type"] == "code"]
                self.assertTrue(code)
                for cell in code:
                    self.assertIsNotNone(cell["execution_count"], cell.get("id"))
                outputs = [out for cell in code for out in cell["outputs"]]
                self.assertFalse(any(out["output_type"] == "error" for out in outputs))
                self.assertTrue(
                    any("image/png" in out.get("data", {}) for out in outputs)
                )

    def test_local_links(self):
        docs = [ROOT / "README.md", ROOT / "DEFENSE.md"]
        docs.extend((ROOT / "docs").glob("*.md"))
        docs.extend((ROOT / "studies").rglob("*.md"))
        for path in docs:
            for href in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if href.startswith(("https://", "http://", "#")):
                    continue
                target = Path(path.parent, href.split("#")[0]).resolve()
                self.assertTrue(
                    target.is_relative_to(ROOT) and target.is_file(), (path, href)
                )

    def test_all_experiment_tables(self):
        root = read("README.md")
        for study, size in (("nhefs", 12), ("elips", 9)):
            report = read(f"studies/{study}/README.md")
            tables = re.findall(
                r"### [^\n]+\n\| Модель \| CV loss[^\n]*\n(?:\|.*\n)+", report
            )
            self.assertEqual(len(tables), 2)
            for table in tables:
                self.assertEqual(len(table.splitlines()), size + 3)
                self.assertIn(table.strip(), root)


if __name__ == "__main__":
    unittest.main()
