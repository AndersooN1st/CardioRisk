"""Rebuild descriptive figures from the ELIPS cohort and aggregate results."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from threadpoolctl import threadpool_limits

from .data import REPORTS, cohort
from .experiment import experiment
from .predict import LABELS, read_model

BLUE = "#2066A4"
RED = "#BD4343"
INK = "#142C40"
COLORS = [RED, BLUE]
NAMES = {
    "age": "Возраст",
    "male": "Пол",
    "systolic": "Систолическое АД",
    "diabetes": "Диабет",
    "prior_mi": "Инфаркт в анамнезе",
    "prior_stroke": "Инсульт в анамнезе",
    "cholesterol": "Общий холестерин",
    "glucose": "Глюкоза натощак",
}
plt.rcParams.update(
    {
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd9e1",
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "font.size": 10,
        "axes.titlepad": 12,
    }
)


def canvas(title, rows=1, width=11, height=4):
    fig, ax = plt.subplots(rows, 2, figsize=(width, height), layout="constrained")
    fig.suptitle(title, fontsize=15, weight="bold")
    return fig, ax


def save(fig, name):
    fig.supxlabel(
        "Данные ELIPS  ·  Carballo et al., PLOS ONE, 2019  ·  DOI 10.1371/journal.pone.0211464.s004",
        fontsize=8,
        color="#516779",
    )
    fig.savefig(
        REPORTS / (name + ".png"), dpi=135, bbox_inches="tight", pad_inches=0.16
    )
    plt.close(fig)


def eda(x, events):
    fig, axes = canvas("Первое обследование  ·  2 439 участников", rows=2, height=6)
    for ax, col, unit, c in zip(
        axes.flat,
        ["age", "systolic", "cholesterol", "glucose"],
        ["лет", "мм рт. ст.", "ммоль/л", "ммоль/л"],
        COLORS * 2,
    ):
        a = x[col].dropna()
        bins = 32
        ax.hist(a, bins=bins, color=c, rwidth=0.91)
        ax.axvline(a.median(), ls="--", color=INK, lw=1.4)
        ax.set_title(f"{NAMES[col]}, {unit}", loc="left")
        ax.set_ylabel("Участники")
        ax.text(
            0.98,
            0.94,
            f"Медиана {a.median():g}\nПропуски {len(x) - len(a)}",
            ha="right",
            va="top",
            transform=ax.transAxes,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )
    save(fig, "distributions")

    fig, axes = canvas("События после выписки до 365-го дня", height=3.15)
    for ax, (key, name), color in zip(axes, LABELS.items(), COLORS):
        a = events[key].value_counts().reindex([0, 1])
        bars = ax.barh(
            ["Нет записи", "Есть запись"], a, color=["#c2d1dd", color], height=0.49
        )
        ax.bar_label(bars, labels=[f"{n} ({n / len(x):.2%})" for n in a], padding=5)
        ax.set_xlim(0, len(x) * 1.35)
        ax.set_title(name)
        ax.set_xlabel("Участники")
    save(fig, "outcomes")


def primary_frame(file, models):
    df = pd.read_csv(REPORTS / file)
    return df[
        df.model
        == df.endpoint.map({k: m["name"] for k, m in models["targets"].items()})
    ].set_index("endpoint")


def confusion(performance):
    fig, axes = canvas("Ошибки на поздней фазе  ·  1 254 участника", height=4.2)
    for ax, (key, label), color in zip(axes, LABELS.items(), COLORS):
        r = performance.loc[key]
        mat = np.array([[r.tn, r.fp], [r.fn, r.tp]], dtype=int)
        from matplotlib.colors import LinearSegmentedColormap

        ax.imshow(
            np.sqrt(mat),
            cmap=LinearSegmentedColormap.from_list("heat", ["#f0f5f8", color]),
            vmin=0,
        )
        for (i, j), n in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]}\n{n}",
                ha="center",
                va="center",
                weight="bold",
                color="white" if n > mat.max() * 0.35 else INK,
                fontsize=13,
            )
        ax.set_xticks([0, 1], ["Ниже порога", "На пороге и выше"])
        ax.set_yticks([0, 1], ["Нет записи", "Событие"])
        ax.set_title(f"{label}\nПорог {r.threshold:.3%}", fontsize=11)
    save(fig, "confusion")


def figures():
    cal = pd.read_csv(REPORTS / "calibration.csv")
    importance = pd.read_csv(REPORTS / "importance.csv")
    fig, axes = canvas("Калибровка  ·  в каждой трети по 418 человек", height=4.45)
    for ax, (key, label), color in zip(axes, LABELS.items(), COLORS):
        s = cal[cal.endpoint == key]
        j = np.arange(3)
        ax.errorbar(
            j + 0.09,
            s.observed,
            yerr=[s.observed - s.lower, s.upper - s.observed],
            fmt="o",
            capsize=6,
            color=color,
            label="Доля событий и 95% ДИ Уилсона",
        )
        ax.scatter(
            j - 0.09, s.predicted, marker="D", s=32, color=INK, label="Средний прогноз"
        )
        ax.set_xticks(
            j,
            [
                f"{t}\n{n} из 418"
                for t, n in zip(["Нижняя", "Средняя", "Верхняя"], s.events)
            ],
        )
        ax.set(
            xlim=(-0.5, 2.5), ylim=(0, 0.085), xlabel="Треть по возрастанию прогноза"
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.yaxis.grid(color="#e6ebf0")
        ax.set_axisbelow(True)
        ax.set_title(label)
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    save(fig, "calibration")
    fig, axes = canvas("Средние абсолютные вклады  ·  разные шкалы осей", height=4.8)
    for ax, (key, label), color in zip(axes, LABELS.items(), COLORS):
        s = importance[importance.endpoint == key].sort_values("mean_abs_shap")
        ax.barh(s.feature.map(NAMES), s.mean_abs_shap, color=color, height=0.64)
        ax.set_title(label)
        ax.set_xlim(0, s.mean_abs_shap.max() * 1.12)
        ax.set_xlabel("Средний |SHAP| в логарифмах шансов")
    save(fig, "importance")


def web_evidence(experiment_data):
    """Only aggregate held-out results are included in the offline demonstration."""

    def rows(filename):
        with (REPORTS / filename).open(encoding="utf-8") as file:
            return list(csv.DictReader(file))

    tests = rows("test.csv")
    intervals = rows("intervals.csv")
    data = {}
    for key in LABELS:
        loss = {r["model"]: float(r["logloss"]) for r in tests if r["endpoint"] == key}
        changes = {
            r["contrast"]: [float(r[name]) for name in ("estimate", "lower", "upper")]
            for r in intervals
            if r["endpoint"] == key and r["metric"] == "logloss"
        }
        data[key] = {
            "rate": next(float(r["observed"]) for r in tests if r["endpoint"] == key),
            "loss": [loss[name] for name in ("Exam", "Chol", "LR-0.01")],
            "deltas": [
                changes[name]
                for name in (
                    "Chol minus Exam",
                    "LR-0.01 minus Exam",
                    "LR-0.01 minus Chol",
                )
            ],
        }
    data["experiment"] = experiment_data
    dest = Path(__file__).resolve().parents[1] / "web" / "evidence.js"
    content = "const EVIDENCE = " + json.dumps(data, indent=2) + ";\n"
    dest.write_text(content, encoding="utf-8", newline="\n")


def results_table():
    cv = pd.read_csv(REPORTS / "validation.csv")
    test = pd.read_csv(REPORTS / "test.csv")
    log = cv.merge(
        test, on=["model", "endpoint"], suffixes=("_cv", ""), validate="one_to_one"
    )
    lines = [
        "| Модель | CV loss | Тест loss | ROC-AUC | AP | Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        print(f"\n### {label}\n" + "\n".join(lines))
        for r in log[log.endpoint == key].itertuples():
            print(
                f"| {r.model} | {r.logloss_cv:.5f} | {r.logloss:.5f} | {r.auc:.3f} | {r.ap:.3f} | {r.brier:.5f} |"
            )


def main():
    x, y, d = cohort()
    eda(x, y)
    confusion(primary_frame("test.csv", read_model()))
    figures()
    with threadpool_limits(limits=1):
        web_evidence(experiment(x, y, d))
    results_table()


if __name__ == "__main__":
    main()
