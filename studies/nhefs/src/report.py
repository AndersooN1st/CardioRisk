"""Rebuild descriptive figures and audit held-out errors from the exported model."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from .data import REPORTS, cohort, split
from .predict import LABELS, predict_raw, read_model

BLUE = "#2066A4"
RED = "#BD4343"
INK = "#142C40"
COLORS = [RED, BLUE]
NAMES = {
    "AGE": "Возраст",
    "SEX": "Пол",
    "SYSBP": "Систолическое АД",
    "DIABP": "Диастолическое АД",
    "BMI": "ИМТ",
    "HEARTRTE": "Пульс",
    "TOTCHOL": "Общий холестерин",
    "ALBUMIN": "Альбумин",
    "HGB": "Гемоглобин",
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
        "Источник данных — National Center for Health Statistics (NHEFS, NHANES I)  ·  Расчёты проекта",
        fontsize=8,
        color="#516779",
    )
    fig.savefig(
        REPORTS / (name + ".png"), dpi=135, bbox_inches="tight", pad_inches=0.16
    )
    plt.close(fig)


def eda(x, events):
    fig, axes = canvas("Первое обследование  ·  11 349 участников", rows=2, height=6)
    for ax, col, unit, c in zip(
        axes.flat,
        ["AGE", "SYSBP", "TOTCHOL", "ALBUMIN"],
        ["лет", "мм рт. ст.", "мг/дл", "г/л"],
        COLORS * 2,
    ):
        a = x[col].dropna()
        bins = np.arange(a.min() - 0.5, a.max() + 1.5) if col == "AGE" else 32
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
    fig, axes = canvas("Что произошло за десять лет", height=3.35)
    for ax, (key, table), c in zip(axes, events.items(), COLORS):
        counts = table.status.value_counts().loc[[0, 2, 1]]
        bars = ax.barh(
            ["Без записи к сроку", "Смерть раньше", "Событие"],
            counts,
            color=["#acc6d2", "#758da1", c],
            height=0.62,
        )
        ax.bar_label(
            bars, labels=[f"{n}  ({n / len(x):.1%})" for n in counts], padding=4
        )
        ax.set_title(LABELS[key])
        ax.set_xlim(0, len(x) * 1.34)
        ax.set_xlabel("Участники")
    save(fig, "outcomes")


def primary_frame(file, models):
    df = pd.read_csv(REPORTS / file)
    return df[
        df.model
        == df.endpoint.map({k: m["name"] for k, m in models["targets"].items()})
    ].set_index("endpoint")


def audit(x, events, models, performance):
    _, test = split(events)
    frame = x.iloc[test]
    scores = [predict_raw(row, models) for row in frame.to_dict("records")]
    groups = []
    fig, axes = canvas(
        "Матрицы ошибок на тестовой выборке  ·  2 838 человек", height=4.2
    )
    for ax, (key, label), color in zip(axes, LABELS.items(), COLORS):
        y = events[key].iloc[test].status.eq(1).to_numpy()
        p = np.array([row[key]["probability"] for row in scores])
        r = performance.loc[key]
        positive = p >= r.threshold
        for group, mask in {
            "TN": ~y & ~positive,
            "FP": ~y & positive,
            "FN": y & ~positive,
            "TP": y & positive,
        }.items():
            part = frame.loc[mask]
            assert len(part) == r[group.lower()]
            groups.append(
                {
                    "endpoint": key,
                    "group": group,
                    "n": len(part),
                    "median_score": np.median(p[mask]),
                    "median_age": part.AGE.median(),
                    "median_sbp": part.SYSBP.median(),
                    "median_dbp": part.DIABP.median(),
                    "median_cholesterol": part.TOTCHOL.median(),
                    "median_hgb": part.HGB.median(),
                    "albumin_missing": part.ALBUMIN.isna().sum(),
                }
            )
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
        ax.set_yticks([0, 1], ["Нет события", "Событие"])
        ax.set_title(f"{label}\nПорог {r.threshold:.2%}", fontsize=11)
    save(fig, "confusion")
    pd.DataFrame(groups).to_csv(
        REPORTS / "errors.csv", index=False, float_format="%.8g", lineterminator="\n"
    )


def figures():
    cal = pd.read_csv(REPORTS / "calibration.csv")
    importance = pd.read_csv(REPORTS / "importance.csv")
    fig, axes = canvas("Калибровка  ·  три равные группы по 946 человек", height=4.3)
    for ax, (key, label), color in zip(axes, LABELS.items(), COLORS):
        s = cal[cal.endpoint == key]
        ax.plot(
            [0, 0.105], [0, 0.105], "--", color="#99acbe", label="Идеальное совпадение"
        )
        ax.errorbar(
            s.predicted,
            s.observed,
            yerr=[s.observed - s.lower, s.upper - s.observed],
            fmt="o",
            capsize=5,
            color=color,
            label="Доля событий и 95% ДИ Уилсона",
        )
        ax.set(
            xlim=(0, 0.105),
            ylim=(0, 0.105),
            xlabel="Средний прогноз",
            ylabel="Доля событий",
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(label)
        ax.legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, "calibration")
    fig, axes = canvas("Вклад признаков в прогноз  ·  тестовая выборка", height=4.8)
    for ax, (key, label), color in zip(axes, LABELS.items(), COLORS):
        s = importance[importance.endpoint == key].sort_values("mean_abs_shap")
        ax.barh(s.feature.map(NAMES), s.mean_abs_shap, color=color, height=0.64)
        ax.set_title(label)
        ax.set_xlim(0, 1.18)
        ax.set_xlabel("Средний |SHAP| в логарифмах шансов")
    save(fig, "importance")


def web_evidence():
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
            "loss": [loss[name] for name in ("Exam", "Chol", "LR-0.1")],
            "deltas": [
                changes[name]
                for name in (
                    "Chol minus Exam",
                    "LR-0.1 minus Exam",
                    "LR-0.1 minus Chol",
                )
            ],
        }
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
    x, events, _ = cohort()
    models = read_model()
    eda(x, events)
    audit(x, events, models, primary_frame("test.csv", models))
    figures()
    web_evidence()
    results_table()


if __name__ == "__main__":
    main()
