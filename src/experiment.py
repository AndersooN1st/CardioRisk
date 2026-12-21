"""Report the ELIPS glucose experiment offline, without a patient profile."""

import argparse
import json
import sys

from . import ROOT


def main():
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Include descriptive sensitivity analyses"
    )
    args = parser.parse_args()
    report = ROOT / "studies/elips/reports/experiment.json"
    data = json.loads(report.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(data, indent=2))
        return
    print("ELIPS · Глюкоза натощак после ОКС")
    print("События после дня выписки до 365-го дня исследования.")
    print(
        f"Тест, n = {data['late']['n']}. Парное сравнение log loss, C = {data['primary_C']}. Меньше лучше."
    )
    for row in data["pairs"]:
        if row["analysis"] != "primary":
            continue
        key = row["endpoint"]
        label = {"mi": "Инфаркт", "stroke": "Инсульт"}[key]
        lo, hi = data["outcomes"][key]["delta_interval"]
        print(
            f"{label} (событий {data['late']['events'][key]})   "
            f"без глюкозы {row['without']:.6f}   с глюкозой {row['with_glucose']:.6f}   "
            f"разность {row['delta']:+.6f}   95% ДИ [{lo:+.6f}, {hi:+.6f}]"
        )
    print("Убедительного улучшения не обнаружено. Оба интервала включают ноль.")
    extra = json.loads((report.parent / "supplement.json").read_text(encoding="utf-8"))
    print("Дополнительный анализ после просмотра теста, разность log loss")
    print("A — с холестерином, B — A и отметка наличия анализа, C — B и значение.")
    for key, label in (("mi", "Инфаркт"), ("stroke", "Инсульт")):
        print(
            label,
            "  ".join(
                f"{k} {v:+.6f} [{lo:+.6f}, {hi:+.6f}]"
                for k, (v, lo, hi) in extra[key]["contrasts"].items()
            ),
        )
    print(
        "Это исследование качества моделей. Для медицинских решений оно не предназначено."
    )


if __name__ == "__main__":
    main()
