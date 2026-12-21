"""Calculate estimates for a fictional profile with one selected study."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

from . import STUDIES


def predict(study, file=None):
    if study not in STUDIES:
        raise ValueError(f"Unknown study {study}")
    engine = import_module(f"studies.{study}.src.predict")
    profile = json.loads((file or engine.DEFAULT).read_text(encoding="utf-8-sig"))
    features = engine.convert(profile)
    return {
        "study": study,
        "notice": engine.WARNING,
        **engine.HORIZON,
        "results": engine.predict_raw(features, engine.read_model()),
    }


def main():
    # Keep redirected JSON readable on Windows as well as in a terminal.
    if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, default="nhefs")
    parser.add_argument(
        "--file", type=Path, help="JSON file in the selected study's schema"
    )
    parser.add_argument(
        "--json", action="store_true", help="Include feature contributions"
    )
    args = parser.parse_args()
    try:
        result = predict(args.study, args.file)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    print(result["notice"])
    labels = import_module(f"studies.{args.study}.src.predict").LABELS
    for key, row in result["results"].items():
        print(f"{labels[key]} — {row['probability']:.2%}")


if __name__ == "__main__":
    main()
