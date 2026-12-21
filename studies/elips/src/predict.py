"""Offline inference for a fictional profile. Only the standard library is needed."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "coefficients.js"
DEFAULT = ROOT / "profiles" / "example.json"
RANGES = {
    "age": (27, 95),
    "male": (0, 1),
    "systolic": (80, 210),
    "diabetes": (0, 1),
    "prior_mi": (0, 1),
    "prior_stroke": (0, 1),
    "cholesterol": (2, 10),
    "glucose": (3, 25),
}
LABELS = {"mi": "Инфаркт", "stroke": "Инсульт"}


def read_model():
    data = MODEL.read_text(encoding="utf-8").strip()
    return json.loads(data.removeprefix("const CARDIO = ").removesuffix(";"))


def convert(profile):
    if not isinstance(profile, dict) or profile.keys() != RANGES.keys():
        raise ValueError("Нужны только поля из studies/elips/profiles/example.json")
    for key, (low, high) in RANGES.items():
        value = profile[key]
        if (
            type(value) not in (int, float)
            or not low <= value <= high
            or (key not in {"cholesterol", "glucose"} and int(value) != value)
        ):
            raise ValueError(f"{key} вне диапазона демо {low}–{high} или неверный тип")
    return dict(profile)


def predict_raw(features, model):
    if features.keys() != set(model["features"]):
        raise ValueError("Unexpected feature schema")
    result = {}
    for key, m in model["targets"].items():
        phi = {}
        for i, col in enumerate(model["features"]):
            value = features[col]
            if value is None or math.isnan(value):
                value = m["medians"][i]
            if not math.isfinite(value):
                raise ValueError("Non-finite value")
            phi[col] = (value - m["center"][i]) * m["coef"][i]
        logit = m["base"] + sum(phi.values())
        result[key] = {"probability": 1 / (1 + math.exp(-logit)), "log_odds_shap": phi}
    return result


WARNING = (
    "ELIPS. Разбор поведения модели на вымышленном профиле. События после дня выписки при ОКС до дня 365 исследования. "
    "На тесте 8 инсультов, ROC-AUC 0,511. Оценки непригодны для медицинских решений. "
    "Сравнение с глюкозой и без неё доступно через python -m src.experiment."
)
HORIZON = {"end_day_from_study_baseline": 365}
