"""Offline inference for a fictional profile. Only the standard library is needed."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "coefficients.js"
DEFAULT = ROOT / "profiles" / "example.json"
RANGES = {
    "age": (25, 74),
    "male": (0, 1),
    "systolic": (84, 240),
    "diastolic": (48, 140),
    "height": (140, 210),
    "weight": (40, 160),
    "pulse": (44, 140),
    "cholesterol": (3, 12),
    "albumin": (27, 57),
    "hemoglobin": (60, 200),
}
LABELS = {
    "mi": "Госпитализация с кодом инфаркта",
    "stroke": "Госпитализация с кодом инсульта",
}


def read_model():
    data = MODEL.read_text(encoding="utf-8").strip()
    return json.loads(data.removeprefix("const CARDIO = ").removesuffix(";"))


def convert(profile):
    if not isinstance(profile, dict) or profile.keys() != RANGES.keys():
        raise ValueError("Нужны только поля из studies/nhefs/profiles/example.json")
    for key, (low, high) in RANGES.items():
        value = profile[key]
        if (
            type(value) not in (int, float)
            or not low <= value <= high
            or (key not in {"cholesterol", "weight", "height"} and int(value) != value)
        ):
            raise ValueError(f"{key} вне диапазона демо {low}–{high} или неверный тип")
    if profile["systolic"] <= profile["diastolic"]:
        raise ValueError("Верхнее давление должно превышать нижнее")
    bmi = profile["weight"] / (profile["height"] / 100) ** 2
    if not 15 <= bmi <= 50:
        raise ValueError("ИМТ вне диапазона демо")
    return {
        "AGE": profile["age"],
        "SEX": profile["male"],
        "SYSBP": profile["systolic"],
        "DIABP": profile["diastolic"],
        "BMI": bmi,
        "HEARTRTE": profile["pulse"],
        "TOTCHOL": profile["cholesterol"] * 38.67,
        "ALBUMIN": profile["albumin"],
        "HGB": profile["hemoglobin"],
    }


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


WARNING = "NHEFS. Госпитализации за 10 лет в исторической когорте США. Только вымышленные профили. Без диагностики и назначения лечения."
HORIZON = {"horizon_days": 3652}
