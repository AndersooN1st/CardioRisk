"""Download the original journal supplement and define the discharge cohort."""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FILE = ROOT / "data/elips.dta"
URL = (
    "https://journals.plos.org/plosone/article/file?"
    "type=supplementary&id=10.1371/journal.pone.0211464.s004"
)
SHA256 = "2dc2a77729c0b7c573b347eb41e092d45713b457a6892c1c7f6d6786e9691532"
SEED = 42
COLUMNS = {
    "age": "age",
    "sex": "male",
    "bp__sys": "systolic",
    "diabetes_hist": "diabetes",
    "mi_hist": "prior_mi",
    "stroke_hist": "prior_stroke",
    "cholesterol_bln": "cholesterol",
    "glucose_bln": "glucose",
}
FEATURES = list(COLUMNS.values())
ENDPOINTS = ("mi", "stroke")
TIMES = ("mi", "stroke", "death")


def download():
    if FILE.exists():
        blob = FILE.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            blob = response.read()
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("Файл ELIPS отличается от проверенного приложения PLOS ONE")
    if not FILE.exists():
        FILE.parent.mkdir(exist_ok=True)
        FILE.write_bytes(blob)
    return FILE


def raw():
    fields = (
        list(COLUMNS)
        + [
            "sjid",
            "site",  # Grouping for the sensitivity analysis only.
            "ELIPS",
            "dis_days",
            "last_fup_days",
            "glucose_cond_bln",
            "glucose_unit_bln",
            "cholesterol_unit_bln",
        ]
        + [k + suffix for k in TIMES for suffix in ("", "_days", "_365d")]
    )
    data = pd.read_stata(download(), columns=fields, convert_categoricals=False)
    if len(data) != 2498 or data.sjid.isna().any() or not data.sjid.is_unique:
        raise ValueError("Unexpected participant count or duplicate ID")
    if set(data.site.unique()) != {1, 2, 3, 4}:
        raise ValueError("Check site codes against the article supplement")
    for col in ("glucose", "cholesterol"):
        if not data.loc[data[col + "_bln"].notna(), col + "_unit_bln"].eq(1).all():
            raise ValueError("Check measurement units")
    for k in TIMES:
        if (
            not data[k].isin([0, 1]).all()
            or not (data[k].eq(1) & data[k + "_days"].le(365))
            .eq(data[k + "_365d"])
            .all()
        ):
            raise ValueError("Event flag inconsistent with recorded day")
    return data


def eligible(d):
    keep = (d.dis_days >= 0) & (d.last_fup_days > d.dis_days)
    for k in TIMES:
        day = d[k + "_days"]
        keep &= d[k].eq(0) | (day.gt(d.dis_days) & day.le(d.last_fup_days))
        if k != "death":
            keep &= ~(d[k].eq(1) & d.death.eq(1) & day.gt(d.death_days))
    return keep


def event(d, key, end=365):
    days = d[key + "_days"]
    return (d[key].eq(1) & days.gt(d.dis_days) & days.le(end)).astype(int)


def cohort():
    d = raw()
    d = d.loc[eligible(d)].reset_index(drop=True)
    x = d[list(COLUMNS)].rename(columns=COLUMNS).astype(float)
    if not x.male.isin([1, 2]).all() or not d.ELIPS.isin([0, 1]).all():
        raise ValueError("Unexpected category")
    x["male"] = x.male.eq(1).astype(float)
    x.loc[d.glucose_cond_bln.ne(1), "glucose"] = float("nan")
    y = pd.DataFrame({k: event(d, k) for k in ENDPOINTS})
    return x, y, d


if __name__ == "__main__":
    x, y, d = cohort()
    print("SHA-256", SHA256)
    print(y.groupby(d.ELIPS).agg(["size", "sum"]))
    print("Missing\n", x.isna().sum())
