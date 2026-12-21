"""Public NHANES I and NHEFS files. No output with individual identifiers."""

from datetime import date
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
HORIZON = 3652
SEED = 42
DEMOGRAPHICS = ["AGE", "SEX"]
EXAM = DEMOGRAPHICS + ["SYSBP", "DIABP", "BMI", "HEARTRTE"]
LABS = ["TOTCHOL", "ALBUMIN", "HGB"]
FEATURES = EXAM + LABS
SOURCES = {
    "DU4111.txt": "381ae02c98ed2cddbab94cf55d0920f69b20e1fbf424c16d36737e469eb05027",
    "DU4233.txt": "dc5dbc01b1703f2d246879f443a4ed0ab7fb38a3b737c68a4aabb445aa8a12c2",
    "DU4800.txt": "7f05e42960c73c00a8b6f81874e6435454b5365f5f747518779002c4f9def8a8",
    "n82hcfs.txt": "774c11820757accc770663a8a8be024d169b3d8fad8e903c9a68334f62f241f0",
    "n86hcfs.txt": "0522d44740af71e30f1d4935b8244d23a7e5b3ce32104a257c725c43b8b51805",
    "n87hcfs.txt": "d460c1ee4c2f489157acd247275e2116d8081f7c35048d8acb23376231216b2e",
    "n92hcfs.txt": "c7db544401bc5268867298eea97711dace26efc24eddc8aeb686f8859d925f43",
    "n92hcfsp.txt": "e30b8be244429e507de4d7d7cde52fef793dd2c1b6804fc1a32ca6fe2c2c2fb5",
    "n92vitl.txt": "d5a81411db5123893c27e5abfaa83bd9eb767bc61e242d49d93e047b620c0f61",
}


def read(name, length):
    path = ROOT / "data" / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        category = "nhanes1" if name.startswith("DU") else "nhefs"
        with urlopen(
            f"https://wwwn.cdc.gov/nchs/data/{category}/{name}", timeout=60
        ) as stream:
            data = stream.read()
        if sha256(data).hexdigest() != SOURCES[name]:
            raise ValueError(f"Check file {name}")
        path.write_bytes(data)
    data = path.read_bytes()
    if sha256(data).hexdigest() != SOURCES[name]:
        raise ValueError(f"Check file {name}")
    rows = data.decode("latin1").splitlines()
    assert all(len(s) == length for s in rows)
    return rows


def day(raw):
    try:
        m, d, y = int(raw[0:2]), int(raw[2:4]), int(raw[4:6])
        if 71 <= y <= 93:
            return date(1900 + y, m, d)
    except ValueError:
        pass
    return None


def index_file(file, length, start=0):
    rows = read(file, length)
    indexed = {s[start : start + 5]: s for s in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate participants in {file}")
    return indexed


def population():
    vitals = index_file("n92vitl.txt", 272, 11)
    assert len(vitals) == 14407
    labs = index_file("DU4800.txt", 600)
    exam = index_file("DU4233.txt", 850)
    body = index_file("DU4111.txt", 600)
    assert len(labs) == len(exam) == len(body) == 23808
    return vitals, labs, exam, body


def measurement(line, first, last, flag=None, divisor=1):
    """Fixed-width coordinates are 1-based inclusive as in the CDC codebooks."""
    digits = line[first - 1 : last]
    if flag is not None and line[flag - 1] != "0":
        return np.nan
    if not digits.isdigit() or set(digits) in ({"8"}, {"9"}) and len(digits) >= 3:
        return np.nan
    return int(digits) / divisor


def predictors(v, lab, exam, body):
    weight = measurement(body, 260, 264, 265, 100)
    height = measurement(body, 266, 269, 273, 1000)
    if v[45] not in "12":
        raise ValueError("Unknown code for sex")
    return {
        "AGE": int(v[38:40]),
        "SEX": int(v[45] == "1"),
        "SYSBP": measurement(exam, 228, 230),
        "DIABP": measurement(exam, 231, 233),
        "BMI": weight / height**2,
        "HEARTRTE": measurement(exam, 225, 227),
        "TOTCHOL": measurement(lab, 237, 240, 241),
        "ALBUMIN": measurement(lab, 232, 235, 236),
        "HGB": measurement(lab, 247, 250, 251),
    }


def follow_up(v):
    start = day(v[32:38])
    if not start or not 25 <= int(v[38:40]) <= 74:
        return "age_or_date"
    death = day(v[60:66]) if v[16] == "3" else None
    if v[16] == "3" and (not death or death <= start):
        return "death_date"
    if v[116:118] != "01":
        return "first_interview"
    # First full interview plus coverage of the horizon (or death) by a full
    # interview. Interviews with proxies can take place after a death.
    interviews = [
        day(v[i : i + 6]) for i in [108, 134, 165, 196] if v[i + 8 : i + 10] == "01"
    ]
    if any(d is None for d in interviews):
        raise ValueError("Check date of completed interview")
    days_at_risk = min(HORIZON, (death - start).days) if death else HORIZON
    if (max(interviews) - start).days < days_at_risk:
        return "short_followup"
    return start, death


def diagnosis(raw):
    """First character is reserved for uncertainty. Exclude P and R."""
    if raw[0] != " ":
        return None
    icd = raw[1:].strip()
    if not icd.isdigit():
        return None
    if icd[:3] == "410" and not (len(icd) == 5 and icd[-1] == "2"):
        return "mi"
    if icd[:3] in {"430", "431", "434", "436"} and not (
        len(icd) == 5 and icd.endswith("0")
    ):
        return "stroke"
    return None


def outcome(first, death):
    if first is not None and 0 < first <= HORIZON and (death is None or first <= death):
        return 1, first
    if death is not None and 0 < death <= HORIZON:
        return 2, death
    return 0, HORIZON


def cohort():
    vitals, labs, exam, body = population()
    excluded = dict.fromkeys(
        ("age_or_date", "death_date", "first_interview", "short_followup"), 0
    )
    times = {}
    for k, v in vitals.items():
        check = follow_up(v)
        if isinstance(check, str):
            excluded[check] += 1
        else:
            times[k] = check
    x = pd.DataFrame([predictors(vitals[k], labs[k], exam[k], body[k]) for k in times])
    assert list(x) == FEATURES and len(x) == len(times)
    if (x.SYSBP <= x.DIABP).any() or (x <= 0).any().drop("SEX").any():
        raise ValueError("Inconsistent measurements")
    first = {"mi": {}, "stroke": {}, "narrow": {}}
    uncertain = set()
    hospital = missing = records = 0
    for name in SOURCES:
        if "hcfs" not in name:
            continue
        for row in read(name, 429):
            k = row[:5]
            assert k in vitals
            records += 1
            hospital += int(row[208] == "1")
            missing += int(row[208] == " ")
            if k not in times:
                continue
            start, death = times[k]
            # Conservative sensitivity subset. Remove anyone with a missing
            # abstract in ANY wave, even if the reported date is imprecise.
            if row[208] == " ":
                uncertain.add(k)
            if row[208] != "1":
                continue
            raw = row[239:245]
            endpoint = diagnosis(raw)
            if not endpoint:
                continue
            admission = day(row[209:215])
            if not admission or (death and admission > death):
                raise ValueError("Check admission and death dates")
            delta = (admission - start).days
            if 0 < delta <= HORIZON:
                first[endpoint][k] = min(first[endpoint].get(k, HORIZON), delta)
                if endpoint == "stroke" and raw[1:4] != "436":
                    first["narrow"][k] = min(first["narrow"].get(k, HORIZON), delta)
    events = {}
    for key in ["mi", "stroke"]:
        rows = []
        for k, (start, death) in times.items():
            status, days = outcome(
                first[key].get(k), (death - start).days if death else None
            )
            rows.append(
                (status, days, k not in uncertain, k in first["narrow"], start.year)
            )
        events[key] = pd.DataFrame(
            rows,
            columns=["status", "days", "all_abstracts", "narrow_stroke", "exam_year"],
        )
    info = {
        "people": len(vitals),
        "excluded": excluded,
        "included": len(x),
        "facility_records": records,
        "hospital_abstracts": hospital,
        "no_abstract": missing,
        "incomplete_history": len(uncertain),
        "stroke_without_436": len(first["narrow"]),
        "all_labs": int(x[LABS].notna().all(axis=1).sum()),
        "duplicate_vectors": int(x.duplicated().sum()),
    }
    assert info["people"] == sum(excluded.values()) + len(x)
    return x, events, info


def split(events):
    # Joint stratification keeps the same participants in both test sets.
    strata = 2 * events["mi"].status.eq(1).astype(int) + events["stroke"].status.eq(
        1
    ).astype(int)
    dev, test = train_test_split(
        np.arange(len(strata)), test_size=0.25, stratify=strata, random_state=SEED
    )
    return dev, test


def folds(dev, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    return [(dev[a], dev[b]) for a, b in cv.split(dev, y[dev])]


if __name__ == "__main__":
    x, events, info = cohort()
    print(info)
    print(x.agg(["min", "max", "count", "median"]).T)
    dev, test = split(events)
    for k, t in events.items():
        print(
            k,
            t.status.value_counts().to_dict(),
            "development",
            len(dev),
            "test",
            len(test),
            t.iloc[test].status.value_counts().to_dict(),
        )
