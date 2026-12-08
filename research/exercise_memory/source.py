"""Read the verified MISCI supplement, keeping reserved follow-up rows separate."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9632783.1/pone.0276986.s003.xlsx"
SHA = "672729c3077d0018f483431d230fc9ee7704d7c4b3fa9818644a6b8dcbd7ec28"
SHEET = "FINAL SCI 15 CASE"
ARM = {1: "training", 2: "training_diet", 3: "training_diet_exercise", 4: "advice"}
DR = "DR Pre"
BASE = [DR, "Total Pre", "IR Pre", "HMSE Pre", "CDR Pre"]
POST = {
    "DR Po": "delayed",
    "Total Post": "total",
    "IR Post": "immediate",
    "HMSE Post": "hmse",
    "CDR Post": "cdr",
}


def document(cache):
    path = cache / "misci.xlsx"
    if not path.exists():
        with urlopen(URL, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Published workbook changed")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Workbook hash mismatch")
    return path


def baseline(cache):
    d = pd.read_excel(
        document(cache), sheet_name=SHEET, usecols=["Group", "Age", *BASE]
    )
    d.index = pd.RangeIndex(2, len(d) + 2, name="sheet_row")
    d["arm"] = d.Group.map(ARM)
    assert (
        d.groupby("arm").size().eq(15).all()
        and len(d) == 60
        and not d.isna().any().any()
    )
    return d


def outcome(cache, rows, columns):
    rows = list(rows)
    selected = set(rows)
    assert len(selected) == len(rows) and rows == sorted(rows)
    df = pd.read_excel(
        document(cache),
        sheet_name=SHEET,
        usecols=list(columns),
        skiprows=lambda i: i > 0 and (i + 1) not in selected,
    )
    assert len(df) == len(rows) and not df.isna().any().any()
    df.index = pd.Index(rows, name="sheet_row")
    return df


def features(df):
    return np.column_stack([df[DR], df["Total Pre"] - df[DR]]).astype(float)


def training(cache, arm):
    if arm not in ("training", "advice"):
        raise ValueError("Reserved arm")
    d = baseline(cache)
    grp = d.loc[d.arm == arm]
    y = outcome(cache, grp.index, ["DR Po"])["DR Po"].to_numpy(float)
    raw = np.column_stack([features(grp), y])
    assert (raw.std(0) > 0).all() and np.isfinite(raw).all()
    return grp, raw, hashlib.sha256(raw.astype("<f8").tobytes()).hexdigest()


def table(df, name, write):
    path = HERE / name
    data = df.to_csv(index=False, float_format="%.11g", lineterminator="\n").encode()
    if write:
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError(f"Cannot reproduce {name}")
