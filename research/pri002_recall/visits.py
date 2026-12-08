"""Read only the specified visits from the public phase 1b source workbook."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
FILE = "41467_2025_59295_MOESM4_ESM.xlsx"
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/" + FILE
DIGEST = "37f8fdc3de12af7f04f4228c53a355bb1dbef0a2c88dda4b58cac7104ee7b733"
ARMS = ("placebo", "active")
FEATURES = ["learning", "recall"]


def load_visits(cache, followup=False):
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / FILE
    data = path.read_bytes() if path.exists() else urlopen(URL, timeout=35).read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected source workbook")
    if not path.exists():
        path.write_bytes(data)
    book = load_workbook(path, data_only=True)
    table, figure = book["Table 4"], book["Figure2_ word list scores"]
    rows = []
    for arm, n, row0, offset, figcol in [
        ("placebo", 10, 4, 15, 12),
        ("active", 9, 5, 0, 2),
    ]:
        for i in range(n):

            def value(col, row=row0 + i, start=offset):
                return table.cell(row, start + col).value

            number = i + 1
            assert value(1) == number == figure.cell(3, figcol + i).value
            d = {
                "arm": arm,
                "number": number,
                "fold": i % 3,
                "learning": value(2),
                "recall": value(5),
                "recall28": value(6),
            }
            assert value(2) == figure.cell(4, figcol + i).value
            assert value(3) == figure.cell(5, figcol + i).value
            if followup:
                d.update(
                    learning56=value(4),
                    recall56=value(7),
                    cdr=value(8),
                    cdr56=value(10),
                )
                assert d["learning56"] == figure.cell(6, figcol + i).value
            rows.append(d)
    book.close()
    d = pd.DataFrame(rows)
    assert d[FEATURES].notna().all().all() and len(d) == 19
    assert d.groupby("arm").recall28.count().to_dict() == {"active": 8, "placebo": 9}
    d["gain28"] = d.recall28 - d.recall
    return d


def training(data, fold, arm):
    group = data.loc[(data.fold != fold) & data.arm.eq(arm)].dropna(subset=["gain28"])
    matrix = group[FEATURES + ["gain28"]].to_numpy(dtype="<f8")
    ids = group.number.to_numpy(dtype="<i8")
    return matrix, {
        "arm": np.array(arm),
        "fold": np.array(fold),
        "participant": ids,
        "input_sha256": np.array(
            hashlib.sha256(ids.tobytes() + matrix.tobytes()).hexdigest()
        ),
    }


def output(frame, name, write):
    content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise AssertionError(name)
