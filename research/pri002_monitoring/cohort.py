"""Load the two PRI-002 source workbooks with independent checks on specimen identity."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
BOOKS = {
    4: "37f8fdc3de12af7f04f4228c53a355bb1dbef0a2c88dda4b58cac7104ee7b733",
    5: "b1a933909faca19b542b1bbd10e03dd4a2b26b69ffa2ee66040cda93b8b6e2ea",
}
TIMES = np.array([0, 0.5, 1, 2, 4])
COLS = ["c0", "c05", "c1", "c2", "c4"]
TARGETS = ["late", "total"]


def book(cache, number):
    file = f"41467_2025_59295_MOESM{number}_ESM.xlsx"
    path = cache / file
    body = (
        path.read_bytes()
        if path.exists()
        else urlopen(
            "https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/" + file, timeout=45
        ).read()
    )
    if hashlib.sha256(body).hexdigest() != BOOKS[number]:
        raise ValueError(f"Unexpected workbook {number}")
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        path.write_bytes(body)
    return load_workbook(path, data_only=True)


def profiles(cache, visit, early=False, sample_column=None):
    main, supp = book(cache, 4), book(cache, 5)
    f, s = main["Figure1 - PRI-002 plasma level"], supp["Table S8"]
    offset = 0 if visit == 1 else 5
    start = 3 if visit == 1 else 12
    records = []
    for person in range(1, 10):
        assert int(f.cell(person + 5, 1).value) == person
        ident = int(s.cell(person + 3, start - 1).value)
        assert ident == (6 if person == 8 else person)
        record = {"person": person, "fold": (person - 1) % 3}
        for i in (
            [COLS.index(sample_column)]
            if sample_column
            else ([2] if early else range(5))
        ):
            value = f.cell(person + 5, 2 + offset + i).value
            second = s.cell(person + 3, start + i).value
            if value != second:
                raise ValueError(
                    f"Workbook mismatch at day {visit}, row {person}, hour {TIMES[i]}"
                )
            record[COLS[i]] = value
        records.append(record)
    main.close()
    supp.close()
    d = pd.DataFrame(records).set_index("person")
    if not early and sample_column is None:
        d["late"] = d.c2 + d.c4
        d["total"] = np.trapz(d[COLS].to_numpy(float), TIMES, axis=1)
    return d


def training(first, fold):
    group = first[first.fold != fold]
    arr = group[["c1", *TARGETS]].to_numpy(float)
    assert len(group) == 6 and np.isfinite(arr).all() and (arr > 0).all()
    train = np.log(arr).astype("<f8")
    ids = group.index.to_numpy(dtype="<i8")
    return train, {
        "participant": ids,
        "fold": np.array(fold),
        "input_sha256": np.array(
            hashlib.sha256(ids.tobytes() + train.tobytes()).hexdigest()
        ),
    }


def table(name, frame, write):
    content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise AssertionError(name)
