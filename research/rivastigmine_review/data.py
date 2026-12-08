"""Read only the specified assessment fields and keep people together by MRI group."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0182123.s001"
SHA = "179dda913c150c589a62bd6da45c0a22b8e2f68179936fbd917ce5ba46423ae2"
FEATURES = ["age", "baseline_adl", "baseline_mmse", "mmse_change"]
CLASSES = {0: "other", 1: "adl_loss"}


def source(cache):
    path = cache / "study.xlsx"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=40) as r:
            data = r.read()
        assert hashlib.sha256(data).hexdigest() == SHA
        path.write_bytes(data)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    return path


def selected(cache, columns, rows=None):
    # Row indices here are spreadsheet row numbers, including the header row.
    skip = None if rows is None else lambda i: i > 0 and i + 1 not in rows
    frame = pd.read_excel(
        source(cache), sheet_name="Sheet1", usecols=columns, skiprows=skip
    )
    frame.index = pd.Index(
        np.arange(2, 2 + len(frame)) if rows is None else sorted(rows),
        name="workbook_row",
    )
    return frame


def screening(cache):
    names = {
        "Age": "age",
        "ADCSADL": "baseline_adl",
        "KMMSE": "baseline_mmse",
        "KMMSE_A": "endpoint_mmse",
        "KMMSE_B": "mmse_change",
        "Group": "mri",
    }
    frame = selected(cache, ["SubjectID", *names]).rename(columns=names)
    assert len(frame) == frame.SubjectID.nunique() == 198 and frame.groupby(
        "mri"
    ).size().tolist() == [136, 62]
    assert frame[FEATURES].notna().all().all()
    np.testing.assert_array_equal(
        frame.endpoint_mmse - frame.baseline_mmse, frame.mmse_change
    )
    return frame.drop(columns="SubjectID")


def endpoint(cache, rows):
    frame = selected(cache, ["ADCSADL", "ADCSADL_A", "ADCSADL_B"], set(rows))
    np.testing.assert_array_equal(frame.ADCSADL_A - frame.ADCSADL, frame.ADCSADL_B)
    assert frame.notna().all().all() and frame.ADCSADL_A.between(0, 78).all()
    return frame.ADCSADL_B


def training(cache):
    screen = screening(cache).query("mri==1")
    labels = endpoint(cache, screen.index).le(-3).astype(int)
    data = {}
    for cls in CLASSES:
        people = screen.loc[labels == cls, FEATURES]
        values = people.to_numpy(float)
        ids = people.index.to_numpy(dtype="<i8")
        digest = hashlib.sha256(
            ids.tobytes() + values.astype("<f8").tobytes()
        ).hexdigest()
        data[cls] = (
            values,
            {
                "train_rows": ids,
                "input_sha256": np.array(digest),
                "outcome_class": np.array(cls),
            },
        )
    return data


def table(name, frame, write):
    path = HERE / name
    body = pd.DataFrame(frame).to_csv(
        index=False, float_format="%.12g", lineterminator="\n"
    )
    if write:
        path.write_text(body)
    else:
        assert path.read_text() == body, name
