"""Recover the prespecified clinical variables and folds from the public trial archive."""

import argparse
import hashlib
import io
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
URL = "https://data.mendeley.com/public-api/zip/j5xdt8fd3s/download/4"
HASHES = {
    "All data": "501543784122889fbf6f9f3eda412e49108b2a769fd1555a01c31232d705ecd2",
    "Adverse Effects": "9aed5c5bf5ccf0186dec8b9ce719485e6525618e523476dc0bf70d41dd898fb1",
    "Readme": "85d769d6980f06e24edac66606e948333d0c8996b81f9dc8e7b1c776b39c488b",
}
EVENTS = ["Mental confusion", "Loss of balance", "Drowsiness", "Dizziness"]
ENDPOINTS = {"MMSE": "mmse", "ADAS-COG": "adas", "DSRS": "dsrs", "QoL-AD": "qol"}


def table(d, name, write):
    text = d.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(text)
    else:
        assert path.read_text() == text, name


def sheets(src):
    result = {}
    with ZipFile(src) as z:
        for prefix, digest in HASHES.items():
            (name,) = (k for k in z.namelist() if Path(k).name.startswith(prefix))
            contents = z.read(name)
            assert hashlib.sha256(contents).hexdigest() == digest
            ws = load_workbook(
                io.BytesIO(contents), read_only=True, data_only=True
            ).active
            result[prefix] = list(ws.values)
    return result


def prepare(src, write):
    books = sheets(src)
    clinical = books["All data"]
    header = [" ".join(str(v).split()) for v in clinical[0]]
    raw = pd.DataFrame(
        [r for r in clinical[1:] if isinstance(r[0], int)], columns=header
    )
    assert len(raw) == 28 and raw.ID.is_unique and set(raw.Group) == {1, 2}
    readme = books["Readme"]
    assert any(r[:2] == ("Group", "Placebo (1) or Treatment (2)") for r in readme)
    ae = books["Adverse Effects"]
    assert any(r and str(r[0]).startswith("AEs: 1=NO") for r in ae)
    ev = pd.DataFrame(
        [r for r in ae[1:] if r and re.fullmatch(r"P\d+", str(r[0]))], columns=ae[0]
    )
    ev["ID"] = ev.iloc[:, 0].str[1:].astype(int)
    cols = ["ID", "Group (1=PLA; 2=CANN)", *EVENTS, "Increased appetite", "Weight gain"]
    merged = raw.merge(ev[cols], on="ID", validate="one_to_one")
    assert len(merged) == 28 and merged.Group.equals(merged[cols[1]].astype(int))
    df = pd.DataFrame(
        {
            "key": merged.ID.map(
                lambda i: hashlib.sha256(
                    f"cannabinoid-function-v17/{i}".encode()
                ).hexdigest()[:16]
            ),
            "arm": merged.Group.astype(int) - 1,
            "age": merged.Age,
        }
    )
    for original, short in ENDPOINTS.items():
        for time in (0, 3, 6):
            df[f"{short}{time}"] = pd.to_numeric(merged[f"T{time} {original}"]).replace(
                999, np.nan
            )
    # The public workbook includes a zero on the 13–52 point QoL-AD scale.
    # Preserve invalid values as missing just like the workbook's 999 sentinel.
    for time in (0, 3, 6):
        col = f"qol{time}"
        df[col] = df[col].where(df[col].between(13, 52))
    for short, maximum in [("mmse", 30), ("adas", 90), ("dsrs", 54)]:
        for time in (0, 3, 6):
            assert df[f"{short}{time}"].dropna().between(0, maximum).all()
    for event in cols[2:]:
        assert set(merged[event]).issubset({1, 2})
        df[event.lower().replace(" ", "_")] = (merged[event] == 2).astype(int)
    df["ae_composite"] = df[[v.lower().replace(" ", "_") for v in EVENTS]].max(axis=1)
    df = df.sort_values(["arm", "key"])
    df["fold"] = df.groupby("arm").cumcount() % 3
    df["early_mmse"] = df.mmse3 - df.mmse0
    df["early_adas"] = df.adas0 - df.adas3
    df["early_dsrs"] = df.dsrs0 - df.dsrs3
    df["late_adas"] = df.adas0 - df.adas6
    df["late_dsrs"] = df.dsrs0 - df.dsrs6
    assert df.key.is_unique and df.groupby("arm").size().tolist() == [14, 14]
    table(df, "participants.csv", write)
    for fold in range(3):
        tr = df[df.fold != fold]
        test = df[df.fold == fold]
        table(
            tr[["key", "arm", "early_mmse", "late_adas", "late_dsrs"]],
            f"train_{fold}.csv",
            write,
        )
        table(
            test[["key", "arm", "early_mmse", "early_adas", "early_dsrs"]],
            f"inputs_{fold}.csv",
            write,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("zipfile", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    prepare(a.zipfile, a.write)
