"""Check the source workbook and extract a whole-class holdout without using its potency."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13119319.1/media-1.xlsx"
SHA = "b6619d75982258d21c1ee59ced72b92299fba28cdf74373de15f873cc82c167d"
STATINS = {
    "cerivastatin",
    "pitavastatin calcium",
    "fluvastatin na",
    "mevastatin",
    "atorvastatin",
    "simvastatin",
    "lovastatin",
}


def workbook(path=None):
    if path:
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as stream:
            raw = stream.read()
    assert hashlib.sha256(raw).hexdigest() == SHA
    return load_workbook(io.BytesIO(raw), read_only=True, data_only=True)


def well(value):
    plate, position = value.strip().split(":")
    return f"{int(plate)}:{position.upper()}"


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value) and value > 0


def compatible(name, original):
    a = re.sub(r"[^a-z0-9]", "", name.lower())
    b = re.sub(r"[^a-z0-9]", "", original.lower())
    return a in b or b in a


def write_csv(rows):
    s = io.StringIO()
    w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return s.getvalue()


def extract(w):
    source = w.worksheets[0]
    assert source.cell(2, 13).value.startswith("Z-score_A")
    s1 = {well(r[0]): r for r in source.iter_rows(min_row=3, values_only=True)}
    assert len(s1) == source.max_row - 2
    selected = list(w.worksheets[1].iter_rows(min_row=3, values_only=True))
    train, holdout, audit = [], [], []
    for row in selected:
        wid, name = well(row[0]), row[1].strip()
        s = s1.get(wid)
        held = name.lower() in STATINS
        if held:
            assert s and compatible(name, s[6])
        matches = s is not None and compatible(name, s[6])
        finite_mean = not held and finite(row[2])
        reason = (
            "held out"
            if held
            else "missing well"
            if s is None
            else "name mismatch"
            if not matches
            else "censored or absent mean"
            if not finite_mean
            else "training"
        )
        audit.append(
            {
                "well": wid,
                "name": name,
                "screen_name": s[6] if s else "",
                "status": reason,
                "ec50": "" if held else row[2],
                "replicates": "" if held else json.dumps(row[3:6]),
            }
        )
        if reason not in ("training", "held out"):
            continue
        sample = {"name": name, "well": wid, "z_a": s[12], "z_b": s[13]}
        if held:
            holdout.append(sample)
        else:
            train.append(dict(sample, ec50=row[2]))
    train.sort(key=lambda r: r["name"].casefold())
    holdout.sort(key=lambda r: r["name"].casefold())
    assert len(set(r["name"].casefold() for r in train)) == len(train)
    assert len(holdout) == 7 and len(audit) == 52
    for i, r in enumerate(train):
        r.update(id=i + 1, fold=i % 3)
    return {
        "development.csv": write_csv(train),
        "holdout_inputs.csv": write_csv(holdout),
        "link_audit.csv": write_csv(audit),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xlsx", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for filename, data in extract(workbook(args.xlsx)).items():
        dest = ROOT / filename
        if args.write:
            dest.write_text(data)
        else:
            assert dest.read_text() == data
    print(
        "Verified the selected-compound linkage and withheld all seven statin outcomes."
    )
