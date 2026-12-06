"""Read the public source into one row per participant and fixed assignment-stratified folds."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / "design.json").read_text())


def source_path():
    cache = Path(
        os.getenv(
            "PARTICIPANT_SOURCE_CACHE",
            Path.home() / ".cache/difflab-participant-outcomes",
        )
    )
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / DESIGN["filename"]
    if not path.exists():
        request = Request(
            DESIGN["download"],
            headers={
                "User-Agent": "DiffLab clinical trial replay/1.0",
                "Accept": "*/*",
            },
        )
        with urlopen(request, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != DESIGN["sha256"]:
            raise ValueError("Downloaded workbook differs from the registered source")
        with NamedTemporaryFile(dir=cache, delete=False) as temp:
            temp.write(data)
        os.replace(temp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DESIGN["sha256"]:
        raise ValueError("Cached workbook differs from the registered source")
    return path


def participants():
    path = source_path()
    if path.suffix == ".xls":
        import xlrd

        sheet = xlrd.open_workbook(path).sheet_by_index(0)
        raw = pd.DataFrame(
            [sheet.row_values(i) for i in range(1, sheet.nrows)],
            columns=sheet.row_values(0),
        )
    else:
        raw = pd.read_excel(path, sheet_name=0)
    fields = DESIGN["columns"]
    data = raw[list(fields.values())].copy()
    data.columns = list(fields)
    ids = raw[DESIGN["id"]] if DESIGN["id"] else raw.index
    if len(set(ids)) != len(raw) or pd.isna(ids).any():
        raise ValueError("Participant identifiers must be complete and unique")
    data["key"] = [
        hashlib.sha256(f"baseline-prognosis-v1/{i}".encode()).hexdigest() for i in ids
    ]
    data["arm"] = data.arm.map({int(k): v for k, v in DESIGN["arms"].items()})
    if data[["arm", "before", "after", "covariate", "key"]].isna().any().any():
        raise ValueError(
            "Unexpected missing arm, measurement or key in the released table"
        )
    data = data.sort_values("key").reset_index(drop=True)
    data["fold"] = data.groupby("arm").cumcount() % 2
    if DESIGN["reverse"]:
        data[["before", "after"]] *= -1
    return data


def split(data, fold):
    training = data[data.arm.eq("control") & data.fold.ne(fold)]
    test = data[data.fold.eq(fold)]
    if not set(training.key).isdisjoint(test.key):
        raise ValueError("Participant appears on both sides of the split")
    return training, test
