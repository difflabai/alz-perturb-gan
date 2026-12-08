"""Read the authors' versioned workbook without exposing reserved outcomes to fitting."""

import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
URL = "https://data.mendeley.com/public-api/zip/ffkkktjr2c/download/3"
SHA = "0812746916c7e713201ec7848382b260473b73a187901ca0a49a1186e0d9ac2e"
ID = ["ID", "Setting", "Group"]
EARLY = ["MMSET1", "MMSET2", "UCLAT1", "UCLAT2"]
ARMS = {"paro": 1, "usual": 2}
TRAIN = {"paro": [5], "usual": [2, 3]}
HELD = {"paro": 1, "usual": 4}


def workbook(cache):
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / "paro.xlsx"
    if not p.exists():
        r = requests.get(URL, timeout=45)
        r.raise_for_status()
        with ZipFile(BytesIO(r.content)) as archive:
            (name,) = [n for n in archive.namelist() if n.endswith(".xlsx")]
            data = archive.read(name)
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Unexpected version of public workbook")
        p.write_bytes(data)
    if hashlib.sha256(p.read_bytes()).hexdigest() != SHA:
        raise ValueError("Workbook hash differs from version 3")
    return p


def frame(cache, columns, arm=None, held=False):
    p = workbook(cache)
    ids = pd.read_excel(p, usecols=ID)
    assert len(ids) == ids.ID.nunique() == 118
    skip = []
    if arm is not None:
        settings = [HELD[arm]] if held else TRAIN[arm]
        keep = ids.Group.eq(ARMS[arm]) & ids.Setting.isin(settings)
        skip = (ids.index[~keep] + 1).tolist()
    cols = list(dict.fromkeys(ID + columns))
    result = pd.read_excel(p, usecols=cols, skiprows=skip).set_index("ID")
    assert result.notna().all().all()
    return result


def features(df):
    return np.column_stack((df.MMSET1, df.MMSET2, df.UCLAT2 - df.UCLAT1)).astype(float)


def training(cache, arm):
    df = frame(cache, EARLY + ["MMSET3"], arm)
    values = np.column_stack((features(df), df.MMSET3))
    return df, values, hashlib.sha256(values.astype("<f8").tobytes()).hexdigest()


def save(df, name, write):
    data = df.to_csv(index=False, float_format="%.11g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(data)
    elif path.read_text() != data:
        raise AssertionError(f"Regenerated results differ in {name}")
