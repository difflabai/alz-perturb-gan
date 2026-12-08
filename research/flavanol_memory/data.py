"""Read the COSMOS-Web deposit with a patient-level assay-defined holdout."""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FILE = "cosmos_flavanol_share.csv"
SHA = "af0f5fd0bfce29cee5247a867c57db90ca09ff94cdb1268c7db678fcfd31a517"
URL = "https://datadryad.org/api/v2/versions/235829/download"
FEATURES = ["age", "diet", "baseline"]
LABELS = {
    "CF": "arm",
    "agerand": "age",
    "bl_ahei": "diet",
    "bl_mr_ir": "baseline",
    "bl_gvlm": "urine",
    "bl_ahei_tert": "diet_tertile",
    "bl_gvlm_tert": "urine_tertile",
}


def source(cache):
    path = cache / FILE
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with (
            urlopen(URL, timeout=60) as response,
            ZipFile(BytesIO(response.read())) as z,
        ):
            data = z.read(FILE)
        assert hashlib.sha256(data).hexdigest() == SHA
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_bytes(data)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    return path


def index(cache):
    keys = pd.read_csv(source(cache), usecols=["id", "visit"])
    assert not keys.duplicated().any() and keys.id.nunique() == 3562
    assert keys.groupby("visit").size().to_dict() == dict.fromkeys(range(4), 3562)
    return keys


def selected(cache, keys, columns):
    # Read only the requested visit rows for the requested people.
    keep = frozenset(keys.index)
    return pd.read_csv(
        source(cache), usecols=columns, skiprows=lambda i: i > 0 and i - 1 not in keep
    )


def baseline(cache):
    keys = index(cache)
    raw = selected(cache, keys.loc[keys.visit.eq(0)], ["id", *LABELS])
    frame = raw.rename(columns=LABELS).sort_values("id")
    assert frame.id.is_unique and frame.urine.notna().sum() == 1361
    return frame


def training(cache):
    d = baseline(cache).loc[lambda x: x.urine.isna()].dropna(subset=FEATURES)
    keys = index(cache)
    outcome = selected(
        cache, keys.loc[keys.id.isin(d.id) & keys.visit.eq(1)], ["id", "mr_ir"]
    )
    d = (
        d.merge(outcome, on="id", validate="one_to_one")
        .dropna(subset=["mr_ir"])
        .sort_values("id")
    )
    assert d.mr_ir.between(0, 20).all()
    return d


def inputs(d, arm):
    rows = d.loc[d.arm.eq(arm)]
    raw = rows[[*FEATURES, "mr_ir"]].to_numpy(dtype=float)
    ids = rows.id.to_numpy(dtype=np.int64)
    digest = hashlib.sha256(
        ids.astype("<i8").tobytes() + raw.astype("<f8").tobytes()
    ).hexdigest()
    return raw, {"train_ids": ids, "input_sha256": np.array(digest)}


def table(frame, name, write):
    value = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(value)
    else:
        assert path.read_text() == value, name
