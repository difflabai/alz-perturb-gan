"""Load the public WHELD participant file, keeping the held follow-up rows separate."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyreadstat

HERE = Path(__file__).resolve().parent
URL = "https://zenodo.org/api/records/4964563/files/WHELDballardetalPLOSMedicine.anonsav.sav/content"
SHA = "644d17079a50cfa8e66aa5b23ed556b6858f0ca46278a9b613f53436ba88f371"
FEATURES = ["DEMQOL_proxy_0", "CMAI_items_0", "FAST_0"]
OUTCOME = "DEMQOL_proxy_1"


def source(cache):
    path = cache / "wheld.sav"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("Published WHELD file differs")
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("WHELD source hash differs")
    return path


def records(cache, columns, offset=0, limit=0):
    d, meta = pyreadstat.read_sav(
        source(cache),
        usecols=["WHELD_ID", "Treat", *columns],
        row_offset=offset,
        row_limit=limit,
    )
    assert meta.variable_value_labels["Treat"] == {0: "TAU", 1: "WHELD"}
    d["id"] = d.pop("WHELD_ID").astype(int)
    d["arm"] = d.pop("Treat").astype(int)
    d["home"] = d.id // 1000
    d["block"] = d.id // 1000000
    return d.set_index("id", verify_integrity=True)


def design(cache):
    d = records(cache, FEATURES)
    assert (len(d), d.home.nunique()) == (847, 67) and d.groupby(
        "home"
    ).arm.nunique().eq(1).all()
    assert d.iloc[:625].block.isin([1, 2]).all() and d.iloc[625:].block.eq(3).all()
    return d


def change(follow, base):
    # Prorated scale values in SPSS contain machine-precision artifacts.
    return (follow - base).round(8)


def directory(block):
    return HERE if block == 3 else HERE / f"block{block}"


def development(cache, block=3):
    baseline = design(cache)
    groups = []
    offset = 0
    for number, rows in baseline.groupby("block", sort=False):
        if number != block:
            group = records(cache, [*FEATURES, OUTCOME], offset=offset, limit=len(rows))
            assert group.index.equals(rows.index)
            groups.append(group)
        offset += len(rows)
    d = pd.concat(groups)
    d["documented"] = change(d[OUTCOME], d[FEATURES[0]]) >= 0
    return d


def training(d, arm):
    rows = d[d.arm == arm]
    x = rows[FEATURES].fillna(d[FEATURES].median()).to_numpy(float)
    raw = np.column_stack([x, 2 * rows.documented.astype(int) - 1])
    h = hashlib.sha256(
        raw.astype("<f8").tobytes() + rows.index.to_numpy("<i8").tobytes()
    ).hexdigest()
    return raw, {"input_sha256": np.array(h), "source_ids": rows.index.to_numpy()}


def save(d, name, write, block=3):
    data = d.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode()
    path = directory(block) / name
    if write:
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            temporary.write_bytes(data)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    elif path.read_bytes() != data:
        raise ValueError("Cannot reproduce " + name)
