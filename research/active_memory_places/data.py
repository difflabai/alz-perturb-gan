"""Read ACTIVE baseline and selected follow-up records from the public extract."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://advstats.psychstat.org/data/active.csv"
SHA = "a16931ce707c51b77fdc72493dc653540d05838e2148da6f8c04d22873697206"
FEATURES = ["hvltt", "mmse", "age"]
VISITS = ["hvltt2", "hvltt3", "hvltt4"]


def source(cache, name="active.csv", digest=SHA):
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            with urlopen(URL.rsplit("/", 1)[0] + "/" + name, timeout=60) as response:
                tmp.write_bytes(response.read())
            assert hashlib.sha256(tmp.read_bytes()).hexdigest() == digest
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    return path


def baseline(cache):
    d = pd.read_csv(source(cache), usecols=["id", "site", "group", *FEATURES])
    assert len(d) == 1575 and d.id.is_unique
    d["example"] = np.arange(len(d)) < 10
    return d.loc[d.hvltt.between(0, 36) & d.mmse.between(0, 30) & d.age.notna()]


def measured(cache, rows, visits):
    # Project only selected records and columns to avoid reading reserved outcomes.
    keep = frozenset(rows.index)
    y = pd.read_csv(
        source(cache),
        usecols=["id", *visits],
        skiprows=lambda i: i > 0 and i - 1 not in keep,
    )
    for visit in visits:
        y[visit] = y[visit].where(y[visit].between(0, 36))
    return rows.merge(y, on="id", validate="one_to_one")


def training(cache):
    d = baseline(cache)
    d = measured(cache, d.loc[d.site.le(3) & d.group.isin([1, 4])], ["hvltt3"])
    return d.assign(
        arm=d.group.eq(1).astype(int), gain=(d.hvltt3 - d.hvltt).ge(2).astype(int)
    )


def reserved(cache):
    d = baseline(cache)
    return d.loc[d.site.ge(4) & ~d.example & d.group.isin([1, 4])].copy()


def inputs(d, arm):
    g = d.loc[d.arm.eq(arm)].sort_values("id")
    raw = g[[*FEATURES, "gain"]].to_numpy(dtype=float)
    ids = g.id.to_numpy(dtype=np.int64)
    digest = hashlib.sha256(
        ids.astype("<i8").tobytes() + raw.astype("<f8").tobytes()
    ).hexdigest()
    return raw, {"train_ids": ids, "input_sha256": np.array(digest)}


def table(frame, name, write):
    path = HERE / name
    value = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if write:
        path.write_text(value)
    else:
        assert path.read_text() == value, name
