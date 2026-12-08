"""Masked visit reads and frozen windows for the Swiss care-home trial."""

import hashlib
import os
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://zenodo.org/api/records/4008427/files/10.5281:zenodo.4008427.zip/content"
SHA = "c7c15e858026dd003a1cacc259e1ffa503ab7cf740beb80ab8cc53262ddad46c"
MEMBER = "data/csv/IPOS-Dem_CH-SW-CRT_PLD_Qualidem.csv"
KEYS = {
    "cluster_group_id": "sequence",
    "cluster_id": "home",
    "person_id": "id",
    "TInStudy": "day",
}
META = [*KEYS, "age", "death", "intervention", "TInInt"]
FEATURES = ["baseline", "age", "A", "F"]


def source(cache):
    path = cache / "profiles.zip"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            with urlopen(URL, timeout=90) as response:
                tmp.write_bytes(response.read())
            assert hashlib.sha256(tmp.read_bytes()).hexdigest() == SHA
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    return path


def visits(cache, scope):
    with ZipFile(source(cache)) as archive, archive.open(MEMBER) as f:
        keys = pd.read_csv(f, usecols=META, dtype={"person_id": str}).rename(
            columns=KEYS
        )
        assert (
            len(keys) == 1143 and keys.id.nunique() == 234 and keys.home.nunique() == 23
        )
        assert keys.groupby("id").home.nunique().max() == 1
        base = keys.day.between(0, 45) & keys.intervention.eq(0)
        keep = {
            "baseline": base,
            "development": keys.sequence.eq(2) & (base | keys.day.between(145, 215)),
            "all": pd.Series(True, index=keys.index),
        }[scope]
        indices = frozenset(keys.index[keep])
        with archive.open(MEMBER) as data:
            obs = pd.read_csv(
                data,
                usecols=["A", "F", "Total"],
                skiprows=lambda i: i > 0 and i - 1 not in indices,
            )
    df = keys.loc[keep].reset_index(drop=True).join(obs)
    # Multiple staff assessments of one person on one day give one visit.
    return df.groupby(["sequence", "home", "id", "day"], as_index=False).agg(
        {
            "age": "mean",
            "intervention": "mean",
            "TInInt": "mean",
            "death": "max",
            "A": "mean",
            "F": "mean",
            "Total": "mean",
        }
    )


def baseline(df):
    b = df.loc[df.day.between(0, 45) & df.intervention.eq(0)].dropna(subset=["Total"])
    return (
        b.sort_values(["id", "day"])
        .drop_duplicates("id")
        .rename(columns={"Total": "baseline"})[
            ["id", "sequence", "home", "death", *FEATURES]
        ]
    )


def followup(df, lo, hi):
    d = df.loc[df.day.between(lo, hi)].dropna(subset=["Total"]).copy()
    d["distance"] = (d.day - 180).abs()
    return d.sort_values(["id", "distance", "day"]).drop_duplicates("id")[
        ["id", "Total", "day", "intervention"]
    ]


def training(cache):
    d = visits(cache, "development")
    rows = baseline(d).merge(followup(d, 145, 215), on="id", validate="one_to_one")
    return rows.dropna(subset=FEATURES).sort_values("id")


def inputs(d):
    train = d[[*FEATURES, "Total"]].to_numpy(dtype=np.float64)
    ids = d.id.to_numpy(dtype=str)
    digest = hashlib.sha256(
        ("\n".join(ids) + "\n").encode() + train.astype("<f8").tobytes()
    ).hexdigest()
    return train, {"train_ids": ids, "input_sha256": np.array(digest)}


def table(frame, name, write):
    content = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(content)
    else:
        assert path.read_text() == content, name
