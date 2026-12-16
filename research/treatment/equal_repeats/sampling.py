"""Common definitions for equally weighted pairs of separate experimental plates."""

import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
KEY = ["key", "pert_dose"]
UNIT = KEY + ["rna_plate"]
HIGH = "10 µM"
SEEDS = (22, 251)
K = 10


def read(file, **kw):
    return pd.read_csv(
        HERE / file,
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
        low_memory=False,
        **kw,
    )


def emit(file, data, check):
    path = HERE / file
    raw = data.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode(
        "utf-8"
    )
    if check:
        old = path.read_bytes()
        if (gzip.decompress(old) if file.endswith(".gz") else old) != raw:
            raise ValueError("Output changed " + file)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if file.endswith(".gz") else raw)


def verify(filename):
    for line in (HERE / filename).read_text().splitlines():
        digest, p = line.split(maxsplit=1)
        if hashlib.sha256((HERE / p).read_bytes()).hexdigest() != digest:
            raise ValueError("Input changed " + p)


def cuts():
    return read("../individual_wells/cutoffs.csv").set_index("view").cutoff.to_dict()


def minimum(x):
    # In sorted order the jth of n scores is the minimum on n-j-1 pairs.
    a = np.sort(np.asarray(x, dtype=float))
    n = len(a)
    if n < 2 or not np.isfinite(a).all():
        raise ValueError("Two finite readings required")
    return np.dot(a, np.arange(n - 1, -1, -1, dtype=float)) / math.comb(n, 2)


def passes(k, n, m=2):
    if k < 0 or k > n or m < 1:
        raise ValueError("Invalid sampling counts")
    return math.comb(int(k), int(m)) / math.comb(int(n), int(m)) if n >= m else np.nan


def data_files():
    return [
        "../individual_wells/" + f
        for f in ["plates.csv.gz", "levels.csv.gz", "well_scores.csv.gz", "cutoffs.csv"]
    ]


def train_only():
    t = read(
        "../individual_wells/levels.csv.gz", usecols=[*KEY, "role", "family", "plates"]
    )
    dev = t[t.role.eq("development") & t.plates.ge(2) & t.pert_dose.eq(10)]
    if not dev.key.is_unique:
        raise ValueError("Training unit")
    p = read("../individual_wells/plates.csv.gz", usecols=[*UNIT, "direct"])
    p = p[p.key.isin(dev.key) & p.pert_dose.eq(10)]
    if p.duplicated(UNIT).any():
        raise ValueError("Duplicate")
    packed = []
    cutoff = cuts()["direct"]
    for key, g in p.groupby("key"):
        packed.append(
            {
                "key": key,
                "seen": len(g),
                "target": minimum(g.direct),
                "pair": passes(g.direct.gt(cutoff).sum(), len(g)),
            }
        )
    train = dev.merge(pd.DataFrame(packed), on="key", validate="1:1").merge(
        read("../repurpose/development.csv"), on="key", validate="1:1"
    )
    if (
        len(train) != len(dev)
        or not train.seen.eq(train.plates).all()
        or train.groupby("family").fold.nunique().gt(1).any()
    ):
        raise ValueError("Invalid folds")
    return train.sort_values("key", ignore_index=True)


def external():
    frozen = read("../repurpose/rankings.csv")
    methods = list(frozen.columns[4:])
    if len(methods) != 33:
        raise ValueError("Expected 33 fixed rankings")
    panel = read(
        "../shared_tests/tests.csv",
        usecols=["key", "name", "scope", "family", "plates_high"],
    )
    pool = panel[panel.scope.eq(HIGH)].copy()
    names = ["key", "family", "name"]
    test = pool[names].merge(
        frozen[frozen.role.eq("listed")][["key", *methods]],
        how="left",
        on="key",
        validate="1:1",
    )
    if (
        len(test) != len(pool)
        or len(test) < K
        or not np.isfinite(test[methods]).all().all()
        or test.family.isna().any()
    ):
        raise ValueError("Invalid test panel")
    return test.sort_values("key", ignore_index=True), methods


def data():
    train = train_only()
    test, methods = external()
    if set(train.family) & set(test.family) or set(train.key) & set(test.key):
        raise ValueError("Family leaked")
    return train, test, methods
