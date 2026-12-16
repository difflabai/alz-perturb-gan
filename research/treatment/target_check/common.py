"""Shared local readers. Reuse earlier identities and the family split."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "lower_dose"))
from source_panel import CUT, STUDY
from source_panel import SLOTS as PRIOR

LINE = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}[STUDY]
VIEWS = PRIOR[:12]
CUTOFF = CUT


def read(name, **kw):
    return pd.read_csv(
        HERE / name,
        low_memory=False,
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
        **kw,
    )


def dump(name, t, check):
    if isinstance(t, pd.DataFrame):
        raw = t.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    else:
        raw = (
            json.dumps(t, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
            + "\n"
        ).encode()
    file = HERE / name
    if check:
        x = file.read_bytes()
        if (gzip.decompress(x) if name.endswith(".gz") else x) != raw:
            raise ValueError(name)
    else:
        file.write_bytes(gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(name):
    return json.loads((HERE / name).read_text())


def identities():
    m = read("../cell_functions/identities.csv.gz")
    dev = read("../repurpose/development.csv").key
    t = m[m.panel.isin(["original", "added"]) | m.key.isin(dev)].copy()
    if (
        len(t) != t.key.nunique()
        or t.inchikey.duplicated().any()
        or not set(dev) <= set(t.key)
        or set(t[t.panel != "other"].key)
        != set(read("../parent_levels/current.csv").key)
    ):
        raise ValueError("drug identity")
    return t.sort_values("key", ignore_index=True)


def groups():
    tr = read("../repurpose/development.csv")[["key", *VIEWS, "fold"]]
    a = read("../growth_transfer/families.csv")[
        ["key", "name", "family", "role", "inchikey"]
    ]
    cal = read("../wider_plates/drugs.csv.gz", usecols=["key", "calibration"])
    high = read(
        "../wider_plates/levels.csv.gz",
        usecols=["key", "pert_dose", "direct", "held", "plates"],
    )
    h = high[high.pert_dose.eq(10) & high.held.eq(0) & high.plates.ge(2)][
        ["key", "direct"]
    ]
    train = (
        tr.merge(a[a.role.eq("development")], on="key", validate="1:1")
        .merge(cal[cal.calibration.eq(1)][["key"]], on="key", validate="1:1")
        .merge(h, on="key", validate="1:1")
    )
    x = read("../lower_dose/inputs.csv")[["key", "name", "family", "inchikey", *VIEWS]]
    if (
        set(train.family) & set(x.family)
        or set(train.inchikey) & set(x.inchikey)
        or train.groupby("family").fold.nunique().max() != 1
        or set(train.fold) != set(range(5))
    ):
        raise ValueError("family split")
    if set(x.key) != set(
        read("../shared_tests/eligible.csv").dropna(subset=["10 µM"]).key
    ):
        raise ValueError("held set")
    if (
        not np.isfinite(train[[*VIEWS, "direct"]]).all().all()
        or not np.isfinite(x[VIEWS]).all().all()
    ):
        raise ValueError("missing")
    for part in (train, x):
        if len(part.merge(identities(), on=["key", "inchikey"], validate="1:1")) != len(
            part
        ):
            raise ValueError("roster")
    return train.sort_values("key", ignore_index=True), x.sort_values(
        "key", ignore_index=True
    )
