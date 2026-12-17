"""Shared stable readers for the archived comparisons."""

import gzip
import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
TISSUE = {"copd": "airway", "osteo": "bone", "alz": "neuron"}[STUDY]


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def read(name, **kw):
    return pd.read_csv(
        HERE / name,
        keep_default_na=False,
        na_values=[""],
        low_memory=False,
        float_precision="round_trip",
        **kw,
    )


def dump(name, data, check):
    raw = (
        data.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
        if isinstance(data, pd.DataFrame)
        else (
            json.dumps(
                data, indent=2, sort_keys=True, allow_nan=False, ensure_ascii=False
            )
            + "\n"
        ).encode()
    )
    path = HERE / name
    z = name.endswith(".gz")
    if check:
        if (gzip.decompress(path.read_bytes()) if z else path.read_bytes()) != raw:
            raise ValueError("changed " + name)
    else:
        path.write_bytes(gzip.compress(raw, mtime=0) if z else raw)


def verify():
    for k, v in json.loads((HERE / "roster.json").read_text())["inputs"].items():
        if sha(k) != v:
            raise ValueError("unfrozen " + k)


def assigned():
    x = read("../parent_levels/current.csv")
    if x.key.duplicated().any():
        raise ValueError("duplicate")
    return x[~x.gap.eq("material")].copy()
