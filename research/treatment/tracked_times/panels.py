"""Shared stable readers for the archived comparisons."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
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


BANDS = [
    0.001,
    0.00245,
    0.0055,
    0.0123,
    0.027,
    0.0613,
    0.1371,
    0.3065,
    0.685,
    1.4,
    3.1,
    7.5,
    16,
    35,
]
CELLS = ["HEK293", "HepG2"]
CHANNELS = ["GLO", "FLO"]
TIMES = [8, 16, 24, 32, 40]
TASKS = [c + "_" + s for c in CELLS for s in CHANNELS]
CODE = ["hg", "hf", "lg", "lf"]
FEATURES = [k + "_" + str(t) for k in CODE for t in [8, 16]]
VIEWS = [
    "Fingerprint",
    "ChemBERTa",
    "Assay networks",
    "CellGemma prefix",
    "CellGemma measured",
    "CellGemma generated",
    "Combined",
]
SLOTS = ["log_level", *FEATURES, *VIEWS]
SEEDS = [22, 251]
INDEX = ["key", "spid", "level"]
GROUP = ["key", "band"]


def mass(z):
    return 1 / z.groupby("key").key.transform("size").to_numpy(dtype=float)


def orient(x, ch):
    return -x if ch == "GLO" else x


def decode(wide, days):
    out = {}
    for task, code in zip(TASKS, CODE, strict=True):
        for t in days:
            src = task + "_" + str(t)
            out[code + "_" + str(t)] = orient(wide[src], task.split("_")[1])
    return pd.DataFrame(out)


def clean(x):
    return np.clip(x, -100.0, 100.0) / 100
