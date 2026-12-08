"""Load the measured source candidates and isolate target labels by compound."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "paper_watch/drug_screen/amyloid_check"
KEYS = ["chemical", "dose_uM"]
FEATURES = ["log2_dose", "map2", "cux2", "synapses", "b3t"]
HASH = "11d09b38b13729581e8ed2c87c8f3bbef7d0a1b0883650be17505653027c1be1"


def save_table(frame, name, write):
    path = HERE / name
    value = frame.to_csv(
        index=False, float_format="%.12g", lineterminator="\n"
    ).encode()
    if write:
        path.write_bytes(value)
    elif path.read_bytes() != value:
        raise ValueError(f"{name} differs from replay")


def joint(frame):
    return np.minimum.reduce([frame.synapses, frame.map2, frame.b3t + 30])


def read():
    path = DATA / "bassil_readouts.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH
    measurements = pd.read_csv(path)
    assert not measurements.duplicated(["culture", *KEYS]).any()
    return measurements


def source():
    data = read()
    double = data[data.culture == "double"].copy()
    names = sorted(
        set(double.chemical), key=lambda n: hashlib.sha256(n.encode()).digest()
    )
    fold_by_name = {name: i % 4 for i, name in enumerate(names)}
    rows = double[double.dose_uM.isin([12.5, 50])].copy()
    rows["fold"] = rows.chemical.map(fold_by_name)
    rows["log2_dose"] = np.log2(rows.dose_uM)
    rows["source_score"] = joint(rows)
    return rows.sort_values(KEYS).reset_index(drop=True)


def outcomes(names):
    data = read()
    subset = data[(data.culture == "triple") & data.chemical.isin(names)].copy()
    subset["target_score"] = joint(subset)
    return subset[KEYS + ["map2", "synapses", "b3t", "target_score"]].rename(
        columns={k: "target_" + k for k in ["map2", "synapses", "b3t"]}
    )


def training(fold):
    src = source()
    train = src[src.fold != fold]
    return train.merge(
        outcomes(train.chemical.unique()), on=KEYS, validate="one_to_one"
    )


def digest(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
