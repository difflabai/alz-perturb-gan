"""Read baseline exposures and assigned care, with an explicit held-block boundary."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wheld_allocation"))
from wheld_data import records

MED = "Antipsy_current_YN"
CMAI = "CMAI_items_0"
BASE = [MED, CMAI, "NPI_NH_A_0", "NPI_NH_B_0", "FAST_0"]
FEATURES = [CMAI, "psychosis", "FAST_0", "arm"]
FOLLOW = [MED + "_1", "CMAI_items_1", "NPI_NH_A_1", "NPI_NH_B_1", "Death_new"]


def features(d):
    return d.assign(psychosis=d.NPI_NH_A_0 + d.NPI_NH_B_0)


def outcomes(d):
    x = features(d)
    x["change"] = (x.CMAI_items_1 - x[CMAI]).round(8)
    x["psychosis_change"] = x.NPI_NH_A_1 + x.NPI_NH_B_1 - x.psychosis
    x["off"] = x[MED + "_1"].eq(0)
    x["success"] = x.off & x.change.le(0)
    return x


def split(cache, block):
    baseline = features(records(cache, BASE))
    assert len(baseline) == 847 and baseline.groupby("home").arm.nunique().eq(1).all()
    dev = []
    offset = 0
    for nr, group in baseline.groupby("block", sort=False):
        if nr != block:
            part = records(cache, BASE + FOLLOW, offset=offset, limit=len(group))
            assert part.index.equals(group.index)
            dev.append(part)
        offset += len(group)
    train = outcomes(pd.concat(dev))
    train = train[train[MED].eq(1)]
    held = baseline[baseline.block.eq(block) & baseline[MED].eq(1)]
    assert set(train.home).isdisjoint(held.home)
    return train, held


def training(train):
    x = train[FEATURES].fillna(train[FEATURES].median()).to_numpy(float)
    raw = np.column_stack([x, 2 * train.success.astype(int) - 1])
    ids = train.index.to_numpy()
    digest = hashlib.sha256(
        raw.astype("<f8").tobytes() + ids.astype("<i8").tobytes()
    ).hexdigest()
    return raw, {"source_ids": ids, "input_sha256": np.array(digest)}


def table(frame, name, write):
    path = HERE / name
    data = frame.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if write:
        path.write_text(data)
    elif path.read_text() != data:
        raise ValueError(f"Result differs from {name}")
