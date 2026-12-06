"""Build arm-stratified person splits and counts for learning treatment rules."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from source import trial

ROOT = Path(__file__).resolve().parent
GROUPS = ("lower", "upper")
ARMS = ("comparator", "active")


def split_people():
    data = trial().copy()
    if not data.index.is_unique or data.index.hasnans or set(data.arm) != set(ARMS):
        raise ValueError("Expected independent participant IDs and two randomized arms")
    data["split_key"] = [
        hashlib.sha256(f"policy-v17/20261206/{i}".encode()).hexdigest()
        for i in data.index
    ]
    data = data.sort_values("split_key")
    data["half"] = data.groupby("arm").cumcount() % 2
    return data


def cutpoint(train):
    cut = float(train.baseline.median())
    if not np.isfinite(cut):
        raise ValueError("Missing development baseline measurements")
    return cut


def cells(frame, cut):
    group = np.where(frame.baseline.gt(cut), "upper", "lower")
    records = frame.assign(
        subgroup=group,
        events=frame.margin.ge(0).astype(int),
        missing=frame.margin.isna().astype(int),
    )
    counts = records.groupby(["subgroup", "arm"]).agg(
        events=("events", "sum"), total=("events", "size"), missing=("missing", "sum")
    )
    index = pd.MultiIndex.from_product([GROUPS, ARMS], names=["subgroup", "arm"])
    return counts.reindex(index, fill_value=0)


def development(data, half):
    train = data.loc[data.half.eq(half)]
    return cells(train, cutpoint(train))[["events", "total"]]


def main():
    people = split_people()
    for half in (0, 1):
        counts = development(people, half)
        if counts.total.min() < 2:
            raise ValueError(
                "Insufficient development participants for a randomized arm and baseline group"
            )
        counts.to_csv(ROOT / f"development{half}.csv", lineterminator="\n")


if __name__ == "__main__":
    main()
