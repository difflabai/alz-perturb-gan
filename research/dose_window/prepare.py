"""Prepare the fixed four-anchor experiment and hold out whole chemical scaffolds."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DESIGN = json.loads((ROOT / "design.json").read_text())
DOSES = np.array(DESIGN["doses_uM"])
ANCHORS = [0, 2, 4, 6]
MISSING = [1, 3, 5]
RESPONSES = [f"r{i}" for i in range(7)]


def write(frame, dest):
    frame.to_csv(dest, index=False, float_format="%.12g")


def split(out=ROOT):
    data = pd.read_csv(out / "curves.csv")
    if (
        data.point.isna().any()
        or not data.point.is_unique
        or data.scaffold.isna().any()
    ):
        raise ValueError("invalid chemical panel")
    featured = data.name.str.lower().isin(DESIGN["focal_names"])
    external_groups = set(data.loc[featured, "scaffold"])
    fold = data.scaffold.map(
        lambda s: int(hashlib.sha256(s.encode()).hexdigest()[:16], 16) % 5
    )
    data["reserved"] = fold.eq(4) | data.scaffold.isin(external_groups)
    data["focal"] = featured
    data["complete"] = data[RESPONSES].notna().all(axis=1)
    write(
        data[
            ["point", "name", "scaffold", "reserved", "focal", "complete", "n_series"]
        ],
        out / "split.csv",
    )
    valid = data[data.complete].sort_values("point")
    train = valid[~valid.reserved]
    test = valid[valid.reserved]
    if set(train.scaffold) & set(test.scaffold) or not len(train) or not len(test):
        raise ValueError("invalid scaffold split")
    anchors = [f"r{i}" for i in ANCHORS]
    write(train[["point", "scaffold", *RESPONSES]], out / "development.csv")
    write(test[["point", "scaffold", *anchors]], out / "reserved_inputs.csv")
    write(test[["point", *[f"r{i}" for i in MISSING]]], out / "reserved_outcomes.csv")


if __name__ == "__main__":
    split()
