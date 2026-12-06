"""Tabulate linked, observed and missing outcomes from the checksummed trial records."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "treatment_policy"))
from split_trial import ARMS, split_people


def prepare():
    people = split_people()
    threshold = json.loads((ROOT / "design.json").read_text())["secondary_cut"]
    for name, source, cutoff in [
        ("first", "margin", 0),
        ("second", "secondary", threshold),
    ]:
        values = people[source]
        people[name] = np.select(
            [values.isna(), values.ge(cutoff)], ["missing", "yes"], default="no"
        )
    levels = ["no", "yes", "missing"]
    index = pd.MultiIndex.from_product(
        [ARMS, levels, levels], names=["arm", "first", "second"]
    )
    patterns = (
        people.groupby(["arm", "first", "second"]).size().reindex(index, fill_value=0)
    )
    patterns.to_csv(ROOT / "observed.csv", header=["people"])
    for half in (0, 1):
        train = people.loc[people.half == half, ["arm", "first", "second"]].replace(
            "missing", "no"
        )
        binary = pd.MultiIndex.from_product(
            [ARMS, levels[:2], levels[:2]], names=index.names
        )
        counts = train.groupby(index.names).size().reindex(binary, fill_value=0)
        counts.to_csv(ROOT / f"development{half}.csv", header=["people"])


if __name__ == "__main__":
    prepare()
