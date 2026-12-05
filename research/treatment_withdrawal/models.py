"""Prepare a disjoint training panel and fit or replay the ALZ reference models."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "patient_outcomes"
sys.path.insert(0, str(PARENT))
from fit import FORMULATION, run
from forecast import main as combine


def training_data():
    design = json.loads((HERE / "design.json").read_text())
    for name, key in [
        ("development.csv", "development_sha256"),
        ("formulation.json", "formulation_sha256"),
    ]:
        if hashlib.sha256((PARENT / name).read_bytes()).hexdigest() != design[key]:
            raise ValueError(f"parent input changed: {name}")
    data = pd.read_csv(PARENT / "development.csv")
    excluded = set(design["excluded_parent_studies"])
    if not excluded.issubset(data.study.unique()):
        raise ValueError("unrecognized study exclusion")
    data = data.loc[~data.study.isin(excluded)]
    if data.loc[data.condition.eq(design["condition"]), "study"].nunique() < 2:
        raise ValueError("insufficient independent training cohorts")
    data.to_csv(HERE / "development.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    training_data()
    for variant in FORMULATION["variants"]:
        for seed in FORMULATION["seeds"]:
            run(variant, seed, not args.refit, HERE)
    combine(HERE)
