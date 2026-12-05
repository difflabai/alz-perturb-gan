"""Freeze class forecasts from the development table and four fitted models."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main(study_dir=ROOT):
    path = study_dir / "development.csv"
    data = pd.read_csv(path)
    grouped = data.groupby(["study", "condition"], as_index=False).effect.mean()
    median = float(grouped.groupby("study").effect.mean().median())
    rows = []
    for condition, values in grouped.groupby("condition").effect:
        rows.append(
            {
                "condition": condition,
                "fitting_studies": len(values),
                "null": 0.0,
                "pooled": median,
                "shrinkage": float(np.median([*values, median, median])),
            }
        )
    frame = pd.DataFrame(rows).set_index("condition")
    for variant in ("primary", "challenger"):
        members = []
        for seed in (22, 251):
            run = json.loads((study_dir / "fits" / f"{variant}-{seed}.json").read_text())
            if (
                run["development_sha256"]
                != hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                raise ValueError("fit and forecast development data differ")
            if run["updates"] != 3000 or run["release"] != "0.16.2":
                raise ValueError("wrong update count or release")
            members.append(pd.Series(run["forecast"]))
        frame[variant] = (members[0] + members[1]) / 2
    frame.to_csv(study_dir / "forecasts.csv")


if __name__ == "__main__":
    main()
