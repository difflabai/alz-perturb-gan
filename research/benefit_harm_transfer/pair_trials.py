"""Construct historical replication pairs independently of the target program."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def adjacent(rows):
    pairs = []
    for drug, group in rows.sort_values(["year", "trial"]).groupby("drug"):
        studies = list(group.itertuples())
        for a, b in zip(studies, studies[1:]):
            pairs.append((drug, a.trial, b.trial, a.effect, a.se, b.effect))
    return pairs


def history():
    rows = pd.read_csv(ROOT.parent / "patient_outcomes/trials.csv")
    rows["year"] = rows.study.str.extract(r"(\d{4})", expand=False).astype(int)
    rows["strength"] = (
        rows.arm.str.extractall(r"(\d+)")[0].astype(int).groupby(level=0).max()
    )
    # For equal upper doses prefer the standard formulation, then source order.
    rows = rows.sort_values(
        ["condition", "year", "study", "strength", "arm"],
        ascending=[True, True, True, False, True],
        kind="stable",
    )
    rows = rows.drop_duplicates(["condition", "study"]).rename(
        columns={"condition": "drug", "study": "trial"}
    )
    rows["effect"] = -rows.effect
    rows["se"] = (rows.high - rows.low) / (2 * 1.959963984540054)
    return adjacent(rows)


def main():
    df = pd.DataFrame(
        history(),
        columns=["drug", "first", "next", "first_effect", "first_se", "next_effect"],
    )
    if (
        (df["first"] == df["next"]).any()
        or df.first_se.le(0).any()
        or df.duplicated(["drug", "first", "next"]).any()
    ):
        raise ValueError("Invalid trial pair or standard error")
    df["x"] = df.first_effect / df.first_se
    df["y"] = df.next_effect / df.first_se
    if not np.isfinite(df[["x", "y"]]).all().all():
        raise ValueError("Nonfinite trial contrast")
    df.to_csv(
        ROOT / "history.csv", index=False, float_format="%.12g", lineterminator="\n"
    )


if __name__ == "__main__":
    main()
