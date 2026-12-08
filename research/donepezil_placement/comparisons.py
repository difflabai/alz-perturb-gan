"""Describe switch versus continuation using the four randomized groups."""

import argparse

import numpy as np
import pandas as pd

from source import HERE, table


def compare(write):
    data = pd.read_csv(HERE / "published_landmarks.csv").set_index(["group", "month"])
    at_risk = pd.read_csv(HERE / "at_risk.csv").set_index(["arm", "month"])
    rows = []
    # Published marginal arm intervals allow an approximate independent-arm
    # MOVER interval for a difference. Printed risks have only two decimals.
    for month in [6, 12, 24, 36, 48]:
        for arm, ref in [("B", "C"), ("B", "D"), ("A", "C"), ("D", "C")]:
            a, b = (data.loc[(g, month)] for g in (arm, ref))
            va, vb = a.risk_or_difference, b.risk_or_difference
            diff = va - vb
            lower = upper = np.nan
            if a.bounds_ordered and b.bounds_ordered:
                lower = diff - np.hypot(va - a.lower, b.upper - vb)
                upper = diff + np.hypot(a.upper - va, vb - b.lower)
            rows.append(
                (
                    arm,
                    ref,
                    month,
                    at_risk.loc[(arm, month), "at_risk"],
                    at_risk.loc[(ref, month), "at_risk"],
                    va * 100,
                    vb * 100,
                    diff * 100,
                    lower * 100,
                    upper * 100,
                )
            )
    table(
        pd.DataFrame(
            rows,
            columns=[
                "arm",
                "reference",
                "month",
                "arm_at_risk",
                "reference_at_risk",
                "arm_risk_pct",
                "reference_risk_pct",
                "difference_points",
                "approx_lower",
                "approx_upper",
            ],
        ),
        "clinical_choices.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    compare(p.parse_args().write)
