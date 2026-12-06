"""Reconcile observed dependence and the repeated daily-function assessments."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dose_retention.evaluate import box_bounds, mover
from validate import ARMS, ROOT, read_counts


def main():
    table = np.stack([read_counts("team", arm) for arm in (*ARMS, "both")])
    size = table.sum(axis=1)
    assessed = size - table[:, 1]
    events = table[:, 3]
    rate = events / assessed
    ci = np.array(
        [
            binomtest(y, n).proportion_ci(method="wilson")
            for y, n in zip(events, assessed)
        ]
    )
    w = np.array([0, -1, 0, 1])
    lo, hi = mover(w, rate, ci)
    lower, upper = box_bounds(
        w, np.column_stack((events / size, (events + table[:, 1]) / size))
    )
    pd.DataFrame(
        [
            {
                "contrast": "both minus memantine",
                "among_assessed": w @ rate,
                "lower95": lo,
                "upper95": hi,
                "missing_min": lower,
                "missing_max": upper,
            }
        ]
    ).to_csv(ROOT / "dependence.csv", index=False, float_format="%.12g")
    visits = pd.read_csv(ROOT / "adl_by_visit.csv")
    visits["both_minus_memantine"] = visits.both - visits["first"]
    visits["additive_forecast"] = visits["first"] + visits.second - visits.neither
    visits["interaction"] = visits.both - visits.additive_forecast
    visits.to_csv(ROOT / "adl_contrasts.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
