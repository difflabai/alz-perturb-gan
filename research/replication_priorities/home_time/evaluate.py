"""Audit the contribution of death, facility stays and missing claims to D-CARE home time."""

import argparse
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, rendered, table


def full_mean(row, missing_mean, rounding=0):
    n, linked = int(row["randomized"]), int(row["linked"])
    return (
        linked * (float(row["mean_home"]) + rounding) + (n - linked) * missing_mean
    ) / n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    arms = {r["arm"]: r for r in read(HERE / "home_days.csv")}
    contributions = []
    for arm, row in arms.items():
        home = float(row["mean_home"])
        dead = float(row["mean_days_not_alive"])
        away = int(row["maximum_days"]) - home
        contributions.append(
            [
                arm,
                int(row["randomized"]) - int(row["linked"]),
                *rendered((home, away, dead, away - dead)),
            ]
        )
    table(
        HERE / "decomposition.csv",
        [
            "arm",
            "missing",
            "home_days",
            "days_away_or_dead",
            "days_not_alive",
            "overnights_in_facilities",
        ],
        contributions,
        write,
    )
    result = []
    for active, control in (
        ("health system", "usual"),
        ("community", "usual"),
        ("health system", "community"),
    ):
        treated, comparator = arms[active], arms[control]
        treated_mean = float(treated["mean_home"])
        comparator_mean = float(comparator["mean_home"])
        horizon = int(treated["maximum_days"])
        if horizon != int(comparator["maximum_days"]):
            raise ValueError("Different durations")
        for treated_offset, comparator_offset in product((0, -30, -90), repeat=2):
            contrast = full_mean(treated, treated_mean + treated_offset) - full_mean(
                comparator, comparator_mean + comparator_offset
            )
            result.append(
                [
                    active,
                    control,
                    "offset",
                    treated_offset,
                    comparator_offset,
                    *rendered([contrast]),
                ]
            )
        # The source means were printed to one decimal place. Include that
        # rounding in the outer bounds, keeping missing home time in [0,546].
        for label, x, y, epsilon in (
            ("lower", 0, horizon, -0.05),
            ("upper", horizon, 0, 0.05),
        ):
            contrast = full_mean(treated, x, epsilon) - full_mean(
                comparator, y, -epsilon
            )
            result.append([active, control, label, "", "", *rendered([contrast])])
    table(
        HERE / "sensitivity.csv",
        [
            "active",
            "comparator",
            "scenario",
            "active_missing_offset_days",
            "comparator_missing_offset_days",
            "crude_difference_days",
        ],
        result,
        write,
    )


if __name__ == "__main__":
    main()
