"""Bound first-year fall contrasts using ACHIEVE table 1's rounded follow-up counts."""

import argparse
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, rendered, table


def matches(n, row):
    # Both endpoints are admitted at an exact half-percentage tie.
    return all(
        2 * abs(100 * int(row[k]) - n * int(row[k + "_percent"])) <= n
        for k in ("fall", "recurrent", "injurious")
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    write = cli.parse_args().write
    data = {r["group"]: r for r in read(HERE / "year_one.csv")}
    cells = [
        data[k]
        for k in ("ARIC hearing", "ARIC education", "new hearing", "new education")
    ]
    ranges = [
        [n for n in range(1, int(r["randomized"]) + 1) if matches(n, r)] for r in cells
    ]
    feasible = [
        (a, b, c, d)
        for a, b, c, d in product(*ranges)
        if a + b + c + d == 925
        and matches(a + b, data["ARIC"])
        and matches(c + d, data["new"])
        and matches(a + c, data["all hearing"])
        and matches(b + d, data["all education"])
    ]
    if not feasible:
        raise ValueError("No follow-up denominators agree with the published table")
    results = []
    for start, cohort in ((0, "ARIC"), (2, "new")):
        active, control = cells[start : start + 2]
        x, y = int(active["fall"]), int(control["fall"])
        n, m = int(active["randomized"]), int(control["randomized"])
        observed, lower, upper = [], [], []
        for row in feasible:
            a, b = row[start : start + 2]
            observed.append(x / a - y / b)
            lower.append(x / n - (y + m - b) / m)
            upper.append((x + n - a) / n - y / m)
        results.append(
            [
                cohort,
                len(feasible),
                *rendered(
                    [
                        x / n - y / m,
                        min(observed),
                        max(observed),
                        min(lower),
                        max(upper),
                    ]
                ),
            ]
        )
    table(
        HERE / "sensitivity.csv",
        [
            "cohort",
            "feasible_denominator_sets",
            "recorded_difference",
            "complete_case_min",
            "complete_case_max",
            "all_randomized_min",
            "all_randomized_max",
        ],
        results,
        write,
    )


if __name__ == "__main__":
    main()
