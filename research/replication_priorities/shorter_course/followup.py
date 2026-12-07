"""Show how many additional outcomes could change an illustrative tolerance check."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table
from regimen_decisions.evaluate import fmt
from score import upper_limit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    (row,) = read(HERE / "followup.csv")
    a, n, c, m, ua, uc = (
        int(row[k])
        for k in (
            "continued_events",
            "continued_total",
            "reduced_events",
            "reduced_total",
            "continued_unresolved_cap",
            "reduced_unresolved_cap",
        )
    )
    if not (0 <= a <= a + ua <= n and 0 <= c <= c + uc <= m and n > 0 and m > 0):
        raise ValueError("Invalid follow-up counts")
    lower = c / m - (a + ua) / n
    upper = (c + uc) / m - a / n
    rows = []
    for tolerance in (2, 5, 10):
        additions = next(
            (
                i
                for i in range(uc + 1)
                if upper_limit((c + i, m), (a, n)) * 100 >= tolerance
            ),
            None,
        )
        rows.append(
            [
                str(tolerance),
                fmt(100 * lower),
                fmt(100 * upper),
                fmt(100 * upper_limit((c, m), (a, n))),
                "" if additions is None else str(additions),
            ]
        )
    table(
        HERE / "followup_sensitivity.csv",
        [
            "tolerance_pp",
            "extreme_low_excess_pp",
            "extreme_high_excess_pp",
            "count_upper_95_pp_with_zero_additional",
            "first_extra_reduced_events_to_reach_upper_tolerance",
        ],
        rows,
        args.write,
    )


if __name__ == "__main__":
    main()
