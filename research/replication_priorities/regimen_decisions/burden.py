"""Apply illustrative relative weights to two observed outcomes in matched trial arms."""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import invert_binomial_cdf, read, table
from regimen_decisions.evaluate import fmt, get_counts


def interval(e, n):
    # Four binomial margins with 1.25% error apiece, including both tails.
    tail = 0.05 / 8
    return (
        invert_binomial_cdf(e - 1, n, 1 - tail) if e else 0.0,
        invert_binomial_cdf(e, n, tail) if e < n else 1.0,
    )


def difference(rows, trial, outcome):
    (row,) = [r for r in rows if (r["trial"], r["outcome"]) == (trial, outcome)]
    (e, n), (f, m) = get_counts(row)
    al, au = interval(e, n)
    cl, cu = interval(f, m)
    return (n, m), e / n - f / m, al - cu, au - cl


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    (choice,) = read(HERE / "burden_pair.csv")
    outcomes = read(HERE / "observations.csv")
    trial = choice["trial"]
    base, benefit, benefit_lo, benefit_hi = difference(
        outcomes, trial, choice["first_event"]
    )
    other, harm, harm_lo, harm_hi = difference(outcomes, trial, choice["second_event"])
    if base != other:
        raise ValueError("The two outcomes require matching trial-arm denominators")
    rows = []
    for weight in (0.5, 1.0, 2.0):
        rows.append(
            [
                weight,
                *map(
                    fmt,
                    [
                        benefit + weight * harm,
                        benefit_lo + weight * harm_lo,
                        benefit_hi + weight * harm_hi,
                    ],
                ),
            ]
        )
    table(
        HERE / "weighted_burden.csv",
        [
            "relative_weight_second_event",
            "active_minus_comparator",
            "lower95",
            "upper95",
        ],
        rows,
        args.write,
    )
    threshold = -benefit / harm if harm != 0 and -benefit / harm >= 0 else None
    table(
        HERE / "weight_threshold.csv",
        [
            "first_event_difference",
            "second_event_difference",
            "weight_at_zero_difference",
        ],
        [[*map(fmt, [benefit, harm, threshold])]],
        args.write,
    )


if __name__ == "__main__":
    main()
