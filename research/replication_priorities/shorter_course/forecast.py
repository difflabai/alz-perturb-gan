"""Transport an earlier randomized contrast to the continued arm of a second trial."""

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from regimen_decisions.evaluate import (
    anchored,
    arms,
    fmt,
    forecasts,
    odds_ratio,
    read,
    table,
)


def jeffreys(row):
    events, total = int(row["events"]), int(row["total"])
    if not 0 <= events <= total or total == 0:
        raise ValueError("Invalid event count")
    return (events + 0.5) / (total + 1)


def predict(anchor):
    rates = [jeffreys(r) for r in arms(HERE / "development.csv")]
    continued, reduced = rates
    ratio = odds_ratio(reduced, continued)
    guesses = {
        "no_difference": anchor,
        "source_odds_ratio": anchored(ratio, anchor),
        "half_log_odds_ratio": anchored(math.sqrt(ratio), anchor),
        "source_risk_difference": max(0, min(1, anchor + reduced - continued)),
    }
    source = forecasts(rates, HERE)
    for setting in ("primary", "challenger"):
        long, short = source[setting + " continuous"]
        odds = odds_ratio(short, long)
        if odds is None:
            raise ValueError("Cannot transport odds at a probability boundary")
        guesses[setting] = anchored(odds, anchor)
    return guesses


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    (comparator,) = read(HERE / "comparator.csv")
    anchor = jeffreys(comparator)
    guesses = predict(anchor)
    table(
        HERE / "forecasts.csv",
        ["method", "continued_anchor", "reduced_risk", "excess_pp"],
        [
            [name, fmt(anchor), fmt(p), fmt((p - anchor) * 100)]
            for name, p in guesses.items()
        ],
        args.write,
    )


if __name__ == "__main__":
    main()
