"""Score held-out reduced-course events and bound the excess over continued treatment."""

import argparse
import math
import sys
from pathlib import Path
from statistics import NormalDist

from scipy.stats import beta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import arms, effect, read, table
from regimen_decisions.evaluate import fmt


def counts(row):
    e, n = int(row["events"]), int(row["total"])
    if not 0 <= e <= n or n <= 0:
        raise ValueError("Invalid observed counts")
    return e, n


def upper_limit(short, long):
    # Wilson score bounds at 90% two-sided give 95% one-sided components.
    z = NormalDist().inv_cdf(0.95)
    displacements = []
    for (events, total), sign in zip((short, long), (1, -1), strict=True):
        p = events / total
        center = p + z * z / (2 * total)
        half = z * math.sqrt(p * (1 - p) / total + (z / (2 * total)) ** 2)
        bound = (center + sign * half) / (1 + z * z / total)
        displacements.append(bound - p)
    return short[0] / short[1] - long[0] / long[1] + math.hypot(*displacements)


def summary(long, short):
    p = short[0] / short[1]
    q = long[0] / long[1]
    lo, hi = effect(*short, *long)
    return (p - q, lo, hi, upper_limit(short, long))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    source = [counts(row) for row in arms(HERE / "development.csv")]
    comparisons = {"earlier": summary(*source)}
    target = read(HERE / "target.csv")
    for row in target:
        long = (int(row["continued_events"]), int(row["continued_total"]))
        short = (int(row["reduced_events"]), int(row["reduced_total"]))
        if not all(0 <= e <= n and n > 0 for e, n in [short, long]):
            raise ValueError("Invalid target counts")
        name = row["comparison"]
        if name in comparisons:
            raise ValueError("Duplicate comparison")
        comparisons[name] = summary(long, short)
    (primary,) = [r for r in target if r["comparison"] == "primary"]
    (anchor,) = read(HERE / "comparator.csv")
    if counts(anchor) != (
        int(primary["continued_events"]),
        int(primary["continued_total"]),
    ):
        raise ValueError("Primary comparator differs from the frozen anchor")
    se, sn = int(primary["reduced_events"]), int(primary["reduced_total"])
    observed = se / sn
    risk_low = beta.ppf(0.025, se, sn - se + 1) if se else 0
    risk_high = beta.ppf(0.975, se + 1, sn - se) if se < sn else 1
    probs = {
        r["method"]: float(r["reduced_risk"]) for r in read(HERE / "forecasts.csv")
    }
    scores = []
    paired = []
    for name, p in probs.items():
        error = 100 * abs(p - observed)
        brier = observed * (1 - p) ** 2 + (1 - observed) * p**2
        scores.append([name, fmt(p), fmt(observed), fmt(error), fmt(brier)])
        if name in ("primary", "challenger"):
            for baseline, b in probs.items():
                if baseline in ("primary", "challenger"):
                    continue
                contrasts = [(p - b) * (p + b - 2 * r) for r in [risk_low, risk_high]]
                paired.append(
                    [
                        name,
                        baseline,
                        fmt((p - b) * (p + b - 2 * observed)),
                        fmt(min(contrasts)),
                        fmt(max(contrasts)),
                    ]
                )
    table(
        HERE / "scores.csv",
        [
            "method",
            "forecast_reduced",
            "observed_reduced",
            "absolute_error_pp",
            "brier",
        ],
        scores,
        args.write,
    )
    table(
        HERE / "brier_contrasts.csv",
        ["model", "baseline", "model_minus_baseline", "low", "high"],
        paired,
        args.write,
    )
    table(
        HERE / "effects.csv",
        [
            "comparison",
            "excess_pp",
            "lower_95_pp",
            "upper_95_pp",
            "upper_one_sided_95_pp",
        ],
        [[label, *[fmt(100 * v) for v in a]] for label, a in comparisons.items()],
        args.write,
    )
    e1, lo1, hi1, _ = comparisons["earlier"]
    e2, lo2, hi2, upper = comparisons["primary"]
    change = e2 - e1
    table(
        HERE / "transport.csv",
        ["target_minus_earlier_pp", "lower_95_pp", "upper_95_pp"],
        [
            [
                fmt(100 * x)
                for x in (
                    change,
                    change - math.hypot(e2 - lo2, hi1 - e1),
                    change + math.hypot(hi2 - e2, e1 - lo1),
                )
            ]
        ],
        args.write,
    )
    table(
        HERE / "tolerances.csv",
        ["allowed_excess_per_100", "count_upper_bound_per_100", "below_tolerance"],
        [
            [str(m), fmt(100 * upper), str(100 * upper < m).lower()]
            for m in (0, 2, 5, 10)
        ],
        args.write,
    )


if __name__ == "__main__":
    main()
