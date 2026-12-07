"""Compare frozen arm forecasts with independent clinical event counts."""

import argparse
import math
import sys
from functools import cache
from itertools import product
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "risk_readout"))
from calibrate import read, table

sys.path.insert(0, str(HERE.parent))
from external_populations.evaluate import effect

ARMS = ("active", "control")


def arms(path):
    rows = read(path)
    keyed = {r["arm"]: r for r in rows}
    if len(rows) != 2 or keyed.keys() != set(ARMS):
        raise ValueError(f"Expected one row for each trial arm in {path.name}")
    return [keyed[a] for a in ARMS]


def forecasts(folder=HERE):
    source = arms(folder / "development.csv")
    total = [int(r["total"]) for r in source]
    events = [int(r["events"]) for r in source]
    baseline = [e / n for e, n in zip(events, total, strict=True)]
    pooled = sum(events) / sum(total)
    result = {
        "source frequencies": baseline,
        "half pooled": [(p + pooled) / 2 for p in baseline],
        "common risk": [pooled, pooled],
    }
    for sampling, setting in product(
        ("ordinary", "enriched"), ("primary", "challenger")
    ):
        members = [
            arms(folder / f"{sampling}_{setting}_{seed}.csv") for seed in (22, 251)
        ]
        for scale in ("positive", "continuous"):
            pairs = [[float(r[scale + "_risk"]) for r in rows] for rows in members]
            if any(not 0 <= p <= 1 for pair in pairs for p in pair):
                raise ValueError("Arm forecast outside [0,1]")
            result[f"{sampling} {setting} {scale}"] = [
                mean(values) for values in zip(*pairs, strict=True)
            ]
    return result


def invert_binomial_cdf(k, n, target):
    """Solve P(X <= k | n,p) = target for p using log binomial coefficients."""
    log_coefficients = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        for i in range(k + 1)
    ]
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = (lo + hi) / 2
        log_p, log_q = math.log(mid), math.log1p(-mid)
        cdf = math.fsum(
            math.exp(c + i * log_p + (n - i) * log_q)
            for i, c in enumerate(log_coefficients)
        )
        if cdf > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@cache
def simultaneous_arm_interval(e, n):
    """97.5% exact interval for one arm gives at least 95% jointly for two."""
    tail = 0.0125
    if not 0 <= e <= n or n <= 0:
        raise ValueError("Invalid target event count")
    lo = 0.0 if e == 0 else invert_binomial_cdf(e - 1, n, 1 - tail)
    hi = 1.0 if e == n else invert_binomial_cdf(e, n, tail)
    return lo, hi


def paired_score_interval(predicted, baseline, bounds):
    # The shared Y² terms cancel. With equal arm weights, the slope for a
    # target arm risk is baseline minus forecast.
    intercept = sum(p * p - b * b for p, b in zip(predicted, baseline, strict=True)) / 2
    lower = upper = intercept
    for p, b, (lo, hi) in zip(predicted, baseline, bounds, strict=True):
        endpoints = ((b - p) * lo, (b - p) * hi)
        lower += min(endpoints)
        upper += max(endpoints)
    return lower, upper


def brier(predicted, risks):
    return mean(
        y * (1 - p) ** 2 + (1 - y) * p**2 for p, y in zip(predicted, risks, strict=True)
    )


def rendered(values):
    return [f"{v:.10f}" for v in values]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument(
        "--data-dir",
        type=Path,
        default=HERE,
        help="Directory containing the development fits and evaluation counts",
    )
    args = cli.parse_args()
    folder, write = args.data_dir, args.write
    methods = forecasts(folder)
    baseline = methods["source frequencies"]
    table(
        folder / "forecasts.csv",
        ["method", "active_risk", "control_risk"],
        [[method, *rendered(pair)] for method, pair in methods.items()],
        write,
    )
    effects, scores = [], []
    for cohort in read(folder / "evaluation.csv"):
        counts = [(int(cohort[a + "_events"]), int(cohort[a + "_total"])) for a in ARMS]
        bounds = [simultaneous_arm_interval(e, n) for e, n in counts]
        risks = [e / n for e, n in counts]
        p, q = risks
        difference = p - q
        lower, upper = effect(*counts[0], *counts[1])
        effects.append([cohort["cohort"], *rendered([p, q, difference, lower, upper])])
        base_score = brier(baseline, risks)
        for method, pair in methods.items():
            contrast = pair[0] - pair[1]
            score = brier(pair, risks)
            mae = mean(abs(v - r) for v, r in zip(pair, risks, strict=True))
            lo, hi = paired_score_interval(pair, baseline, bounds)
            scores.append(
                [
                    cohort["cohort"],
                    method,
                    *rendered(
                        [
                            contrast,
                            abs(contrast - difference),
                            mae,
                            score,
                            score - base_score,
                            lo,
                            hi,
                        ]
                    ),
                ]
            )
    table(
        folder / "effects.csv",
        ["cohort", "active_risk", "control_risk", "difference", "lower95", "upper95"],
        effects,
        write,
    )
    table(
        folder / "scores.csv",
        [
            "cohort",
            "method",
            "predicted_difference",
            "absolute_difference_error",
            "mean_absolute_arm_error",
            "brier",
            "delta_brier",
            "delta_lower95",
            "delta_upper95",
        ],
        scores,
        write,
    )


if __name__ == "__main__":
    main()
