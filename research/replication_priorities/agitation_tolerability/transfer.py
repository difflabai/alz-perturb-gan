"""Check forecast event counts and transport three contrasts to a known comparator risk."""

import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import ARMS, arms, effect, read, rendered, table


def predictive_interval(events, total, target_n, prior, *, tail=0.0125):
    """Equal-tailed beta-binomial count interval, 97.5% by default."""
    if not 0 < tail < 0.5:
        raise ValueError("Invalid predictive tail probability")
    alpha, beta = events + prior, total - events + prior
    # Adjacent beta-binomial probabilities share their normalizing constant.
    log_mass = [0.0]
    for k in range(target_n):
        log_mass.append(
            log_mass[-1]
            + math.log(target_n - k)
            - math.log(k + 1)
            + math.log(k + alpha)
            - math.log(target_n - k - 1 + beta)
        )
    peak = max(log_mass)
    mass = [math.exp(x - peak) for x in log_mass]
    normalizer = math.fsum(mass)
    lower = None
    cumulative = 0.0
    for k, weight in enumerate(mass):
        cumulative += weight / normalizer
        if lower is None and cumulative >= tail:
            lower = k
        if cumulative >= 1 - tail:
            return lower, k
    raise ArithmeticError("Predictive quantiles unavailable")


def transported_rates(active, control, new_control):
    if not (0 < control < 1 and 0 < active < 1):
        raise ValueError("Source rates must support all three contrast scales")
    odds_ratio = (active / (1 - active)) / (control / (1 - control))
    return {
        "risk difference": max(0, min(1, new_control + active - control)),
        "risk ratio": min(1, new_control * active / control),
        "odds ratio": (new_control * odds_ratio)
        / (1 - new_control + new_control * odds_ratio),
    }


def event_count(events, total):
    e, n = int(events), int(total)
    if not 0 <= e <= n or n <= 0:
        raise ValueError("Invalid event count or denominator")
    return e, n


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    source = [
        event_count(r["events"], r["total"]) for r in arms(HERE / "development.csv")
    ]
    active, control = (e / n for e, n in source)
    intervals, diagnostics = [], []
    for row in read(HERE / "evaluation.csv"):
        target = [event_count(row[a + "_events"], row[a + "_total"]) for a in ARMS]
        for arm, (e, n), (observed, size) in zip(ARMS, source, target, strict=True):
            for prior, name in ((0.5, "Jeffreys"), (1.0, "uniform")):
                lower, upper = predictive_interval(e, n, size, prior)
                expected = size * (e + prior) / (n + 2 * prior)
                intervals.append(
                    [
                        row["cohort"],
                        arm,
                        name,
                        e,
                        n,
                        size,
                        *rendered([expected]),
                        lower,
                        upper,
                        observed,
                        int(lower <= observed <= upper),
                    ]
                )
        new_active, new_control = (e / n for e, n in target)
        for method, forecast in transported_rates(active, control, new_control).items():
            diagnostics.append(
                [
                    row["cohort"],
                    method,
                    *rendered(
                        [new_control, forecast, new_active, forecast - new_active]
                    ),
                ]
            )
    table(
        HERE / "predictive_counts.csv",
        [
            "cohort",
            "arm",
            "prior",
            "source_events",
            "source_n",
            "evaluation_n",
            "expected_count",
            "count_lower",
            "count_upper",
            "observed_count",
            "inside",
        ],
        intervals,
        args.write,
    )
    table(
        HERE / "comparator_diagnostic.csv",
        [
            "cohort",
            "source_contrast",
            "observed_control",
            "forecast_active",
            "observed_active",
            "signed_error",
        ],
        diagnostics,
        args.write,
    )
    context = []
    for row in read(HERE / "clinical_counts.csv"):
        a, n = event_count(row["active_events"], row["active_n"])
        c, m = event_count(row["comparison_events"], row["comparison_n"])
        context.append(
            [
                row["study"],
                row["endpoint"],
                row["contrast"],
                *rendered([a / n, c / m, a / n - c / m, *effect(a, n, c, m)]),
            ]
        )
    table(
        HERE / "clinical_contrasts.csv",
        [
            "study",
            "endpoint",
            "contrast",
            "active_risk",
            "comparison_risk",
            "difference",
            "lower95",
            "upper95",
        ],
        context,
        args.write,
    )


if __name__ == "__main__":
    main()
