"""Test direct arm predictions and transport of a fixed odds ratio to a new trial."""

import argparse
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import (
    arms,
    effect,
    read,
    simultaneous_arm_interval,
    table,
)


def odds_ratio(active, comparator):
    if active in (0.0, 1.0) or comparator in (0.0, 1.0):
        return None
    return active * (1 - comparator) / (comparator * (1 - active))


def anchored(ratio, risk):
    return ratio * risk / (1 - risk + ratio * risk)


def risks_and_bounds(counts):
    return (
        [e / n for e, n in counts],
        [simultaneous_arm_interval(e, n) for e, n in counts],
    )


def fmt(x):
    return "" if x is None else f"{x:.10f}"


def forecasts(empirical, folder=HERE):
    models = {"source frequencies": empirical}
    for setting in ("primary", "challenger"):
        members = [
            arms(folder / f"enriched_{setting}_{seed}.csv") for seed in (22, 251)
        ]
        for scale in ("positive", "continuous"):
            pairs = [[float(r[scale + "_risk"]) for r in data] for data in members]
            if any(not 0 <= p <= 1 for pair in pairs for p in pair):
                raise ValueError("Invalid probability in saved forecasts")
            models[f"{setting} {scale}"] = [
                mean(values) for values in zip(*pairs, strict=True)
            ]
    return models


def get_counts(row):
    return [
        (int(row[a + "_events"]), int(row[a + "_n"])) for a in ("active", "comparator")
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    write = cli.parse_args().write
    source = [
        (int(r["events"]), int(r["total"])) for r in arms(HERE / "development.csv")
    ]
    empirical, bounds = risks_and_bounds(source)
    (al, au), (cl, cu) = bounds
    # Simultaneous 97.5% marginal limits give at least 95% for this source odds ratio.
    src_lo, src_hi = odds_ratio(al, cu), odds_ratio(au, cl)
    table(
        HERE / "source_effect.csv",
        ["odds_ratio", "lower95", "upper95"],
        [[fmt(odds_ratio(*empirical)), fmt(src_lo), fmt(src_hi)]],
        write,
    )
    models = forecasts(empirical)
    direct, calibrated, effects, sensitivity = [], [], [], []
    for r in read(HERE / "observations.csv"):
        counts = get_counts(r)
        (a, c), ((al, au), (cl, cu)) = risks_and_bounds(counts)
        observed = a - c
        key = [r["trial"], r["outcome"]]
        effects.append(
            [*key, *map(fmt, [a, c, observed, *effect(*counts[0], *counts[1])])]
        )
        if r["role"] != "target":
            continue
        ratios = {"equal odds": 1.0}
        for method, (p, q) in models.items():
            diff = p - q
            direct.append(
                [
                    *key,
                    method,
                    *map(
                        fmt,
                        [
                            p,
                            q,
                            p - a,
                            abs(p - a),
                            diff,
                            diff - observed,
                            abs(diff - observed),
                        ],
                    ),
                ]
            )
            ratios[method] = odds_ratio(p, q)
        for method, ratio in ratios.items():
            if ratio is None:
                calibrated.append([*key, method, *[""] * 7])
                continue
            pred = anchored(ratio, c)
            calibrated.append(
                [
                    *key,
                    method,
                    *map(
                        fmt,
                        [
                            ratio,
                            pred,
                            pred - c,
                            pred - a,
                            abs(pred - a),
                            anchored(ratio, cl) - au,
                            anchored(ratio, cu) - al,
                        ],
                    ),
                ]
            )
        # Vary the source odds over its simultaneous interval at the observed control rate.
        # This display conditions on that control estimate and excludes target uncertainty.
        sensitivity.append(
            [*key, *map(fmt, [c, anchored(src_lo, c), anchored(src_hi, c)])]
        )
    table(
        HERE / "effects.csv",
        [
            "trial",
            "outcome",
            "active_risk",
            "comparator_risk",
            "difference",
            "lower95",
            "upper95",
        ],
        effects,
        write,
    )
    table(
        HERE / "direct.csv",
        [
            "trial",
            "outcome",
            "method",
            "active_forecast",
            "comparator_forecast",
            "active_error",
            "absolute_active_error",
            "forecast_difference",
            "difference_error",
            "absolute_difference_error",
        ],
        direct,
        write,
    )
    table(
        HERE / "anchored.csv",
        [
            "trial",
            "outcome",
            "method",
            "odds_ratio",
            "active_forecast",
            "forecast_difference",
            "error",
            "absolute_error",
            "error_lower95",
            "error_upper95",
        ],
        calibrated,
        write,
    )
    table(
        HERE / "source_uncertainty.csv",
        [
            "trial",
            "outcome",
            "observed_comparator_risk",
            "active_forecast_lower95",
            "active_forecast_upper95",
        ],
        sensitivity,
        write,
    )


if __name__ == "__main__":
    main()
