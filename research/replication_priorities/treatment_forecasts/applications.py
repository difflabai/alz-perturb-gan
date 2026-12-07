"""Apply the previously scored forecasts to three additional published trial arms."""

import argparse

from evaluate import (
    HERE,
    LEARNED_GAN,
    METHODS,
    RAW,
    closer_over_interval,
    effect,
    read,
    rendered,
    table,
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    forecasts = {}
    for row in read(HERE / "predictions.csv"):
        if row["analysis"] == "full panel" and row["role"] == "primary":
            forecasts.setdefault(row["comparison"], {})[row["method"]] = float(
                row["predicted_pp"]
            )
    results = []
    for study in read(HERE / "applications.csv"):
        e, n, f, m = (
            int(study[c])
            for c in ("active_events", "active_n", "control_events", "control_n")
        )
        if n <= 0 or m <= 0 or not (0 <= e <= n and 0 <= f <= m):
            raise ValueError("Invalid application trial counts")
        observed = 100 * (e / n - f / m)
        interval = [100 * x for x in effect(e, n, f, m)]
        forecasts_for_trial = forecasts[study["matched_comparison"]]
        if forecasts_for_trial.keys() != set(METHODS):
            raise ValueError("Missing or extra method in source forecasts")
        resolution = closer_over_interval(
            forecasts_for_trial[LEARNED_GAN], forecasts_for_trial[RAW], interval
        )
        for method, forecast in forecasts_for_trial.items():
            results.append(
                [
                    study["study"],
                    method,
                    *rendered(
                        [forecast, observed, *interval, abs(forecast - observed)]
                    ),
                    resolution if method == LEARNED_GAN else "",
                ]
            )
    table(
        HERE / "application_scores.csv",
        [
            "study",
            "method",
            "predicted_pp",
            "observed_pp",
            "lower95_pp",
            "upper95_pp",
            "absolute_error_pp",
            "closer_across_interval",
        ],
        results,
        args.write,
    )


if __name__ == "__main__":
    main()
