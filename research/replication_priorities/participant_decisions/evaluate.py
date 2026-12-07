"""Score frozen development probabilities on held-out participants."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import read, table
from daily_function.evaluate import interval
from regimen_decisions.evaluate import fmt


def totals(rows, key):
    groups = defaultdict(lambda: [0, 0])
    for row in rows:
        pair = groups[row[key]]
        pair[0] += int(row["events"])
        pair[1] += int(row["n"])
    return groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    write = cli.parse_args().write
    cells = read(HERE / "cells.csv")
    development = [r for r in cells if r["cohort"] == "development"]
    test = [r for r in cells if r["cohort"] == "evaluation"]
    observed = []
    for cohort, rows in (("development", development), ("evaluation", test)):
        for variable in ("profile", "simple"):
            if variable == "simple" and all(r["simple"] == r["profile"] for r in rows):
                continue
            for label, (e, n) in totals(rows, variable).items():
                observed.append(
                    [
                        cohort,
                        variable,
                        label,
                        e,
                        n,
                        fmt(e / n),
                        *map(fmt, interval(e / n, n)),
                    ]
                )
        e = sum(int(r["events"]) for r in rows)
        n = sum(int(r["n"]) for r in rows)
        observed.append(
            [cohort, "all", "all", e, n, fmt(e / n), *map(fmt, interval(e / n, n))]
        )
    table(
        HERE / "observed.csv",
        ["cohort", "grouping", "group", "events", "n", "risk", "lower95", "upper95"],
        observed,
        write,
    )
    total = sum(int(r["n"]) for r in test)
    prior = sum(int(r["events"]) for r in development) / sum(
        int(r["n"]) for r in development
    )
    profiles = totals(development, "profile")
    baseline = {"development prevalence": ("profile", dict.fromkeys(profiles, prior))}
    for variable, name in (
        ("profile", "matched counts"),
        ("simple", "single marker"),
        ("alternative", "alternative marker set"),
    ):
        if variable == "simple" and all(r["simple"] == r["profile"] for r in cells):
            continue
        if variable == "alternative" and all(
            r["alternative"] == r["simple"] for r in cells
        ):
            continue
        baseline[name] = (
            variable,
            {key: e / n for key, (e, n) in totals(development, variable).items()},
        )
    baseline["shrunk counts"] = (
        "profile",
        {key: (e + 4 * prior) / (n + 4) for key, (e, n) in profiles.items()},
    )
    for variant in ("primary", "challenger"):
        members = [
            {r["profile"]: r for r in read(HERE / f"{variant}_{s}.csv")}
            for s in (22, 251)
        ]
        for scale in ("positive", "continuous"):
            predictions = {
                key: mean(float(member[key][scale]) for member in members)
                for key in profiles
            }
            baseline[f"{variant} {scale}"] = ("profile", predictions)
    predictions, summary = [], []
    for name, (variable, model) in baseline.items():
        loss = forecast_sum = 0
        signed = defaultdict(float)
        for r in test:
            p = model[r[variable]]
            if not 0 <= p <= 1:
                raise ValueError("Invalid predicted probability")
            e, n = int(r["events"]), int(r["n"])
            loss += e * (1 - p) ** 2 + (n - e) * p**2
            forecast_sum += p * n
            signed[r["profile"]] += p * n - e
            predictions.append(
                [name, r["profile"], r["simple"], r["alternative"], e, n, fmt(p)]
            )
        summary.append(
            [
                name,
                total,
                *map(
                    fmt,
                    (
                        forecast_sum / total,
                        sum(int(r["events"]) for r in test) / total,
                        loss / total,
                        sum(abs(v) for v in signed.values()) / total,
                    ),
                ),
            ]
        )
    table(
        HERE / "predictions.csv",
        ["method", "profile", "simple", "alternative", "events", "n", "forecast"],
        predictions,
        write,
    )
    table(
        HERE / "scores.csv",
        [
            "method",
            "n",
            "forecast_risk",
            "observed_risk",
            "brier",
            "profile_calibration_error",
        ],
        summary,
        write,
    )


if __name__ == "__main__":
    main()
