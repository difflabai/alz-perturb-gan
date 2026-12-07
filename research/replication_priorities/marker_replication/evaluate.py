"""Check external trial forecasts against observed risks and strong count benchmarks."""

import argparse
import sys
from collections import defaultdict
from math import expm1, log1p
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import arms, effect, read, table
from pretreatment.evaluate import source
from regimen_decisions.evaluate import anchored, fmt, odds_ratio


def pooled_rates(folders):
    """Count every distinct source stratum once."""
    rows = [arms(folder / "development.csv") for folder in folders]
    return [
        sum(int(r["events"]) for r in group) / sum(int(r["total"]) for r in group)
        for group in zip(*rows, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    targets = read(HERE / "targets.csv")
    folders = {HERE / r["source_folder"] for r in targets if r["source_folder"]}
    baseline = pooled_rates(folders)
    effects, risks, conditional = [], [], []
    scores = defaultdict(list)
    for r in targets:
        a, n, c, m = (
            int(r[key])
            for key in ("active_events", "active_n", "control_events", "control_n")
        )
        if not (0 <= a <= n and 0 <= c <= m and n > 0 and m > 0):
            raise ValueError("Invalid randomized arm count")
        p, q = a / n, c / m
        label = r["stratum"]
        effects.append([label, *map(fmt, (p, q, p - q, *effect(a, n, c, m)))])
        if not r["source_folder"]:
            continue
        models = dict(source(HERE / r["source_folder"]))
        if len(folders) > 1:
            models["pooled source counts"] = baseline
        duration = float(r["time_ratio"])
        if duration <= 0:
            raise ValueError("Expected positive target/source duration ratio")
        for name, (pa, pc) in models.items():
            horizons = {"source duration": (pa, pc)}
            adjusted = tuple(-expm1(duration * log1p(-v)) for v in (pa, pc))
            if duration != 1:
                horizons["target duration"] = adjusted
            for horizon, (active, control) in horizons.items():
                risks.append(
                    [
                        label,
                        name,
                        horizon,
                        *map(
                            fmt,
                            (
                                active,
                                control,
                                active - p,
                                control - q,
                                active - control,
                                (active - control) - (p - q),
                            ),
                        ),
                    ]
                )
                scores[name, horizon, "both arms"].append(
                    (
                        (abs(active - p) + abs(control - q)) / 2,
                        (n * abs(active - p) + m * abs(control - q)) / (n + m),
                        n + m,
                    )
                )
            ratio = odds_ratio(*adjusted)
            if ratio is None:
                raise ValueError(
                    "Conditional odds transfer requires interior source risks"
                )
            forecast = anchored(ratio, q)
            conditional.append(
                [label, name, *map(fmt, (q, ratio, forecast, p, forecast - p))]
            )
            scores[name, "target duration", "observed comparator"].append(
                (abs(forecast - p), abs(forecast - p), n)
            )
        conditional.append(
            [label, "same as comparator", *map(fmt, (q, 1, q, p, q - p))]
        )
        scores["same as comparator", "target duration", "observed comparator"].append(
            (abs(q - p), abs(q - p), n)
        )
    table(
        HERE / "effects.csv",
        ["stratum", "active_risk", "control_risk", "difference", "lower95", "upper95"],
        effects,
        write,
    )
    table(
        HERE / "risks.csv",
        [
            "stratum",
            "method",
            "horizon",
            "active_forecast",
            "control_forecast",
            "active_error",
            "control_error",
            "forecast_difference",
            "difference_error",
        ],
        risks,
        write,
    )
    table(
        HERE / "conditional.csv",
        [
            "stratum",
            "method",
            "observed_control",
            "odds_ratio",
            "active_forecast",
            "observed_active",
            "error",
        ],
        conditional,
        write,
    )
    summary = []
    for key, observations in sorted(scores.items()):
        equal_arm, by_size, sizes = zip(*observations, strict=True)
        summary.append(
            [
                *key,
                len(observations),
                fmt(mean(equal_arm)),
                fmt(
                    sum(err * n for err, n in zip(by_size, sizes, strict=True))
                    / sum(sizes)
                ),
            ]
        )
    table(
        HERE / "scores.csv",
        [
            "method",
            "horizon",
            "evaluation",
            "strata",
            "mean_absolute_error",
            "participant_weighted_absolute_error",
        ],
        summary,
        write,
    )


if __name__ == "__main__":
    main()
