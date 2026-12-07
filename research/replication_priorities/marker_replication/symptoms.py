"""Compare MRI-detected and symptomatic edema across Clarity AD genotypes."""

import argparse
import sys
from math import hypot
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import effect, read, table
from regimen_decisions.evaluate import fmt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    write = cli.parse_args().write
    groups = {r["stratum"]: r for r in read(HERE / "targets.csv")}
    symptoms = {r["stratum"]: r for r in read(HERE / "symptoms.csv")}
    if groups.keys() != symptoms.keys():
        raise ValueError("Symptom and safety populations must align")
    results, contrasts = [], []
    for outcome in ("MRI-detected", "symptomatic"):
        intervals = {}
        for label, g in groups.items():
            n, m = int(g["active_n"]), int(g["control_n"])
            a, c = int(g["active_events"]), int(g["control_events"])
            if outcome == "symptomatic":
                sa, sc = (
                    int(symptoms[label]["active_symptomatic"]),
                    int(symptoms[label]["control_symptomatic"]),
                )
                if not (0 <= sa <= a and 0 <= sc <= c):
                    raise ValueError(
                        "Symptomatic events must be a subset of imaging events"
                    )
                a, c = sa, sc
            d = a / n - c / m
            lo, hi = effect(a, n, c, m)
            intervals[label] = d, lo, hi
            results.append([outcome, label, a, n, c, m, *map(fmt, (d, lo, hi))])
        high, hl, hu = intervals["two copies"]
        low, ll, lu = intervals["zero copies"]
        delta = high - low
        contrasts.append(
            [
                outcome,
                *map(
                    fmt,
                    (
                        delta,
                        delta - hypot(high - hl, lu - low),
                        delta + hypot(hu - high, low - ll),
                    ),
                ),
            ]
        )
    table(
        HERE / "genotype_effects.csv",
        [
            "outcome",
            "stratum",
            "active_events",
            "active_n",
            "control_events",
            "control_n",
            "difference",
            "lower95",
            "upper95",
        ],
        results,
        write,
    )
    table(
        HERE / "genotype_contrasts.csv",
        [
            "outcome",
            "two_minus_zero_difference_in_risk_differences",
            "lower95",
            "upper95",
        ],
        contrasts,
        write,
    )


if __name__ == "__main__":
    main()
