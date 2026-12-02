"""Rank a CSV of measured compounds for a repeat of the tau and viability assay."""

import argparse
import csv
import json
import math
from pathlib import Path


def score(parameters, tau, viability):
    if not (math.isfinite(tau) and math.isfinite(viability)):
        raise ValueError("Both first-replicate Z-scores must be finite")
    values = [tau, viability, min(-2 - tau, viability + 1)]
    logit = parameters["intercept"] + sum(
        w * ((max(-6.0, min(6.0, v)) - mu) / sd)
        for w, v, mu, sd in zip(
            parameters["coefficients"],
            values,
            parameters["means"],
            parameters["scales"],
            strict=True,
        )
    )
    return 1 / (1 + math.exp(-logit))


def rank(source, parameters, destination):
    with source.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"compound", "tau_z", "viability_z"}.issubset(
            reader.fieldnames
        ):
            raise ValueError("Expected columns compound,tau_z,viability_z")
        rows = list(reader)
    for row in rows:
        tau, viability = float(row["tau_z"]), float(row["viability_z"])
        row["retest_score"] = score(parameters, tau, viability)
        row["first_measurement_margin"] = min(-2 - tau, viability + 1)
    for value, rank_field in (
        ("first_measurement_margin", "margin_rank"),
        ("retest_score", "retest_rank"),
    ):
        rows.sort(key=lambda row: (-row[value], row["compound"]))
        for place, row in enumerate(rows, 1):
            row[rank_field] = place
    columns = list(
        dict.fromkeys(
            [
                *reader.fieldnames,
                "retest_score",
                "retest_rank",
                "first_measurement_margin",
                "margin_rank",
            ]
        )
    )
    with destination.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).parent / "results/retest_model.json",
    )
    a = p.parse_args()
    rank(a.input, json.loads(a.model.read_text()), a.output)
