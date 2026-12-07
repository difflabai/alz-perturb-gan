"""Score ordinal forecasts on another service and bound patient-reported response."""

import argparse
import hashlib
import json
import math

import numpy as np
from source import ROOT, STUDIES, record


def observed(study):
    raw = (ROOT / "sources" / f"{study}.json").read_bytes()
    return np.array(json.loads(raw)["counts_by_goal"]), hashlib.sha256(raw).hexdigest()


def forecasts(study):
    counts, digest = observed(study)
    empirical = counts / counts.sum(axis=1, keepdims=True)
    values = {
        "empirical": empirical,
        "first_goal_only": np.repeat(empirical[:1, :], 2, axis=0),
    }
    for variant in ("primary", "challenger"):
        fits = []
        for seed in (22, 251):
            fit = json.loads(
                (ROOT / "fits" / f"{study}-{variant}-{seed}.json").read_text()
            )
            if (
                fit["study"],
                fit["training_sha256"],
                fit["seed"],
                fit["variant"],
                fit["draws_per_goal"],
            ) != (study, digest, seed, variant, 4096):
                raise ValueError("Invalid source fit")
            draws = np.array(fit["draw_counts"])
            if (
                draws.shape != (2, 5)
                or np.any(draws < 0)
                or np.any(draws.sum(axis=1) != 4096)
            ):
                raise ValueError("Invalid draw histogram")
            fits.append(draws / 4096)
        values[variant] = np.mean(fits, axis=0)
    return values


def wilson(events, total):
    z = 1.959963984540054
    p = events / total
    radius = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return [
        (p + z * z / (2 * total) + sign * radius) / (1 + z * z / total)
        for sign in [-1, 1]
    ]


def score(counts, p):
    # Row k contains the four cumulative indicators for observed category k.
    indicators = np.arange(5)[:, None] <= np.arange(4)
    loss_by_rating = ((indicators - p.cumsum()[:-1]) ** 2).mean(axis=1)
    threshold = float(p[3:].sum())
    measured = counts[3:].sum() / counts.sum()
    return {
        "forecast": p.tolist(),
        "forecast_at_least_75": threshold,
        "absolute_rate_error": abs(threshold - measured),
        "ranked_probability_score": float(counts @ loss_by_rating / counts.sum()),
    }


def patient_bound(stats):
    # Apply one-sided Chebyshev (Cantelli) to a uniform draw from the actual
    # finite sample. The publication reports a sample SD rounded to two places.
    n = stats["n"]
    delta = stats["mean"] - 0.005 - 2
    variance = (n - 1) / n * (stats["sd"] + 0.005) ** 2
    fraction = delta**2 / (variance + delta**2) if delta > 0 else 0
    return {
        "measured": n,
        "lower": math.ceil(n * fraction),
        "upper": n - int(stats["range"][0] < 2),
        "threshold": 2,
        "fraction_lower_before_integer_rounding": fraction,
    }


def evaluate():
    result = {}
    for target in STUDIES:
        source = next(study for study in STUDIES if study != target)
        counts, _ = observed(target)
        predictions = forecasts(source)
        goals = []
        for i, row in enumerate(counts):
            total = int(row.sum())
            events = int(row[3:].sum())
            goals.append(
                {
                    "goal": i + 1,
                    "measured": total,
                    "at_least_75": events,
                    "fraction": events / total,
                    "wilson_95": wilson(events, total),
                    "models": {
                        name: score(row, p[i]) for name, p in predictions.items()
                    },
                }
            )
        result[target] = {"training_study": source, "goals": goals}
    passes = {}
    for name in ("primary", "challenger"):
        primary_goals = [v["goals"][0]["models"] for v in result.values()]
        passes[name] = all(
            g[name]["ranked_probability_score"]
            < g["empirical"]["ranked_probability_score"]
            and g[name]["absolute_rate_error"] <= 0.10
            for g in primary_goals
        )
    return {
        "held_study": result,
        "first_goal_criteria_met": passes,
        "practice_patient_first_goal": patient_bound(
            json.loads((ROOT / "patient_change.json").read_text())
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    record(ROOT / "results.json", evaluate(), a.write)
