"""Recalculate descriptive absolute differences between published regimens."""

import json
import math
from pathlib import Path
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
Z = NormalDist().inv_cdf(0.975)


def wilson(events, participants):
    if not 0 <= events <= participants or participants <= 0:
        raise ValueError("Invalid event count or denominator")
    p = events / participants
    denominator = 1 + Z**2 / participants
    center = (p + Z**2 / (2 * participants)) / denominator
    radius = (
        Z
        * math.sqrt(p * (1 - p) / participants + Z**2 / (4 * participants**2))
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def risk_difference(events, denominators):
    n1, n0 = denominators
    e1, e0 = events
    low1, high1 = wilson(e1, n1)
    low0, high0 = wilson(e0, n0)
    p1, p0 = e1 / n1, e0 / n0
    difference = p1 - p0
    lower = difference - math.hypot(p1 - low1, high0 - p0)
    upper = difference + math.hypot(high1 - p1, p0 - low0)
    return {
        "modified_percent": round(100 * p1, 2),
        "reference_percent": round(100 * p0, 2),
        "difference_points": round(100 * difference, 2),
        "interval_95_points": [round(100 * lower, 2), round(100 * upper, 2)],
    }


if __name__ == "__main__":
    trials = json.loads((HERE / "event_counts.json").read_text())
    results = {
        name: {
            event: risk_difference(counts, trial["denominators"])
            for event, counts in trial["events"].items()
        }
        for name, trial in trials.items()
    }
    (HERE / "risk_differences.json").write_text(json.dumps(results, indent=2) + "\n")
