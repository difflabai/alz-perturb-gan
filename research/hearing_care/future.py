"""Evaluate the frozen ACHIEVE forecasts on a published six-week HEARS-NPS report."""

import argparse
import json
from pathlib import Path

import numpy as np

from score import all_assigned_bounds, read, score_range

DEFINITION = {
    "trial": "NCT06930560",
    "visit": "week_6_before_delayed_treatment",
    "outcome": "patient_HHIE-S_0_to_40_at_least_10",
    "arms": ["immediate", "delayed"],
}


def evaluate(report):
    if (
        any(report.get(k) != v for k, v in DEFINITION.items())
        or not str(report.get("source") or "").strip()
    ):
        raise ValueError(
            "Provide a source and the prespecified trial, visit, patient outcome and arm order"
        )
    vectors = []
    for key in ("randomized", "assessed", "events"):
        values = report.get(key)
        if (
            not isinstance(values, list)
            or len(values) != 2
            or any(type(x) is not int or x < 0 for x in values)
        ):
            raise ValueError(f"Invalid arm counts for {key}")
        vectors.append(np.array(values))
    randomized, assessed, events = vectors
    if any(assessed == 0) or any(events > assessed) or any(assessed > randomized):
        raise ValueError("Inconsistent denominators")
    p = {k: np.array(v) for k, v in read("results")["forecast"].items()}
    return {
        "scores": score_range(assessed, [(y, y) for y in events], p),
        "all_assigned": all_assigned_bounds(randomized, assessed, events, events),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(
        json.dumps(
            evaluate(json.loads(parser.parse_args().report.read_text())), indent=2
        )
    )
