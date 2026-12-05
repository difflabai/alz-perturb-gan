"""Compare equal-budget shortlists against independently adjudicated outcomes."""

import argparse
import csv
import json
from pathlib import Path


def score(picks, outcomes):
    """One slot per unique intervention per method. None means unresolved."""
    names = list(picks)
    if len(names) < 2 or any(not isinstance(ids, list) for ids in picks.values()):
        raise ValueError("Supply at least two named lists of intervention IDs")
    budget = len(picks[names[0]])
    if not budget:
        raise ValueError("Shortlists must have a positive budget")
    rows = []
    for method, ids in picks.items():
        if len(ids) != budget or len(set(ids)) != budget:
            raise ValueError(f"{method} must have {budget} distinct interventions")
        if any(not isinstance(k, str) or not k.strip() for k in ids):
            raise ValueError(f"{method} contains an invalid intervention ID")
        values = [outcomes[k] for k in ids]  # A missing ID is a join error.
        if any(v is not None and type(v) is not bool for v in values):
            raise ValueError("Use True, False or None for each adjudicated outcome")
        hits = values.count(True)
        unknown = values.count(None)
        rows.append(
            {
                "method": method,
                "hits": hits,
                "budget": budget,
                "unresolved": unknown,
                "yield_bounds": [hits / budget, (hits + unknown) / budget],
                "picks": [{"id": k, "hit": v} for k, v in zip(ids, values)],
            }
        )
    return sorted(rows, key=lambda r: -r["hits"])


def read_outcomes(path):
    values = {"pass": True, "fail": False, "unknown": None}
    outcomes = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["id"]
            if key in outcomes:
                raise ValueError(f"Duplicate outcome for {key}")
            outcomes[key] = values[row["outcome"]]
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "picks", type=Path, help="JSON object mapping methods to lists of IDs"
    )
    parser.add_argument(
        "outcomes", type=Path, help="CSV with id,outcome (pass, fail, unknown)"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            score(json.loads(args.picks.read_text()), read_outcomes(args.outcomes)),
            indent=2,
        )
    )
