"""Replay each original ten-per-fold selection on the measured joint endpoint."""

import csv

AS_OF = "22 December 2026"
PROJECT = "alz-perturb-gan"
NAME = "Alzheimer’s"
COUNT = "1,258"
COUNT_LABEL = "drug-library entries measured"
POOL = "1,168 mapped parents in five chemical-family folds"
ENDPOINT = "Aβ42 ≤80%, Aβ42/Aβ40 ratio ≤100% and surviving-cell count ≥90% of vehicle"
LEGACY_REPORT = "microglia.html"
EVALUATION = "Replay of frozen chemical-family selections on one donor’s measured amyloid and cell-count endpoints."
SOURCE = "paper_watch/drug_screen/amyloid_model/held_out.csv"


def evaluate(root):
    with (root / SOURCE).open(newline="") as f:
        rows = list(csv.DictReader(f))
    methods = {
        "Neighbors, amyloid and count": "neighbor_joint",
        "Neighbors, amyloid only": "neighbor_amyloid_only",
        "Ridge, amyloid and count": "ridge_joint",
        "Ridge, amyloid only": "ridge_amyloid_only",
    }
    flags = {"True": True, "False": False}
    picks = {
        name: [r["parent"] for r in rows if flags[r[f"{field}_selected"]]]
        for name, field in methods.items()
    }
    outcomes = {r["parent"]: flags[r["joint"]] for r in rows}
    return picks, outcomes
