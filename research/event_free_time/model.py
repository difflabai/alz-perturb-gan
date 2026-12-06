"""Fit or replay the shared ALZ v17 model on eight early intervals per assignment."""

import argparse
import math
import sys
from itertools import pairwise
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))


def prepare():
    early = pd.read_csv(ROOT / "early_curve.csv")
    if len(early) != 33 or early.time.iloc[0] != 0:
        raise ValueError("Expected 33 equally spaced early landmarks")
    rows = []
    for arm in ("active", "control"):
        # The risk set starts before any time-zero event.
        survival = [1.0, *early[arm].iloc[4::4]]
        for i, (start, end) in enumerate(pairwise(survival), 1):
            if not 0 < end <= start <= 1:
                raise ValueError(f"Invalid survival curve at interval {i}")
            rows.append((f"interval-{i:02}", arm, -math.log(end / start)))
    pd.DataFrame(rows, columns=["study", "condition", "effect"]).to_csv(
        ROOT / "development.csv", index=False, float_format="%.12f"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "fit", "replay"])
    parser.add_argument("variant", nargs="?", choices=["primary", "challenger"])
    parser.add_argument("seed", nargs="?", type=int, choices=[22, 251])
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        from fit import run

        if args.variant is None or args.seed is None:
            parser.error("A variant and seed are required")
        run(args.variant, args.seed, args.action == "replay", ROOT)
