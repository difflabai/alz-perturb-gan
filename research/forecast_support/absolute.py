"""Crude absolute differences across randomized arms over the published follow-up."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from absolute_benefit.score import risk_difference


def main():
    rows = pd.read_csv(ROOT / "events.csv")
    contrasts = [
        r.per_people
        * risk_difference(r.active_events, r.active_n, r.control_events, r.control_n)
        for r in rows.itertuples()
    ]
    rows[["lower95", "active_minus_control", "upper95"]] = contrasts
    rows.to_csv(ROOT / "absolute.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
