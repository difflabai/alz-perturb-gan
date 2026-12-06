"""Distinguish the observed six-week IDDD contrast from baseline imbalance and attrition."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def run():
    arms = pd.read_csv(ROOT / "iddd_arms.csv").set_index("arm", verify_integrity=True)
    if not ((arms.observed > 0) & (arms.observed <= arms.randomized)).all():
        raise ValueError("Invalid complete-case count")
    frac = arms.observed / arms.randomized
    # Bounds use the full 0–44 scale for the randomized pairs outside Table 3.
    lo = frac * arms.six_weeks
    hi = lo + (1 - frac) * 44
    difference = arms.six_weeks["one_visit"] - arms.six_weeks["ten_visits"]
    baseline = arms.baseline["one_visit"] - arms.baseline["ten_visits"]
    result = {
        "week6_benefit_from_rounded_means": difference,
        "baseline_difference": baseline,
        "difference_in_mean_changes": difference - baseline,
        "sample_lower": lo["one_visit"] - hi["ten_visits"],
        "sample_upper": hi["one_visit"] - lo["ten_visits"],
    }
    (ROOT / "sensitivity.json").write_text(
        json.dumps({k: round(v, 6) for k, v in result.items()}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
