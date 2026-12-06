"""Put recurrent-event incidence ratios on a common reference rate within each study."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    rates = pd.read_csv(ROOT / "observed_rates.csv")
    effects = pd.read_csv(ROOT / "vitamin_d_outcomes.csv")
    if rates.study.duplicated().any() or not set(rates.study) <= set(effects.study):
        raise ValueError("Rate and effect tables refer to different studies")
    rows = rates.merge(
        effects[["study", "ratio", "lower", "upper"]], on="study", validate="one_to_one"
    )
    rows["reported_difference_per_100py"] = 100 * (
        rows.active_per_py - rows.control_per_py
    )
    # For recurrent-event rates only. Condition on the reported control rate.
    # A dementia hazard ratio does not supply an absolute cumulative risk.
    recurrent = rows.measure.eq("IRR")
    for label, field in [
        ("difference", "ratio"),
        ("lower", "lower"),
        ("upper", "upper"),
    ]:
        rows["reference_" + label + "_per_100py"] = (
            100 * rows.control_per_py * (rows[field] - 1)
        ).where(recurrent)
    rows.to_csv(ROOT / "absolute_rates.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
