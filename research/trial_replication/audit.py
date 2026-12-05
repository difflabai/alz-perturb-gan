"""Recalculate the analysis inputs from the published arm counts or estimates."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify_estimates(trials):
    factor = 78.0 / trials.weeks
    se = (trials.upper95 - trials.lower95) / 3.92
    if "reported_se" in trials:
        se = trials.reported_se.fillna(se)
    np.testing.assert_allclose(trials.effect, -trials.active_minus_placebo * factor)
    np.testing.assert_allclose(trials.se, se * factor)


def audit():
    anchors = pd.read_csv(ROOT / "anchors.csv")
    confirmations = pd.read_csv(ROOT / "confirmations.csv")
    if set(anchors.drug) != set(confirmations.drug):
        raise ValueError("the drug panels differ")
    trials = pd.concat([anchors, confirmations], ignore_index=True)
    for key in ("trial", "nct"):
        if key in trials and (trials[key].isna().any() or not trials[key].is_unique):
            raise ValueError(f"missing or repeated trial identifier in {key}")
    verify_estimates(anchors)
    verify_estimates(confirmations)


if __name__ == "__main__":
    audit()
