"""Translate the frozen forecasts to the units used for a treatment decision."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
METHODS = ["anchor", "no_effect", "gaussian", "empirical", "primary", "challenger"]


def clinical():
    trials = pd.read_csv(ROOT / "scored_trials.csv")
    out = trials[["drug", "trial"]].copy()
    out["weeks"] = trials.weeks
    out["active_cdr_sb_change"] = trials.active_mean_change
    out["placebo_cdr_sb_change"] = trials.placebo_mean_change
    out["observed_points_of_decline_averted"] = -trials.active_minus_placebo
    out["observed_lower95"] = -trials.upper95
    out["observed_upper95"] = -trials.lower95
    for method in METHODS:
        out[method + "_points_at_trial_horizon"] = trials[method] * trials.weeks / 78
    out["source"] = trials.source
    out.to_csv(ROOT / "clinical_effects.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    clinical()
