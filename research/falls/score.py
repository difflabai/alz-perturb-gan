"""Score frozen forecasts and intervals against reserved trial outcomes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    community = pd.read_csv(ROOT / "community_test.csv").assign(cohort="community")
    external = pd.read_csv(ROOT / "external_outcomes.csv")
    outcomes = pd.concat([community, external[community.columns]], ignore_index=True)
    bands = pd.read_csv(ROOT / "bands.csv")
    if set(bands.point) != set(outcomes.point) or outcomes.point.duplicated().any():
        raise ValueError("targets differ from frozen panel")
    scored = bands.merge(outcomes, on="point", validate="many_to_one")
    scored["absolute_log_error"] = abs(np.log(scored.forecast / scored.active_rate))
    scored["absolute_rate_error"] = abs(scored.forecast - scored.active_rate)
    scored["covered"] = scored.active_rate.between(scored.low, scored.high)
    scored["width"] = scored.high - scored.low
    scored["resolved"] = scored.direction != "unresolved"
    scored.to_csv(ROOT / "scored.csv", index=False, float_format="%.12g")
    metrics = scored.groupby(["cohort", "method"], as_index=False).agg(
        trials=("point", "count"),
        mean_absolute_log_error=("absolute_log_error", "mean"),
        mean_absolute_rate_error=("absolute_rate_error", "mean"),
        covered=("covered", "sum"),
        mean_interval_width=("width", "mean"),
        direction_resolved=("resolved", "sum"),
    )
    metrics.to_csv(ROOT / "comparison.csv", index=False, float_format="%.12g")
    best = {}
    passed = {}
    for cohort in ["community", "disease"]:
        errors = (
            metrics[metrics.cohort == cohort]
            .set_index("method")
            .mean_absolute_log_error
        )
        reference = errors.drop(["primary", "challenger"]).idxmin()
        best[cohort] = reference
        passed[cohort] = bool(errors["primary"] < errors[reference])
    decision = {
        "primary_beats_all_baselines": passed,
        "best_baseline": best,
        "passes_both": all(passed.values()),
    }
    (ROOT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    observed = pd.read_csv(ROOT / "external_inputs.csv").merge(
        external, on="point", validate="one_to_one"
    )
    observed = observed[observed.cohort == "disease"].copy()
    observed["falls_averted_per_100_person_years"] = 100 * (
        observed.control_rate - observed.active_rate
    )
    observed["crude_rate_ratio"] = observed.active_rate / observed.control_rate
    observed.to_csv(ROOT / "observed.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
