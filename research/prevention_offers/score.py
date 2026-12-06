"""Compare frozen trial-level forecasts with the external randomized comparison."""

import pandas as pd
from effects import ROOT, SIGN


def main():
    target = pd.read_csv(ROOT / "external_trial.csv")
    if target.analysis.duplicated().any() or (target.analysis == "primary").sum() != 1:
        raise ValueError("Expected one primary comparison and unique analysis labels")
    for events, total in [
        ("active_events", "active_n"),
        ("control_events", "control_n"),
    ]:
        if not ((target[total] > 0) & target[events].between(0, target[total])).all():
            raise ValueError("Invalid external event counts")

    active = 1000 * target.active_events / target.active_n
    control = 1000 * target.control_events / target.control_n
    clinical = target[
        ["analysis", "active_events", "active_n", "control_events", "control_n"]
    ].assign(
        active_per_1000=active,
        control_per_1000=control,
        benefit_per_1000=SIGN * (active - control),
    )
    clinical.to_csv(ROOT / "clinical.csv", index=False, float_format="%.12g")

    forecasts = pd.read_csv(ROOT / "frozen.csv")
    if (
        set(forecasts.method)
        != {
            "zero",
            "mean",
            "median",
            "fixed_effect",
            "random_effects",
            "primary",
            "challenger",
        }
        or forecasts.method.duplicated().any()
    ):
        raise ValueError("Expected seven distinct frozen forecasts")
    comparisons = forecasts.merge(
        clinical.loc[target.score_forecasts, ["analysis", "benefit_per_1000"]],
        how="cross",
    )
    comparisons["absolute_error_per_1000"] = (
        comparisons.effect_per_1000 - comparisons.benefit_per_1000
    ).abs()
    comparisons.to_csv(ROOT / "comparison.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
