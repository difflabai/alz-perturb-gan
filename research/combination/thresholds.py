"""Test the incremental decision to add the second agent at stated benefit thresholds."""

import pandas as pd
from regimen import ROOT


def main():
    primary = (
        pd.read_csv(ROOT / "risks.csv").query("endpoint == 'primary'").set_index("arm")
    )
    first_risk = primary.at["first", "rate"]
    contrast = (
        pd.read_csv(ROOT / "contrasts.csv")
        .query("endpoint == 'primary' and contrast == 'both minus first'")
        .iloc[0]
    )
    observed = -100 * contrast.estimate
    lower, upper = -100 * contrast.upper95, -100 * contrast.lower95
    results = []
    for row in pd.read_csv(ROOT / "frozen.csv").itertuples():
        predicted = 100 * (first_risk - row.primary_risk)
        for hurdle in (0, 1, 2, 5):
            add = predicted > hurdle
            value = observed - hurdle
            results.append(
                {
                    "source": row.source,
                    "rule": row.rule,
                    "minimum_benefit_per_100": hurdle,
                    "predicted_benefit_per_100": predicted,
                    "select_combination": add,
                    "observed_benefit_per_100": observed,
                    "lower95": lower,
                    "upper95": upper,
                    "trial_support": "add"
                    if lower > hurdle
                    else ("retain first" if upper < hurdle else "unresolved"),
                    "observed_shortfall_per_100": max(0, value) - (value if add else 0),
                }
            )
    pd.DataFrame(results).to_csv(
        ROOT / "thresholds.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
