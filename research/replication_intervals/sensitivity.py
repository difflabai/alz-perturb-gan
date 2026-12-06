"""Bound the observed-case Cornell difference by varying missing week-13 scores."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    evidence = json.loads((ROOT / "confirmation.json").read_text())["observed_week13"]
    a, c = (evidence[key] for key in ("sertraline", "placebo"))
    target = json.loads((ROOT / "pilot.json").read_text())["threshold"]
    rows = []
    for a_missing in (0, a["mean"], 38):
        for c_missing in (0, c["mean"], 38):
            active_mean = (
                a["mean"] * a["observed"] + a_missing * (a["n"] - a["observed"])
            ) / a["n"]
            control_mean = (
                c["mean"] * c["observed"] + c_missing * (c["n"] - c["observed"])
            ) / c["n"]
            rows.append(
                dict(
                    missing_active_mean=a_missing,
                    missing_placebo_mean=c_missing,
                    control_minus_active=control_mean - active_mean,
                    reaches_threshold=control_mean - active_mean >= target,
                )
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "sensitivity.csv", index=False, float_format="%.8f"
    )


if __name__ == "__main__":
    main()
