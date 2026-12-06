"""Compare the locked forecasts with the measured outcomes of the new drug."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from endpoint import clinical_scale, estimate

ROOT = Path(__file__).resolve().parent


def main():
    anchor = json.loads((ROOT / "early_trial.json").read_text())
    trials = json.loads((ROOT / "later_trials.json").read_text())
    forecasts = pd.read_csv(ROOT / "frozen.csv").set_index("method").forecast
    if (
        not trials
        or len({r["trial"] for r in trials}) != len(trials)
        or any(
            r["drug"] != anchor["drug"] or r["trial"] == anchor["trial"] for r in trials
        )
    ):
        raise ValueError("Inconsistent external trials")
    if not forecasts.index.is_unique or not np.isfinite(forecasts).all():
        raise ValueError("Invalid frozen forecasts")
    rows = []
    for trial in trials:
        observed, se = estimate(trial)
        for method, forecast in forecasts.items():
            rows.append(
                dict(
                    trial=trial["trial"],
                    method=method,
                    observed=observed,
                    observed_se=se,
                    forecast=forecast,
                    absolute_error=abs(observed - forecast),
                    observed_clinical=clinical_scale(observed, trial),
                    forecast_clinical=clinical_scale(forecast, trial),
                )
            )
    scores = pd.DataFrame(rows)
    scores.to_csv(ROOT / "scored.csv", index=False, float_format="%.12g")
    average = scores.groupby("method").absolute_error.mean()
    summary = average.rename("mean_absolute_error").to_frame()
    summary["primary_minus_method"] = average["primary"] - average
    summary.to_csv(ROOT / "comparison.csv", float_format="%.12g")


if __name__ == "__main__":
    main()
