"""Calibrate prediction error in prior programs before evaluating the new trial."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from forecast_support.forecast import predict_queries


def pilot():
    a = json.loads((ROOT / "pilot.json").read_text())
    arms = [a["active"], a["control"]]
    if a["scale"] == "percentage_points":
        means = np.array([v["events"] / v["n"] for v in arms])
        variances = means * (1 - means) / [v["n"] for v in arms]
        factor = 100
    elif a["scale"] == "points":
        means = np.array([v["mean"] for v in arms])
        variances = [v["sd"] ** 2 / v["n"] for v in arms]
        factor = 1
    else:
        raise ValueError("Unknown outcome scale")
    effect = factor * (means[1] - means[0])
    unit = factor * np.sqrt(np.sum(variances))
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("The pilot standard error must be positive")
    return a, pd.DataFrame(
        [dict(key=a["key"], panel="clinical", x=effect / unit, unit=unit)]
    )


def main():
    a, query = pilot()
    predictions = predict_queries(query)
    settings = ["zero", "same", "half", "linear", "empirical", "primary", "challenger"]
    if set(predictions.method) != set(settings):
        raise ValueError("Unexpected reference or model settings")
    # Keep the extrapolation audit and also evaluate the previously defined fallback.
    guarded = predictions.loc[predictions.method.eq("primary")].copy()
    guarded["method"] = "primary_with_fallback"
    guarded["audit_prediction"] = guarded.returned_prediction.fillna(guarded.x)
    predictions = pd.concat([predictions, guarded], ignore_index=True)
    history = pd.read_csv(
        ROOT.parent / "vitamin_d_transfer/holdout.csv", usecols=["key", "observed"]
    ).drop_duplicates()
    calibration = predictions.loc[predictions.panel.eq("holdout")].merge(
        history, on="key", validate="many_to_one"
    )
    if (
        len(history) != 4
        or set(calibration.key) != set(history.key)
        or calibration.duplicated(["key", "method"]).any()
        or not calibration.groupby("method").size().eq(4).all()
    ):
        raise ValueError("Expected four independent calibration programs per method")
    calibration["absolute_residual"] = (
        calibration.observed - calibration.audit_prediction
    ).abs()
    calibration[
        ["key", "method", "observed", "audit_prediction", "absolute_residual"]
    ].to_csv(ROOT / "calibration.csv", index=False, float_format="%.12f")
    # ceil((4+1)*0.8) = 4. Four calibration programs cannot give a finite 90% rank.
    radii = (
        calibration.groupby("method")
        .absolute_residual.max()
        .rename("radius_standardized")
    )
    forecast = predictions.loc[predictions.panel.eq("clinical")].join(
        radii, on="method"
    )
    forecast["estimate"] = forecast.audit_prediction * forecast.unit
    radius = forecast.radius_standardized * forecast.unit
    forecast["lower80"] = (forecast.estimate - radius).clip(lower=-a["scale_range"])
    forecast["upper80"] = (forecast.estimate + radius).clip(upper=a["scale_range"])
    forecast[
        [
            "key",
            "method",
            "x",
            "unit",
            "eligible",
            "radius_standardized",
            "estimate",
            "lower80",
            "upper80",
        ]
    ].to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12f")


if __name__ == "__main__":
    main()
