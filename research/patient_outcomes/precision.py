"""Freeze a random-effects reference alongside both v17 predictions for a second trial."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def random_effects(effects, standard_errors):
    """DerSimonian–Laird between-study variance and inverse-variance mean."""
    fixed = 1 / standard_errors**2
    mean = np.average(effects, weights=fixed)
    q = np.sum(fixed * (effects - mean) ** 2)
    denom = fixed.sum() - np.sum(fixed**2) / fixed.sum()
    tau2 = max(0.0, (q - (len(effects) - 1)) / denom) if len(effects) > 1 else 0.0
    return float(np.average(effects, weights=1 / (standard_errors**2 + tau2))), float(
        tau2
    )


def main():
    target = json.loads((ROOT / "second_design.json").read_text())
    development = pd.read_csv(ROOT / "development.csv")
    # A mean of arm SEs bounds the SE of their mean when shared-control covariance is unknown.
    clusters = development.groupby(["study", "condition"], as_index=False)[
        ["effect", "se"]
    ].mean()
    forecasts = pd.read_csv(ROOT / "forecasts.csv").set_index("condition")
    by_class = {}
    for name, group in clusters.groupby("condition"):
        mean, tau2 = random_effects(group.effect.to_numpy(), group.se.to_numpy())
        by_class[name] = {"studies": len(group), "estimate": mean, "tau_squared": tau2}
        forecasts.loc[name, "random_effects"] = mean
    cols = ["null", "pooled", "shrinkage", "primary", "challenger", "random_effects"]
    prediction = forecasts.loc[target["active_condition"], cols].copy()
    if target["comparator_condition"]:
        prediction -= forecasts.loc[target["comparator_condition"], cols]
    result = {
        "target": target,
        "development_by_condition": by_class,
        "predictions": {
            k: float(v) if np.isfinite(v) else None for k, v in prediction.items()
        },
    }
    (ROOT / "second_forecast.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
