"""Freeze four program forecasts using earlier trials and disjoint clinical calibration drugs."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "forecast_support"))
from forecast import predict_queries


def input_effect(row):
    if "ratio" in row:
        lo, hi = row["ci"]
        return -np.log(row["ratio"]), np.log(hi / lo) / 3.92
    if "benefit" in row:
        lo, hi = row["ci"]
        return row["benefit"], (hi - lo) / 3.92
    if "means" in row:
        a, c = row["means"]
        return row["direction"] * (a["mean"] - c["mean"]), np.sqrt(
            a["sd"] ** 2 / a["n"] + c["sd"] ** 2 / c["n"]
        )
    a, n, c, m = row["events"]
    p, q = a / n, c / m
    return 100 * row["direction"] * (p - q), 100 * np.sqrt(
        p * (1 - p) / n + q * (1 - q) / m
    )


def fit_weight(baseline, alternative, observed):
    delta = alternative - baseline
    length = delta @ delta
    if length == 0:
        return 0.0
    return np.clip(delta @ (observed - baseline) / length, 0, 1)


def main():
    design = json.loads((ROOT / "index.json").read_text())
    queries = []
    for row in design["programs"]:
        effect, se = input_effect(row)
        queries.append(dict(key=row["key"], x=effect / se, unit=se, panel="evaluation"))
    raw = predict_queries(pd.DataFrame(queries))
    frame = raw[raw.panel.isin(["holdout", "evaluation"])]
    table = frame.pivot(index=["panel", "key", "unit", "eligible"],
                        columns="method", values="audit_prediction").reset_index()
    table["guarded"] = table.primary.where(table.eligible, table.same)
    labels = pd.read_csv(ROOT.parent / "trial_replication/confirmations.csv")
    labels["precision"] = 1 / labels.se ** 2
    labels["weighted"] = labels.effect * labels.precision
    pooled = labels.groupby("drug")[["weighted", "precision"]].sum()
    calibration = table[table.panel.eq("holdout")].set_index("key").drop(
        index=design["exclude_calibration"]
    )
    calibration["observed"] = (pooled.weighted / pooled.precision) / calibration.unit
    if calibration.observed.isna().any():
        raise ValueError("Each calibration drug needs an independent confirmation")
    candidates = {"tuned_shrinkage": "zero", "tuned_model": "guarded"}
    weights = []
    test = table[table.panel.eq("evaluation")].set_index("key").copy()
    for omitted in ["none", *calibration.index]:
        rows = calibration.drop(index=omitted) if omitted != "none" else calibration
        for method, alternative in candidates.items():
            weight = fit_weight(rows.same, rows[alternative], rows.observed)
            weights.append(dict(omitted=omitted, method=method, drugs=len(rows), weight=weight))
            if omitted == "none":
                test[method] = test.same + weight * (test[alternative] - test.same)
    calibration.to_csv(ROOT / "calibration.csv", float_format="%.15g")
    pd.DataFrame(weights).to_csv(ROOT / "weights.csv", index=False, float_format="%.15g")
    estimates = test.drop(columns="panel").reset_index().melt(
        id_vars=["key", "eligible", "unit"], var_name="method", value_name="standardized"
    )
    estimates["native"] = estimates.standardized * estimates.unit
    estimates.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
