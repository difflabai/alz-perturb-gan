"""Freeze historical forecasts before adding the later randomized comparison."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "forecast_support"))
from forecast import predict_queries


def main():
    anchor = json.loads((ROOT / "anchor.json").read_text())
    if anchor["scale"] == "inverse risk ratio":
        loss = -np.log(anchor["estimate"])
        se = np.log(anchor["upper"] / anchor["lower"]) / (2 * norm.isf(0.025))
    else:
        loss = anchor["estimate"]
        if "se" in anchor:
            se = anchor["se"]
        else:
            se = abs(loss) / norm.isf(anchor["p_two_sided"] / 2)
    if not np.isfinite(loss) or not np.isfinite(se) or se <= 0:
        raise ValueError("Invalid historical loss or standard error")
    queries = pd.DataFrame(
        [dict(key=anchor["study"], x=loss / se, unit=se, panel="withdrawal")]
    )
    forecasts = predict_queries(queries)
    estimates = forecasts.loc[forecasts.panel.eq("withdrawal")].copy()
    estimates["center"] = estimates.audit_prediction * se
    estimates["guarded_center"] = estimates.returned_prediction * se
    estimates[
        [
            "method",
            "x",
            "unit",
            "train_min",
            "train_max",
            "eligible",
            "center",
            "guarded_center",
        ]
    ].to_csv(ROOT / "forecasts.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
