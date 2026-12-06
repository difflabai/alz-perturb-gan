"""Evaluate frozen forecasts only against observed symptoms of intervention participants."""

import hashlib

import numpy as np
import pandas as pd
from prepare import INPUTS, ROOT, participants


def main():
    p = pd.read_csv(
        INPUTS / "predictions.csv", dtype={"key": str}, float_precision="round_trip"
    ).set_index("key")
    hashes = pd.read_csv(ROOT / "forecast_hashes.csv").set_index("method")
    if set(hashes.index) != set(p) or p.index.duplicated().any():
        raise ValueError("Forecast methods or participants do not match")
    for method, s in p.items():
        digest = hashlib.sha256(s.round(10).to_csv(header=True).encode()).hexdigest()
        if (
            digest != hashes.at[method, "sha256"]
            or len(p) != hashes.at[method, "people"]
        ):
            raise ValueError("Individual predictions differ from the frozen forecast")
    d = participants().query("arm == 1 and baseline == baseline").set_index("key")
    if set(d.index) != set(p.index):
        raise ValueError(
            "Forecast cohort differs from eligible intervention participants"
        )
    observed = d.outcome.dropna()
    rows = []
    for method, estimates in p.loc[observed.index].items():
        error = estimates - observed
        rows.append(
            {
                "method": method,
                "eligible": len(p),
                "scored": len(observed),
                "observed_mean": observed.mean(),
                "prediction_mean": estimates.mean(),
                "mae": error.abs().mean(),
                "rmse": np.sqrt((error**2).mean()),
                "bias": error.mean(),
            }
        )
    pd.DataFrame(rows).to_csv(ROOT / "scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
