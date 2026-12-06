"""Score the frozen forecasts on a new drug with a measured patient outcome."""

import numpy as np
import pandas as pd
from study import ROOT

METHODS = ["zero", "median", "anchored", "ridge", "nearest", "primary", "challenger"]


def main():
    frozen = pd.read_csv(ROOT / "frozen.csv")
    observed = pd.read_csv(ROOT / "observed.csv")
    if (
        frozen.point.duplicated().any()
        or observed.point.duplicated().any()
        or set(frozen.point) != set(observed.point)
    ):
        raise ValueError(
            "Expect exactly one observed clinical outcome per frozen contrast"
        )
    observed["benefit"] = -observed.active_minus_control
    if not np.isfinite(observed.benefit).all():
        raise ValueError("Invalid clinical endpoint")
    wide = frozen.merge(
        observed[["point", "benefit"]], on="point", validate="one_to_one"
    )
    scores = wide.melt(
        id_vars=["point", "compound", "proxy", "outside_source_range", "benefit"],
        value_vars=METHODS,
        var_name="method",
        value_name="prediction",
    )
    scores["error"] = scores.prediction - scores.benefit
    scores["absolute_error"] = scores.error.abs()
    scores["forecast_crosses_benchmark"] = scores.prediction >= 0.5
    scores["observed_crosses_benchmark"] = scores.benefit >= 0.5
    scores.to_csv(ROOT / "scored.csv", index=False, float_format="%.12g")
    summary = (
        scores.groupby(["method", "compound"])
        .absolute_error.mean()
        .groupby("method")
        .mean()
        .rename("external_drug_weighted_mae")
    )
    cv = pd.read_csv(ROOT / "source_validation.csv")
    cv = cv.melt(
        id_vars=["compound", "study", "observed"],
        value_vars=METHODS[:5],
        var_name="method",
        value_name="prediction",
    )
    cv["error"] = (cv.prediction - cv.observed).abs()
    history = (
        cv.groupby(["method", "compound"])
        .error.mean()
        .groupby("method")
        .mean()
        .rename("source_drug_held_out_mae")
    )
    pd.concat([summary, history], axis=1).reindex(METHODS).to_csv(
        ROOT / "comparison.csv", float_format="%.12g"
    )


if __name__ == "__main__":
    main()
