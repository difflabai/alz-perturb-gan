"""Compare the transport forecasts with the later randomized functional contrast."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.confirmation_drift.score import crps


def run(*, study=ROOT):
    design = json.loads((study / "design.json").read_text())
    index = pd.read_csv(study / "index.csv").iloc[0]
    precision = pd.read_csv(study / "precision.csv").iloc[0]
    observed = pd.read_csv(study / "target.csv").iloc[0]
    if observed.trial != design["target"] or not np.isclose(
        observed.upper - observed.lower, precision.ci_width
    ):
        raise ValueError(
            "The reserved contrast must match the planned trial and precision"
        )
    if not observed.lower < observed.estimate < observed.upper:
        raise ValueError("Invalid target interval")
    out = pd.read_csv(study / "forecasts.csv").set_index("quantile")
    scores = []
    for name, distribution in out.items():
        draws = distribution.to_numpy()
        low, median, high = np.interp([0.1, 0.5, 0.9], out.index, draws)
        scores.append(
            {
                "method": name,
                "predicted": median,
                "lo80": low,
                "hi80": high,
                "crps": crps(draws, observed.estimate),
                "absolute_error": abs(median - observed.estimate),
                "covers": low <= observed.estimate <= high,
            }
        )
    table = pd.DataFrame(scores).set_index("method")
    simple = table.drop(index=["primary", "challenger"])
    passage = bool(
        (
            table.loc["primary", ["crps", "absolute_error"]]
            < simple[["crps", "absolute_error"]].min()
        ).all()
    )
    # Independent trials. Original interval widths may be rounded.
    halfwidth = np.hypot(index.upper - index.lower, observed.upper - observed.lower) / 2
    difference = observed.estimate - index.estimate
    table.to_csv(study / "scores.csv", float_format="%.12g")
    summary = {
        "index_benefit": index.estimate,
        "observed_benefit": observed.estimate,
        "change_in_contrast": difference,
        "change_lo95": difference - halfwidth,
        "change_hi95": difference + halfwidth,
        "standardized_discrepancy": difference / (halfwidth / norm.ppf(0.975)),
        "primary_passes_external_case": passage,
    }
    pd.DataFrame([summary]).to_csv(
        study / "results.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    run()
