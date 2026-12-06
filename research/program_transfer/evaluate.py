"""Score forecasts without fitting on the four subsequent randomized outcomes."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "absolute_benefit"))
from score import risk_difference

COMPARATORS = ["same", "tuned_shrinkage", "empirical"]


def observed(row):
    if "ratio" in row:
        return -np.log([row["ci"][1], row["ratio"], row["ci"][0]])
    if "benefit" in row:
        return [row["ci"][0], row["benefit"], row["ci"][1]]
    interval = np.sort(100 * row["direction"] * risk_difference(*row["events"]))
    if "reported_ci" in row:
        interval[[0, 2]] = row["reported_ci"]
    return interval


def main():
    later = json.loads((ROOT / "later.json").read_text())
    outcomes = []
    for row in later:
        low, effect, high = observed(row)
        outcomes.append(dict(key=row["key"], study=row["study"], units=row["units"],
                             lower95=low, observed=effect, upper95=high))
    results = pd.DataFrame(outcomes)
    forecasts = pd.read_csv(ROOT / "forecasts.csv", float_precision="round_trip")
    if results.key.duplicated().any() or set(results.key) != set(forecasts.key):
        raise ValueError("Each frozen program needs exactly one later trial")
    paired = forecasts.merge(results, on="key", validate="many_to_one")
    paired["error"] = (paired.native - paired.observed) / paired.unit
    paired.to_csv(ROOT / "errors.csv", index=False, float_format="%.12g")

    metrics = []
    decisions = []
    for omitted in ["none", *results.key]:
        subset = paired[paired.key.ne(omitted)]
        rows = []
        for method, group in subset.groupby("method"):
            err = group.error.to_numpy()
            rows.append(dict(omitted=omitted, programs=len(err), method=method,
                             mae=np.abs(err).mean(), rmse=np.sqrt(np.mean(err ** 2))))
        metrics.extend(rows)
        scores = pd.DataFrame(rows).set_index("method")[["mae", "rmse"]]
        wins = scores.loc[COMPARATORS].gt(scores.loc["tuned_model"]).all().all()
        decisions.append(dict(omitted=omitted, beats_comparators=bool(wins)))
    pd.DataFrame(metrics).to_csv(ROOT / "scores.csv", index=False, float_format="%.12g")
    gate = dict(use_model=all(r["beats_comparators"] for r in decisions),
                comparators=COMPARATORS, subsets=decisions)
    (ROOT / "decision.json").write_text(json.dumps(gate, indent=2) + "\n")

    differences = []
    for key, group in paired.groupby("key"):
        frame = group.set_index("method")
        model = frame.loc["tuned_model"]
        truth = model[["lower95", "observed", "upper95"]].to_numpy(dtype=float) / model.unit
        for comparator in COMPARATORS:
            baseline = frame.loc[comparator, "standardized"]
            delta = (model.standardized - baseline) * (model.standardized + baseline - 2 * truth)
            differences.append(dict(key=key, comparator=comparator, lower95=delta.min(),
                                    delta_squared_error=delta[1], upper95=delta.max()))
    pd.DataFrame(differences).to_csv(ROOT / "paired.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
