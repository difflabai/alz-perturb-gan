"""Transfer frozen index-trial rules to a related three-arm study."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def rates(name):
    d = pd.read_csv(ROOT / name).set_index("arm")
    if (
        not d.index.is_unique
        or not (d.divisor > 0).all()
        or not d.reported_value.between(0, d.divisor).all()
    ):
        raise ValueError("Invalid reported rates")
    return d.reported_value / d.divisor


def freeze():
    external = rates("external_anchors.csv")
    if set(external.index) != {"comparator", "higher"}:
        raise ValueError("Expected only external anchors")
    c, h = external[["comparator", "higher"]]
    design = json.loads((ROOT / "design.json").read_text())
    dose = design["external_lower_dose"] / design["external_higher_dose"]
    source = pd.read_csv(ROOT / "rates.csv").set_index(["arm", "source"]).rate
    observed = json.loads((ROOT / "retention.json").read_text())[
        "fraction_point_estimate"
    ]
    predictions = [
        ("external comparator", c),
        ("external higher-dose plateau", h),
        ("external linear dose", c + dose * (h - c)),
    ]
    if observed is not None:
        predictions.append(("index observed fraction", c + observed * (h - c)))
    index = pd.read_csv(ROOT / "frozen.csv")
    # The comparator-only index rule duplicates the external comparator forecast.
    for row in index.loc[index.assumption != "comparator"].itertuples():
        predictions.append(
            (
                row.source + " " + row.assumption + " index increment",
                c + row.prediction - source["comparator", "observed"],
            )
        )
    results = pd.DataFrame(predictions, columns=["method", "unbounded"])
    results["forecast"] = results.unbounded.clip(0, 1)
    results.to_csv(ROOT / "external_frozen.csv", index=False, float_format="%.15g")


def score():
    external = rates("external_lower.csv")
    if list(external.index) != ["lower"]:
        raise ValueError("Expected a single external lower arm")
    forecasts = pd.read_csv(ROOT / "external_frozen.csv")
    forecasts["observed"] = external["lower"]
    forecasts["absolute_error_pp"] = 100 * np.abs(
        forecasts.forecast - external["lower"]
    )
    forecasts.to_csv(ROOT / "external_scores.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["freeze", "score"])
    if parser.parse_args().task == "freeze":
        freeze()
    else:
        score()
