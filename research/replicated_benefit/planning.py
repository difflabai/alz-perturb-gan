"""Use only the earlier trial's precision to forecast a confirmation result."""

import argparse

import pandas as pd
from forecast import ROOT, distributions, exceedance, load_design, thresholds


def freeze():
    anchors = load_design()
    rows = []
    for drug, anchor in anchors.iterrows():
        distributions_by_method = distributions(drug, anchors)
        for method, (support, weights, sd) in distributions_by_method.items():
            for multiplier in (0.5, 1.0, 2.0):
                for margin, target in thresholds().items():
                    se = multiplier * anchor.se
                    rows.append(
                        {
                            "drug": drug,
                            "method": method,
                            "se_multiplier": multiplier,
                            "planned_se": se,
                            "margin": margin,
                            "probability": exceedance(
                                support, weights, sd, se, 0, target
                            ),
                        }
                    )
    pd.DataFrame(rows).to_csv(
        ROOT / "planning_curves.csv", index=False, float_format="%.15g"
    )


def score():
    import numpy as np

    forecasts = pd.read_csv(ROOT / "planning_curves.csv").query(
        "se_multiplier==1 and margin==0"
    )
    realized = pd.read_csv(ROOT / "validation.csv").query(
        "margin==0 and heterogeneity_in_anchor_se==0"
    )
    match = realized.merge(
        forecasts[["drug", "method", "probability"]],
        on=["drug", "method"],
        validate="many_to_one",
        suffixes=("_achieved", "_planned"),
    )
    p = match.probability_planned
    y = match.normal_success
    match["planned_brier"] = (p - y) ** 2
    match["planned_log_loss"] = -np.log(
        np.maximum(np.where(y, p, 1 - p), np.finfo(float).tiny)
    )
    loss = ["planned_brier", "brier", "planned_log_loss", "log_loss"]
    by_drug = match.groupby(["panel", "method", "drug"])[loss].mean()
    by_drug.groupby(["panel", "method"]).mean().to_csv(
        ROOT / "planning_scores.csv", float_format="%.15g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    {"freeze": freeze, "score": score}[parser.parse_args().action]()
