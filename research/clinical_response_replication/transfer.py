"""Apply frozen source effects to a second cohort, then restore its active outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, xlogy

ROOT = Path(__file__).resolve().parent
REFERENCES = [
    "empirical_odds",
    "empirical_risk_ratio",
    "empirical_difference",
    "source_active",
    "no_effect",
]


def predict(source):
    target = 1 - source
    table = pd.read_csv(ROOT / f"train{target}-comparator.csv")
    events = table.loc[table.second.eq("yes"), "people"].sum()
    analyzed = table.loc[table["first"].eq("yes"), "people"].sum()
    if analyzed == 0:
        raise ValueError("Target comparator has no endpoint denominator")
    control = events / analyzed
    rates = pd.read_csv(ROOT / f"rates{source}.csv").pivot(
        index="method", columns="arm", values="rate"
    )
    active, comparator = rates.loc["empirical", ["active", "comparator"]]
    forecasts = {
        "empirical_risk_ratio": control * active / comparator,
        "empirical_difference": control + active - comparator,
        "source_active": active,
        "no_effect": control,
    }
    for method, g in rates.iterrows():
        name = "empirical_odds" if method == "empirical" else method
        forecasts[name] = expit(logit(control) + logit(g.active) - logit(g.comparator))
    rows = [
        {
            "source": source,
            "target": target,
            "method": method,
            "target_control": control,
            "target_active_prediction": np.clip(value, 0, 1),
        }
        for method, value in forecasts.items()
    ]
    pd.DataFrame(rows).to_csv(
        ROOT / f"predictions{target}.csv", index=False, float_format="%.16g"
    )


def score():
    scores = []
    for target in (0, 1):
        active = (
            pd.read_csv(ROOT / f"cohort{target}.csv").set_index("arm").loc["active"]
        )
        observed = active.events / active.analyzed
        pred = pd.read_csv(ROOT / f"predictions{target}.csv")
        for row in pred.itertuples(index=False):
            p = row.target_active_prediction
            bounded = np.clip(p, 1e-12, 1 - 1e-12)
            scores.append(
                {
                    "target": target,
                    "method": row.method,
                    "predicted": p,
                    "observed": observed,
                    "error_pp": 100 * abs(p - observed),
                    "log_loss": -xlogy(observed, bounded)
                    - xlogy(1 - observed, 1 - bounded),
                }
            )
    result = pd.DataFrame(scores)
    result.to_csv(ROOT / "scores.csv", index=False, float_format="%.12f")
    decisions = {}
    for method in ["primary", "challenger"]:
        passed = []
        for _, group in result.groupby("target", sort=True):
            metrics = group.set_index("method")[["error_pp", "log_loss"]]
            passed.append(
                bool((metrics.loc[method] < metrics.loc[REFERENCES].min()).all())
            )
        decisions[method] = {"beats_all_by_target": passed, "advance": all(passed)}
    (ROOT / "decision.json").write_text(json.dumps(decisions, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="stage", required=True)
    modes.add_parser("predict").add_argument("source", type=int, choices=(0, 1))
    modes.add_parser("score")
    args = parser.parse_args()
    if args.stage == "predict":
        predict(args.source)
    else:
        score()
