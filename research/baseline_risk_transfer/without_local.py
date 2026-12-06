"""Repeat the forecasts when the destination comparator count is unavailable."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from forecast import ROOT, count_pmf, probabilities, source_draws


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    # Substitute the earlier control for the unavailable local comparator before
    # any sampling, preserving the association with the estimated source effect.
    plan["target_control"] = plan["source_control"]
    forecasts, placeholder, _ = probabilities(plan)
    (active, control, _), _ = source_draws(plan)
    distributions = {}
    for method, p in forecasts.items():
        if method in {"source_risk", "risk_ratio", "risk_difference"}:
            risk = active
        else:
            risk = expit(logit(control) + logit(p) - logit(placeholder))
        distributions[method] = count_pmf(plan["target_treated_n"], risk)
    counts = pd.DataFrame(distributions).rename_axis("treated_events")
    counts.to_csv(ROOT / "source_only_counts.csv", float_format="%.12g")


if __name__ == "__main__":
    main()
