"""Forecast and score an independent trial's symptom contrast in its original units."""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.home_program import evaluate, freeze

Z = NormalDist().inv_cdf(0.975)


def prepare_index():
    spec = json.loads((ROOT / "design.json").read_text())
    studies = pd.read_csv(ROOT / "source_trials.csv")
    if studies.empty or studies.trial.duplicated().any():
        raise ValueError("Expected distinct source trials")
    if not (
        (studies.lower < studies.estimate) & (studies.estimate < studies.upper)
    ).all():
        raise ValueError("Invalid source interval")
    if len(studies) == 1:
        estimate, lower, upper = studies.loc[0, ["estimate", "lower", "upper"]]
    else:
        se = (studies.upper - studies.lower) / (2 * Z)
        weight = 1 / se**2
        estimate = np.average(studies.estimate, weights=weight)
        half = Z / math.sqrt(sum(weight))
        lower, upper = estimate - half, estimate + half
    pd.DataFrame(
        [{"trial": spec["index"], "estimate": estimate, "lower": lower, "upper": upper}]
    ).to_csv(ROOT / "index.csv", index=False, float_format="%.15g")


def score_threshold():
    design = json.loads((ROOT / "design.json").read_text())
    target = pd.read_csv(ROOT / "target.csv").iloc[0]
    cutoff = design["importance_threshold"]
    forecasts = pd.read_csv(ROOT / "forecasts.csv").set_index("quantile")
    rows = []
    for method, distribution in forecasts.items():
        for threshold in (0.0, cutoff):
            probability = (distribution >= threshold).mean()
            crossing = int(target.estimate >= threshold)
            rows.append(
                {
                    "method": method,
                    "threshold": threshold,
                    "forecast_fraction": probability,
                    "observed_estimate_crossed": crossing,
                    "brier": (probability - crossing) ** 2,
                    "observation_lower95": target.lower,
                    "observation_upper95": target.upper,
                }
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "thresholds.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "score"])
    if parser.parse_args().stage == "freeze":
        prepare_index()
        freeze.run(study=ROOT)
    else:
        evaluate.run(study=ROOT)
        score_threshold()
