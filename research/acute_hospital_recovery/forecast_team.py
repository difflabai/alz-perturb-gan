"""Freeze opposite-ward transfer forecasts at the 90-day cognitive reassessment."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fit_team import SPEC_FILE, archive
from team_data import ARMS, FEATURES, HERE, eligible, load, table

sys.path.append(str(HERE.parent / "paro_followup"))
from forecast_paro import weights_at_cutoff

PRIMARY = "primary_3000"
SIMPLE = [
    "lottery",
    "admission_transfer",
    "last_mmse",
    "gain",
    "nearest10",
    "logistic_admission",
    "logistic_full",
]


def neighbors(features, assisted, targets, count):
    """Estimate assistance rates, sharing weight across equally close observations."""
    return np.array(
        [
            weights_at_cutoff(-np.square(features - row).sum(axis=1), count)
            @ assisted
            / count
            for row in targets
        ]
    )


def generated(a, draw, x):
    q = (x - a["mean"][:-1]) / a["sd"][:-1]
    transfer = draw[:, -1].astype(float) * a["sd"][-1] + a["mean"][-1]
    return neighbors(draw[:, :-1], transfer < 2.5, q, 128)


def forecasts(cache, write):
    cohort = load(cache)
    spec = json.loads(SPEC_FILE.read_bytes())
    rows = []
    for source, target in zip(ARMS, reversed(ARMS), strict=True):
        development = eligible(cohort, source).dropna(subset=["po_trans_b"])
        held = eligible(cohort, target)[FEATURES]
        assert development.index.intersection(held.index).empty
        x = development[FEATURES].to_numpy(float)
        raw = held.to_numpy(float)
        mean, sd = x.mean(axis=0), x.std(axis=0)
        train, test = (x - mean) / sd, (raw - mean) / sd
        y = development.po_trans_b.to_numpy() < 3
        scores = {
            "lottery": np.zeros(len(held)),
            "admission_transfer": -raw[:, 1],
            "last_mmse": -(raw[:, 2] + raw[:, 3]),
            "gain": -raw[:, 3],
            "nearest10": neighbors(train, y, test, 10),
        }
        for key, count in [("logistic_admission", 3), ("logistic_full", 4)]:
            scores[key] = (
                LogisticRegression()
                .fit(train[:, :count], y)
                .predict_proba(test[:, :count])[:, 1]
            )
        for variant in spec["variants"]:
            steps = {n: [] for n in [750, 1500, 3000]}
            for seed in spec["seeds"]:
                with np.load(archive(source, variant, seed)) as a:
                    np.testing.assert_array_equal(
                        a["development_ids"], development.index
                    )
                    for step, preds in steps.items():
                        preds.append(generated(a, a[f"draws_{step}"], raw))
            for step, preds in steps.items():
                scores[f"{variant}_{step}"] = np.mean(preds, axis=0)
        for method, score in scores.items():
            weight = weights_at_cutoff(score, len(held) // 2)
            rows.append(
                pd.DataFrame(
                    {
                        "study_number": held.index,
                        "ward": target,
                        "method": method,
                        "score": score,
                        "priority": weight,
                    }
                )
            )
    table(pd.concat(rows), "forecasts.csv", write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    forecasts(args.cache, args.write)
