"""Restore observed linkage and compare joint-count distributions."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    rows = []
    for train in (0, 1):
        test = 1 - train
        table = pd.read_csv(ROOT.parent / "paired_response" / f"development{test}.csv")
        actual = (
            table[table["first"].eq("yes") & table.second.eq("yes")]
            .set_index("arm")
            .people
        )
        frozen = pd.read_csv(ROOT / f"forecast{train}.csv")
        for (arm, method), group in frozen.groupby(["arm", "method"]):
            observed = actual.loc[arm]
            p = group.loc[group.both.eq(observed), "probability"].item()
            if not np.isclose(group.probability.sum(), 1):
                raise ValueError("Invalid conditional probabilities")
            n = group.total.unique().item()
            expected = group.both.dot(group.probability)
            rows.append(
                {
                    "test_half": test,
                    "arm": arm,
                    "method": method,
                    "people": n,
                    "feasible_min": group.both.min(),
                    "feasible_max": group.both.max(),
                    "observed_both": observed,
                    "expected_both": expected,
                    "negative_log_score": -math.log(p),
                    "absolute_proportion_error": abs(expected - observed) / n,
                }
            )
    frame = pd.DataFrame(rows)
    metrics = ["negative_log_score", "absolute_proportion_error"]
    mean = frame.groupby(["test_half", "method"])[metrics].mean()
    decision = {}
    for variant in ["primary", "challenger"]:
        by_half = []
        for half in (0, 1):
            scores = mean.loc[half]
            by_half.append(
                bool(
                    (
                        scores.loc[variant]
                        < scores.loc[["uniform", "empirical", "independence"]].min()
                    ).all()
                )
            )
        decision[variant] = {"beats_all_by_test_half": by_half, "advance": all(by_half)}
    frame.to_csv(ROOT / "scores.csv", index=False, float_format="%.12f")
    mean.to_csv(ROOT / "comparison.csv", float_format="%.12f")
    (ROOT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")


if __name__ == "__main__":
    main()
