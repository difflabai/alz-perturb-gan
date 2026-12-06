"""Summarize documented outcomes and sharp sample bounds for unresolved responses."""

import sys
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "clinical_decision_transfer"))
from clinical import difference


def estimates(frame, treatments, control):
    if (
        not frame.index.is_unique
        or frame.index.hasnans
        or set(frame.arm) != {*treatments, control}
    ):
        raise ValueError(
            "Expected one record per eligible participant and all randomized arms"
        )
    rows = {}
    for arm, g in frame.groupby("arm"):
        outcome = g.response.astype("boolean")
        rows[arm] = {
            "total": len(g),
            "documented": int(outcome.sum()),
            "measured_failure": int((~outcome).sum()),
            "unknown": int(outcome.isna().sum()),
        }
    contrasts = {}
    for arm in treatments:
        a, b = rows[arm], rows[control]
        e, n, c, m = a["documented"], a["total"], b["documented"], b["total"]
        # Enumerate people rather than rounding percentages at a tie.
        tipping = []
        for recovered in range(a["unknown"] + 1):
            required = next(
                (
                    x
                    for x in range(b["unknown"] + 1)
                    if (c + x) * n >= (e + recovered) * m
                ),
                None,
            )
            tipping.append(
                {
                    "additional_treated_responses": recovered,
                    "minimum_additional_control_responses_to_match": required,
                }
            )
        contrasts[arm] = {
            "missing_response_tipping_points": tipping,
            "documented_difference_and_95ci": difference(e, n, c, m),
            "two_sided_fisher_p_documented": float(
                fisher_exact([[e, n - e], [c, m - c]]).pvalue
            ),
            "sample_missingness_bounds": [
                e / n - (c + b["unknown"]) / m,
                (e + a["unknown"]) / n - c / m,
            ],
        }
    return {"arms": rows, "contrasts_vs_control": contrasts}


def threshold(values, cutoff):
    return values.astype("Float64").ge(cutoff)


def component_counts(frame):
    result = {}
    for arm, group in frame.groupby("arm"):
        result[arm] = {}
        components = {
            "benefit": group.benefit,
            "second": group.second,
            "second_among_benefit": group.loc[group.benefit.fillna(False), "second"],
        }
        for field, col in components.items():
            col = col.astype("boolean")
            result[arm][field] = {
                "yes": int(col.sum()),
                "no": int((~col).sum()),
                "unknown": int(col.isna().sum()),
            }
    return result
