"""Definitions shared by outcome-blind probability forecasts and evaluation."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "functional_transport"
DESIGN = json.loads((ROOT / "design.json").read_text())
TRIAL = json.loads((PREVIOUS / "design.json").read_text())


def adverse(earlier, change, rule=None, threshold=None):
    rule = rule or DESIGN["rule"]
    cutoff = DESIGN["threshold"] if threshold is None else threshold
    # Round differences below the source instruments' precision to preserve ties.
    if rule == "loss_points":
        return np.round(change + cutoff, 9) <= 0
    if rule == "distance_gain":
        return np.round(change - cutoff, 9) < 0
    if rule == "time_reduction_percent":
        return np.round(change + earlier * cutoff / 100, 9) >= 0
    if rule == "time_reduction_seconds":
        return np.round(change + cutoff, 9) >= 0
    raise ValueError(rule)


def write(frame, name):
    frame.to_csv(ROOT / name, index=False, float_format="%.10f")


def crosstab(frame, field):
    """Keep unknown primary and secondary statuses in the denominator."""
    import pandas as pd

    rows = []
    for (arm, primary), g in frame.groupby(["arm", "event"], dropna=False):
        values = g[field].dropna()
        rows.append(
            {
                "arm": arm,
                "primary": "unknown"
                if pd.isna(primary)
                else "adverse"
                if primary
                else "favorable",
                "endpoint": field,
                "people": len(g),
                "known": len(values),
                "yes": int(values.sum()),
                "unknown": len(g) - len(values),
            }
        )
    return rows
