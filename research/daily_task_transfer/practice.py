"""Compare observed changes during treatment with paired assessments at home."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from cohort import irish, source, table
from scipy.stats import t

# Each literal pair is a baseline and follow-up header in the verified original.
PAIRS = {
    "daily function": ("ADCS-ADL Baseline Score", "ADCS-ADL Follow-up Score"),
    "communication deficit": ("HCS Baseline Score", "HCS Follow-Up Score"),
    "participant quality of life": (
        "QOL-AD Baseline Score (Participant rating)",
        "QOL-AD Follow-up Score (Participant rating)",
    ),
    "caregiver-rated quality of life": (
        "QOL-AD Baseline Score (Caregiver rating)",
        "QOL-AD Follow-up score (Caregiver rating)",
    ),
    "symptom severity": (
        "NPI-Q Severity Score Baseline",
        "NPI-Q Severity Score Follow-up",
    ),
    "caregiver distress": (
        "NPI-Q Caregiver Distress Score Baseline",
        "NPI-Q Caregiver Distress Follow-up Score",
    ),
    "RBANS cognition": ("RBANS Total Score Baseline", "RBANS Total Score Follow-up"),
    "delayed memory": (
        "RBANS Delayed Memory Score Baseline",
        "RBANS Delayed Mmeory Score Follow-up",
    ),
}
SCALES = {
    "task": "Task Behaviour Score",
    "general": "General Behaviour",
    "total": "Total Score",
}


def summaries(x):
    v = x.dropna()
    margin = t.ppf(0.975, len(v) - 1) * v.sem() if len(v) > 1 else np.nan
    return {
        "measured": len(v),
        "mean": v.mean(),
        "low95": v.mean() - margin,
        "high95": v.mean() + margin,
        "median": v.median(),
        "minimum": v.min(),
        "maximum": v.max(),
        "up": v.gt(0).sum(),
        "unchanged": v.eq(0).sum(),
        "down": v.lt(0).sum(),
    }


def changes(cache):
    d = pd.read_excel(source(cache), na_values=["Missing"]).set_index("Participant ID")
    group = irish(cache).set_index("id").program
    delta = pd.DataFrame(
        {key: d[late] - d[early] for key, (early, late) in PAIRS.items()}
    )
    sessions = {}
    for key, label in SCALES.items():
        scores = d[[f"OTTOS {label} Session {i}" for i in range(1, 8)]].copy()
        scores.columns = range(1, 8)
        assert scores.loc[~group].isna().all().all()
        sessions[key] = scores
        for n in (1, 2):
            changes_by_window = []
            for cols in ([1, 2], [6, 7]):
                w = scores[cols]
                changes_by_window.append(w.mean(axis=1).where(w.count(axis=1) >= n))
            delta[f"{key}_{n}"] = changes_by_window[1] - changes_by_window[0]
    pd.testing.assert_frame_equal(
        sessions["task"] + sessions["general"], sessions["total"]
    )
    return group, delta, sessions


def practice(cache, write):
    group, delta, sessions = changes(cache)
    records, cross = [], []
    for arm, part in [("program", delta[group]), ("usual care", delta[~group])]:
        for label in part:
            if arm == "usual care" and label not in PAIRS:
                continue
            records.append(
                dict(
                    arm=arm, outcome=label, enrolled=len(part), **summaries(part[label])
                )
            )
    for label in [x for x in delta if x not in PAIRS] + [
        "RBANS cognition",
        "delayed memory",
        "caregiver distress",
    ]:
        both = delta.loc[group, [label, "daily function"]].dropna()
        favorable = (
            both[label].lt(0) if label == "caregiver distress" else both[label].gt(0)
        )
        home = both["daily function"]
        cross.append(
            {
                "measure": label,
                "assessed_both": len(both),
                "favorable": favorable.sum(),
                "favorable_home_gain": (favorable & home.gt(0)).sum(),
                "favorable_home_unchanged": (favorable & home.eq(0)).sum(),
                "favorable_home_any_loss": (favorable & home.lt(0)).sum(),
                "favorable_home_loss_ge3": (favorable & home.le(-3)).sum(),
                "other_home_loss_ge3": (~favorable & home.le(-3)).sum(),
            }
        )
    attendance = [
        {
            "session": i,
            "measured": sessions["total"][i].count(),
            "assigned": group.sum(),
        }
        for i in range(1, 8)
    ]
    for name, rows in [
        ("paired_changes", records),
        ("cross_domain", cross),
        ("attendance", attendance),
    ]:
        table(name + ".csv", pd.DataFrame(rows), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    practice(a.cache, a.write)
