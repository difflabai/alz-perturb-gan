"""Holthoff home exercise trial, week-12 assessment and week-24 daily function."""

import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "participant_outcomes"))
from data import participants

CONTROL = "usual care"


def cohort():
    d = participants()
    return pd.DataFrame(
        dict(
            arm=d.arm.map({0: CONTROL, 1: "home exercise"}),
            baseline=d.baseline_adl,
            current=d.outcome,
            target=d.baseline_adl - 0.5,
            final=d.later_adl,
        )
    )


def extra_endpoints(d, late):
    early = (d.current >= d.target).where(d.current.notna() & d.target.notna())
    return {"both_visits_preserved": early.astype("boolean") & late.astype("boolean")}
