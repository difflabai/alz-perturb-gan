"""Load the fixed participant rankings that preceded this endpoint extension."""

import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
ACTIVITY = ROOT.parent / "activity_outcomes"
sys.path.insert(0, str(ACTIVITY))
from records import participants

__all__ = ["ROOT", "overlap", "participants", "validation", "write"]


def validation(people, digest):
    path = ACTIVITY / "forecasts.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Expected the original priority assignments")
    observed = people.loc[people.fold == 1].set_index("key", verify_integrity=True)
    forecasts = pd.read_csv(path)
    expected = {"prevalence", "kernel", "primary", "challenger", "logistic"}
    if set(forecasts.method) != expected or forecasts.priority.dtype != bool:
        raise ValueError("Unexpected forecast methods or priority flags")
    for method, group in forecasts.groupby("method", sort=False):
        ranked = group.set_index("key", verify_integrity=True)
        if (
            set(ranked.index) != set(observed.index)
            or ranked.priority.sum() != (len(ranked) + 2) // 3
        ):
            raise ValueError("Inconsistent validation membership or capacity")
        yield method, observed.join(ranked[["priority"]], validate="one_to_one")


def write(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def overlap(people, digest):
    """Compare the two priority lists among the same people, by assigned arm."""
    methods = dict(validation(people, digest))
    paired = (
        methods["primary"]
        .rename(columns={"priority": "gan"})
        .join(methods["logistic"].priority.rename("logistic"), validate="one_to_one")
    )
    rows = []
    for arm, group in paired.groupby("arm"):
        for gan, logistic in [
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        ]:
            subset = group[group.gan.eq(gan) & group.logistic.eq(logistic)]
            rows.append(
                {
                    "arm": arm,
                    "gan": gan,
                    "logistic": logistic,
                    "people": len(subset),
                    "observed_events": int(subset.event.sum()),
                }
            )
    write("priority_overlap", rows)
