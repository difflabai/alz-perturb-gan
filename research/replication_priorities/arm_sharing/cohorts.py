"""Use the published stage and global-improvement comparisons."""

from pathlib import Path

from calibrate import read

ROOT = Path(__file__).resolve().parent.parent


def shared_rows(outcome):
    if outcome == "stage":
        return read(ROOT / "daily_function/draws_stage.csv")
    if outcome == "global_improvement":
        return read(ROOT / "setting_evidence/draws.csv")
    raise KeyError(outcome)


def targets(outcome):
    if outcome == "stage":
        (row,) = [
            r
            for r in read(ROOT / "daily_function/observed.csv")
            if r["outcome"] == outcome and r["role"] == "evaluation"
        ]
        label = "TRAILBLAZER-ALZ 2 mild dementia"
    elif outcome == "global_improvement":
        (row,) = [
            r
            for r in read(ROOT / "setting_evidence/observed.csv")
            if r["outcome"] == "Global improvement"
        ]
        label = "Phase IV DLB"
    else:
        raise KeyError(outcome)
    yield (
        label,
        [int(row[a + "_events"]) / int(row[a + "_n"]) for a in ("active", "placebo")],
    )
