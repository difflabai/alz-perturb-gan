import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "participant_outcomes"))
from data import participants


def pairs():
    df = participants()
    return df.loc[df.arm.eq(0), ["key", "baseline_adl", "outcome"]].rename(
        columns={"baseline_adl": "before", "outcome": "after"}
    )
