"""Compute randomized-arm response frequencies and sensitivity to missing outcomes."""

import json
from pathlib import Path

from cohort import CONTROL, additional_outcomes

from records import participants

ROOT = Path(__file__).resolve().parent


def arm_outcomes(frame):
    n = len(frame)
    observed = frame.margin.dropna()
    events = int(observed.ge(0).sum())
    missing = n - len(observed)
    return {
        "randomized": n,
        "measured": len(observed),
        "responded": events,
        "missing": missing,
        "rate_measured": events / len(observed),
        "rate_bounds": [events / n, (events + missing) / n],
    }


def difference(active, control):
    d = active["rate_measured"] - control["rate_measured"]
    lo, hi = active["rate_bounds"]
    clo, chi = control["rate_bounds"]
    answer = {"measured_difference": d, "missing_outcome_bounds": [lo - chi, hi - clo]}
    return answer


def main():
    data = participants()
    arms = {name: arm_outcomes(group) for name, group in data.groupby("arm")}
    effects = {
        name: difference(arm, arms[CONTROL])
        for name, arm in arms.items()
        if name != CONTROL
    }
    out = {"arms": arms, "effects": effects, "additional": additional_outcomes(data)}
    (ROOT / "outcomes.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
