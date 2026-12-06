"""Calculate additional clinical endpoints from their reported trial data."""

import json
import sys

from forecast import ROOT, design, read

sys.path.insert(0, str(ROOT.parent / "local_risk"))
from calibrate import observed_effect


def direct():
    _, arms, _ = design()
    groups = {}
    for row in read("clinical_counts.csv"):
        groups.setdefault(row["outcome"], {})[row["arm"]] = (
            int(row["events"]),
            int(row["total"]),
        )
    return {
        key: observed_effect(*values[arms[0]], *values[arms[1]])
        for key, values in groups.items()
    }


def save(result):
    (ROOT / "clinical.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def main():
    _, arms, source = design()
    outcomes = {
        (r["setting"], r["arm"]): int(r["events"]) for r in read("evaluation.csv")
    }
    intervals = {}
    for arm in arms:
        early, n = source[arm]
        middle = outcomes["week52", arm]
        final = outcomes["week76", arm]
        intervals[arm] = dict(
            before_week24=early,
            weeks24_to52=middle - early,
            weeks52_to76=final - middle,
            fraction_by_week24=early / final,
            denominator_without_recorded_event_at_week52=n - middle,
        )
    save(dict(clinical_differences=direct(), first_recorded_events=intervals))


if __name__ == "__main__":
    main()
