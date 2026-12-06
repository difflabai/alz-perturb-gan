"""Compare ETNA3 recorded placements and the published missing-as-failure analysis."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from research.absolute_benefit.score import risk_difference


def run():
    rows = pd.read_csv(ROOT / "placement.csv").set_index("arm", verify_integrity=True)
    active = rows.loc["individual_rehabilitation"]
    control = rows.loc["usual_care"]
    if not (
        (rows.recorded_placement <= rows.missing_as_failure)
        & (rows.missing_as_failure <= rows.randomized)
    ).all():
        raise ValueError("Inconsistent placement counts")
    comparisons = [
        ("recorded", active.recorded_placement, control.recorded_placement),
        ("missing_as_failure", active.missing_as_failure, control.missing_as_failure),
        (
            "all_additional_in_usual_care",
            active.recorded_placement,
            control.missing_as_failure,
        ),
        (
            "all_additional_in_rehabilitation",
            active.missing_as_failure,
            control.recorded_placement,
        ),
    ]
    out = []
    for scenario, a, c in comparisons:
        lo, rd, hi = risk_difference(a, active.randomized, c, control.randomized)
        out.append(
            {
                "scenario": scenario,
                "rehabilitation_placements": a,
                "usual_care_placements": c,
                "difference_per_100": 100 * rd,
                "lower95": 100 * lo,
                "upper95": 100 * hi,
            }
        )
    pd.DataFrame(out).to_csv(
        ROOT / "placement_results.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    run()
