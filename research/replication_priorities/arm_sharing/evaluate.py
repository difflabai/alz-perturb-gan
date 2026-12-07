"""Compare shared weights, independent weights and empirical arm-risk forecasts."""

import argparse
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, shifted_risks, table
from cohorts import shared_rows, targets

ARMS = ("active", "placebo")
SETTINGS = ("primary", "challenger")
SEEDS = (22, 251)


def average_draws(rows):
    keys = [(r["setting"], int(r["seed"]), r["arm"]) for r in rows]
    expected = {
        (setting, seed, arm) for setting in SETTINGS for seed in SEEDS for arm in ARMS
    }
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing or duplicate member forecasts")
    estimates = {}
    for setting in SETTINGS:
        for scale in ("positive_draw", "continuous"):
            pair = [
                mean(
                    float(r[scale])
                    for r in rows
                    if r["setting"] == setting and r["arm"] == arm
                )
                for arm in ARMS
            ]
            if not all(0 <= value <= 1 for value in pair):
                raise ValueError("Invalid predicted probability")
            estimates[setting + " " + scale] = pair
    return estimates


def estimates(source):
    outcome = source["outcome"]
    n = [int(source[a + "_n"]) for a in ARMS]
    events = [int(source[a + "_events"]) for a in ARMS]
    direct = [e / t for e, t in zip(events, n, strict=True)]
    pool = sum(events) / sum(n)
    methods = {
        "direct source": direct,
        "pooled source": [pool, pool],
        "half pooled": [(v + pool) / 2 for v in direct],
    }
    members = read(ROOT / f"members_{outcome}.csv")
    for mode, steps in (("separate", 1500), ("separate", 3000), ("shared", 3000)):
        if mode == "shared" and not any(r["fit_arm"] == "shared" for r in members):
            rows = shared_rows(outcome)
        else:
            rows = [
                dict(r, arm=r["read_arm"])
                for r in members
                if int(r["updates"]) == steps
                and (
                    r["fit_arm"] == r["read_arm"]
                    if mode == "separate"
                    else r["fit_arm"] == "shared"
                )
            ]
        for name, pair in average_draws(rows).items():
            methods[f"{mode} {steps} {name}"] = pair
    # Reuse the published source odds correction for the shared primary readout.
    shared_sum = sum(methods["shared 3000 primary positive_draw"])
    # At a boundary mean the arm odds ratio is undefined.
    if 0 < shared_sum < 2:
        methods["shared mean + source odds ratio"] = shifted_risks(
            direct, [1, 1], shared_sum
        )
    return direct, methods


def direction(difference):
    return "higher" if difference > 0 else "lower" if difference < 0 else "equal"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    results, diagnostics = [], []
    for source in read(ROOT / "development.csv"):
        outcome = source["outcome"]
        direct, forecasts = estimates(source)
        source_difference = direct[0] - direct[1]
        evaluation = list(targets(outcome))
        for method, (active, placebo) in forecasts.items():
            difference = active - placebo
            diagnostics.append(
                [
                    outcome,
                    method,
                    *[
                        f"{v:.6f}"
                        for v in (
                            active,
                            placebo,
                            100 * difference,
                            100 * source_difference,
                            100 * abs(difference - source_difference),
                        )
                    ],
                    direction(difference) == direction(source_difference),
                ]
            )
            for label, target in evaluation:
                delta = target[0] - target[1]
                mae = (abs(target[0] - active) + abs(target[1] - placebo)) / 2
                results.append(
                    [
                        outcome,
                        label,
                        method,
                        *[
                            f"{v:.6f}"
                            for v in (
                                100 * target[0],
                                100 * target[1],
                                100 * delta,
                                100 * difference,
                                100 * abs(difference - delta),
                                100 * mae,
                            )
                        ],
                        direction(difference) == direction(delta),
                    ]
                )
    table(
        ROOT / "forecasts.csv",
        [
            "outcome",
            "method",
            "active_probability",
            "placebo_probability",
            "predicted_difference_pp",
            "source_difference_pp",
            "source_contrast_error_pp",
            "matches_source_direction",
        ],
        diagnostics,
        args.write,
    )
    table(
        ROOT / "scores.csv",
        [
            "outcome",
            "evaluation",
            "method",
            "observed_active_pct",
            "observed_placebo_pct",
            "observed_difference_pp",
            "predicted_difference_pp",
            "absolute_contrast_error_pp",
            "mean_absolute_arm_error_pp",
            "matches_target_direction",
        ],
        results,
        args.write,
    )


if __name__ == "__main__":
    main()
