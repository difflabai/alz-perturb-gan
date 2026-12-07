"""Compare development-only forecasts with observed randomized-arm event frequencies."""

import argparse
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, shifted_risks, table

ARMS = ("active", "placebo")
Z = 1.959963984540054


def interval(p, n):
    center = p + Z**2 / (2 * n)
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    den = 1 + Z**2 / n
    return (center - half) / den, (center + half) / den


def risks(row):
    return [int(row[a + "_events"]) / int(row[a + "_n"]) for a in ARMS]


def predictions(source):
    direct = risks(source)
    pooled = sum(int(source[a + "_events"]) for a in ARMS) / sum(
        int(source[a + "_n"]) for a in ARMS
    )
    models = {
        "direct": direct,
        "pooled": [pooled, pooled],
        "half pooled": [(p + pooled) / 2 for p in direct],
    }
    draws = read(ROOT / f"draws_{source['outcome']}.csv")
    keys = [(r["setting"], r["arm"], int(r["seed"])) for r in draws]
    if sorted(keys) != sorted(
        (v, a, s) for v in ("primary", "challenger") for a in ARMS for s in (22, 251)
    ):
        raise ValueError("Missing or repeated model member")
    for setting in ("primary", "challenger"):
        for readout in ("positive_draw", "continuous"):
            models[f"{setting} {readout}"] = [
                mean(
                    float(r[readout])
                    for r in draws
                    if r["setting"] == setting and r["arm"] == a
                )
                for a in ARMS
            ]
    # Restore the source arm odds ratio at the neural model's equal-arm mean.
    # This exploratory correction uses development outcomes and fitted draws only.
    models["primary mean + source odds ratio"] = shifted_risks(
        direct, [1, 1], sum(models["primary positive_draw"])
    )
    return models


def brier(observed, predicted):
    return mean(
        p * (1 - q) ** 2 + (1 - p) * q**2
        for p, q in zip(observed, predicted, strict=True)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    home = []
    for row in read(ROOT / "home_support_pixels.csv"):
        # Figure 4B. Native JPEG coordinates run from top left.
        day = int(row["day"])
        if int(row["x_px"]) != round(404 + (788 - 404) * day / 600):
            raise ValueError(f"Unexpected day {day} coordinate")
        scale = 60 / (215 - 85)
        active, placebo = [scale * (215 - float(row[arm + "_y_px"])) for arm in ARMS]
        difference = placebo - active
        # Allow a two-pixel error per arm, with errors in opposite directions.
        home.append(
            [
                day,
                *[
                    f"{v:.2f}"
                    for v in (
                        active,
                        placebo,
                        difference,
                        difference - 4 * scale,
                        difference + 4 * scale,
                    )
                ],
            ]
        )
    table(
        ROOT / "home_support.csv",
        [
            "day",
            "active_estimated_pct",
            "placebo_estimated_pct",
            "estimated_difference_pp",
            "graphic_low_pp",
            "graphic_high_pp",
        ],
        home,
        args.write,
    )
    observed_rows = read(ROOT / "observed.csv")
    evidence = []
    for row in observed_rows:
        p, q = risks(row)
        lower_p, upper_p = interval(p, int(row["active_n"]))
        lower_q, upper_q = interval(q, int(row["placebo_n"]))
        delta = p - q
        lower = delta - math.hypot(p - lower_p, upper_q - q)
        upper = delta + math.hypot(upper_p - p, q - lower_q)
        evidence.append(
            [
                row["cohort"],
                row["outcome"],
                *[f"{100 * v:.4f}" for v in (p, q, delta, lower, upper)],
            ]
        )
    table(
        ROOT / "effects.csv",
        [
            "cohort",
            "outcome",
            "active_pct",
            "placebo_pct",
            "active_minus_placebo_pp",
            "lower95_pp",
            "upper95_pp",
        ],
        evidence,
        args.write,
    )
    scored = []
    for source in read(ROOT / "development.csv"):
        key = source["outcome"]
        (target,) = [
            r
            for r in observed_rows
            if r["outcome"] == key and r["role"] == "evaluation"
        ]
        observed = risks(target)
        observed_delta = observed[0] - observed[1]
        methods = predictions(source)
        reference = methods["direct"]
        for name, prediction in methods.items():
            delta = prediction[0] - prediction[1]
            error = brier(observed, prediction)
            difference = error - brier(observed, reference)
            # The equal arm weights cancel the factor of two in the paired Brier difference.
            se = math.sqrt(
                sum(
                    (p - q) ** 2 * y * (1 - y) / (int(target[a + "_n"]) - 1)
                    for p, q, y, a in zip(
                        prediction, reference, observed, ARMS, strict=True
                    )
                )
            )
            scored.append(
                [
                    key,
                    name,
                    *[
                        f"{v:.7f}"
                        for v in (
                            *prediction,
                            100 * delta,
                            100 * abs(delta - observed_delta),
                            error,
                            difference,
                            difference - Z * se,
                            difference + Z * se,
                        )
                    ],
                ]
            )
    table(
        ROOT / "scores.csv",
        [
            "outcome",
            "method",
            "predicted_active",
            "predicted_placebo",
            "predicted_difference_pp",
            "absolute_effect_error_pp",
            "equal_arm_brier",
            "brier_minus_direct",
            "lower95_paired",
            "upper95_paired",
        ],
        scored,
        args.write,
    )


if __name__ == "__main__":
    main()
