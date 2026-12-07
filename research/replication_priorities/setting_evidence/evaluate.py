"""Score week-12 global improvement and summarize relevant phase IV outcomes."""

import argparse
import math
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "risk_readout"))
from calibrate import read, table


def wilson(count, n):
    z = 1.959963984540054
    p = count / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return center - half, center + half


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    groups = read(ROOT / "source.csv")
    arms = ("active", "placebo")
    totals = {r["arm"]: sum(int(v) for k, v in r.items() if k != "arm") for r in groups}
    improved = {
        r["arm"]: sum(
            int(r[k])
            for k in (
                "marked_improvement",
                "moderate_improvement",
                "minimal_improvement",
            )
        )
        for r in groups
    }
    pooled = sum(improved.values()) / sum(totals.values())
    methods = {
        "direct": {a: improved[a] / totals[a] for a in arms},
        "pooled": dict.fromkeys(arms, pooled),
    }
    # Exploratory partial pooling, added after the primary comparison.
    methods["half pooled"] = {
        arm: (methods["direct"][arm] + pooled) / 2 for arm in arms
    }
    draws = read(ROOT / "draws.csv")
    keys = {(r["setting"], int(r["seed"]), r["arm"]) for r in draws}
    if (
        keys
        != {
            (v, s, a)
            for v in ("primary", "challenger")
            for s in (22, 251)
            for a in arms
        }
        or len(draws) != 8
    ):
        raise ValueError("Expected the two seeds of each neural forecast for both arms")
    for variant in ("primary", "challenger"):
        for scale in ("positive_draw", "continuous"):
            methods[f"{variant} {scale}"] = {
                a: mean(
                    float(r[scale])
                    for r in draws
                    if r["setting"] == variant and r["arm"] == a
                )
                for a in arms
            }
    effects = []
    observed = {}
    for row in read(ROOT / "observed.csv"):
        a, c, na, nc = (
            int(row[key])
            for key in ("active_events", "placebo_events", "active_n", "placebo_n")
        )
        p, q = a / na, c / nc
        al, au = wilson(a, na)
        cl, cu = wilson(c, nc)
        delta = p - q
        lower = delta - math.hypot(p - al, cu - q)
        upper = delta + math.hypot(au - p, q - cl)
        effects.append(
            [row["outcome"], *[f"{100 * x:.6f}" for x in (p, q, delta, lower, upper)]]
        )
        observed[row["outcome"]] = ((p, na), (q, nc))
    table(
        ROOT / "effects.csv",
        [
            "outcome",
            "active_percent",
            "placebo_percent",
            "difference_pp",
            "lower95_pp",
            "upper95_pp",
        ],
        effects,
        args.write,
    )
    outcome = dict(zip(arms, observed["Global improvement"], strict=True))
    obs = {arm: outcome[arm][0] for arm in arms}
    brier_by_method = {}
    scored = []
    for method, pred in methods.items():
        difference = pred["active"] - pred["placebo"]
        brier = mean(
            obs[a] * (1 - pred[a]) ** 2 + (1 - obs[a]) * pred[a] ** 2 for a in arms
        )
        brier_by_method[method] = brier
        scored.append(
            [
                method,
                *[
                    f"{v:.8f}"
                    for v in (
                        pred["active"],
                        pred["placebo"],
                        100 * difference,
                        abs(100 * (difference - obs["active"] + obs["placebo"])),
                        brier,
                    )
                ],
            ]
        )
    table(
        ROOT / "scores.csv",
        [
            "method",
            "predicted_active",
            "predicted_placebo",
            "predicted_difference_pp",
            "absolute_difference_error_pp",
            "equal_arm_brier",
        ],
        scored,
        args.write,
    )
    comparisons = []
    primary = methods["primary positive_draw"]
    for baseline in ("direct", "pooled", "half pooled"):
        delta = brier_by_method["primary positive_draw"] - brier_by_method[baseline]
        # The two scores are paired within a patient. The equal-arm averaging
        # cancels the factor of two in each binary score-difference slope.
        se = math.sqrt(
            sum(
                (primary[a] - methods[baseline][a]) ** 2
                * obs[a]
                * (1 - obs[a])
                / (outcome[a][1] - 1)
                for a in arms
            )
        )
        comparisons.append(
            [
                baseline,
                *[
                    f"{v:.8f}"
                    for v in (
                        delta,
                        delta - 1.959963984540054 * se,
                        delta + 1.959963984540054 * se,
                    )
                ],
            ]
        )
    table(
        ROOT / "paired_brier.csv",
        ["reference", "primary_minus_reference", "lower95", "upper95"],
        comparisons,
        args.write,
    )


if __name__ == "__main__":
    main()
