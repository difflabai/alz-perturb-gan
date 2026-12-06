"""Bound the source rule in MAX using its published baseline distribution summaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from learn import ARMS, cohort

ROOT = Path(__file__).resolve().parent
MAX = json.loads((ROOT / "max_trial.json").read_text())


def composition(arms):
    """Integer histograms constrained by rounded mean, SD and the known lower-tail count."""
    scores = np.arange(MAX["recall_range"][0], MAX["recall_range"][1] + 1)
    rounding = 0.5 * 10 ** -MAX["baseline_decimals"]
    candidates = []
    for arm in arms:
        n, mean = arm["n"], arm["mean"]
        sums = np.arange(n * scores[-1] + 1)
        candidates.append(sums[np.abs(sums / n - mean) <= rounding + 1e-10])
    width = len(arms) * len(scores) + sum(map(len, candidates))
    rows, lower, upper = [], [], []

    def constrain(terms, lo, hi):
        row = np.zeros(width)
        for indices, coefficients in terms:
            row[indices] = coefficients
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    tail = []
    goal = np.zeros(width)
    offset = len(arms) * len(scores)
    for i, (arm, sums) in enumerate(zip(arms, candidates, strict=True)):
        n, sd = arm["n"], arm["sd"]
        hist = slice(i * len(scores), (i + 1) * len(scores))
        selector = slice(offset, offset + len(sums))
        offset += len(sums)
        constrain([(hist, 1)], n, n)
        constrain([(selector, 1)], 1, 1)
        constrain([(hist, scores), (selector, -sums)], 0, 0)
        # sum(x^2) - sum(x)^2/n equals (n-1) times the sample variance.
        constrain(
            [(hist, scores**2), (selector, -(sums**2) / n)],
            (n - 1) * (sd - rounding) ** 2,
            (n - 1) * (sd + rounding) ** 2,
        )
        tail.append((hist, scores <= MAX["low_memory_cut"]))
        goal[hist] = scores <= MAX["source_cut"]
    constrain(tail, MAX["low_memory_count"], MAX["low_memory_count"])
    matrix = np.array(rows)
    constraint = LinearConstraint(matrix, lower, upper)
    results = []
    for direction in (1, -1):
        fit = milp(
            direction * goal,
            integrality=np.ones(width),
            bounds=Bounds(0, np.inf),
            constraints=constraint,
            options={"mip_rel_gap": 0.0},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        witness = np.rint(fit.x)
        if np.any(matrix @ witness < np.array(lower) - 1e-7) or np.any(
            matrix @ witness > np.array(upper) + 1e-7
        ):
            raise ValueError("Rounded solution violates the publication constraints")
        results.append(int(goal @ witness))
    return results


def main():
    arms = pd.DataFrame(MAX["arms"])
    n = int(arms.n.sum())
    lo, hi = composition(MAX["arms"])
    overall_mean = np.average(arms["mean"], weights=arms.n)
    pooled_sd = np.sqrt(
        (
            (
                (arms.n - 1) * arms.sd**2 + arms.n * (arms["mean"] - overall_mean) ** 2
            ).sum()
        )
        / (n - 1)
    )
    arm = arms.set_index("role")
    active, control = arm.loc["active"], arm.loc["comparator"]
    raw_contrast = (active.change_z - control.change_z) * pooled_sd
    alternative = active.change_z * active.sd - control.change_z * control.sd
    pd.DataFrame(
        [
            dict(
                n=n,
                lower_count=lo,
                upper_count=hi,
                cutoff=MAX["source_cut"],
                pooled_baseline_sd=pooled_sd,
                observed_contrast_z=active.change_z - control.change_z,
                approximate_contrast_words=raw_contrast,
                arm_specific_scale_contrast_words=alternative,
            )
        ]
    ).to_csv(ROOT / "external_target.csv", index=False, float_format="%.12g")
    predictions = (
        pd.read_csv(ROOT / "contrasts.csv")
        .groupby(["method", "group"])
        .predicted_contrast.mean()
        .unstack()
    )
    predictions.loc["zero difference"] = 0.0
    rows = []
    for method, bands in predictions.iterrows():
        values = [bands.lower * k / n + bands.higher * (1 - k / n) for k in (lo, hi)]
        bottom, top = sorted(values)
        rows.append(
            dict(
                method=method,
                prediction_low=bottom,
                prediction_high=top,
                min_abs_error=max(bottom - raw_contrast, raw_contrast - top, 0),
                max_abs_error=max(abs(raw_contrast - bottom), abs(raw_contrast - top)),
            )
        )
    pd.DataFrame(rows).to_csv(
        ROOT / "external_forecasts.csv", index=False, float_format="%.12g"
    )
    data = cohort().assign(change=lambda g: g.after - g.before)
    rows = []
    for cutoff in [MAX["low_memory_cut"], MAX["source_cut"]]:
        for name, block in data.groupby(
            np.where(data.before <= cutoff, "lower", "higher")
        ):
            summary = block.groupby("arm").change.agg(["size", "mean"]).reindex(ARMS)
            rows.append(
                dict(
                    cut=cutoff,
                    band=name,
                    active_n=int(summary.loc[ARMS[1], "size"]),
                    comparator_n=int(summary.loc[ARMS[0], "size"]),
                    difference=summary.loc[ARMS[1], "mean"]
                    - summary.loc[ARMS[0], "mean"],
                )
            )
    pd.DataFrame(rows).to_csv(
        ROOT / "source_cutoffs.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
