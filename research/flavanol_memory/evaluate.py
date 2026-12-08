"""Evaluate frozen enrollment rules against randomized, patient-level recall."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, baseline, source, table

Z = 1.959963984540054


def outcomes(cache):
    d = pd.read_csv(
        source(cache), usecols=["id", "visit", "mr_ir", "bl_mr_ir", "diff_mr_ir"]
    )
    assert not d.duplicated(["id", "visit"]).any()
    assert d.mr_ir.dropna().between(0, 20).all()
    post = d.loc[d.visit.gt(0)]
    valid = post[["mr_ir", "bl_mr_ir", "diff_mr_ir"]].dropna()
    np.testing.assert_allclose(valid.mr_ir - valid.bl_mr_ir, valid.diff_mr_ir)
    return d.pivot(index="id", columns="visit", values="mr_ir").rename(
        columns={0: "initial", 1: "y1", 2: "y2", 3: "y3"}
    )


def contrast(d, mask, values):
    # Influence contributions add across disjoint cells; retain them for paired rule comparisons.
    influence = np.zeros(len(d))
    effect = 0.0
    for arm, sign in [(1, 1), (0, -1)]:
        pos = np.flatnonzero(mask & d.arm.eq(arm) & values.notna())
        y = values.iloc[pos].to_numpy()
        assert len(y) > 1
        effect += sign * y.mean()
        influence[pos] = sign * (y - y.mean()) / np.sqrt(len(y) * (len(y) - 1))
    return effect, influence


def limits(estimate, influence):
    width = Z * np.linalg.norm(influence)
    return [estimate, estimate - width, estimate + width]


def arm_counts(d, mask, outcome):
    return [
        int((mask & d.arm.eq(a)).sum())
        if not meas
        else int((mask & d.arm.eq(a) & outcome.notna()).sum())
        for a in (1, 0)
        for meas in (False, True)
    ]


def analyze(cache, write):
    b = baseline(cache)
    scores = outcomes(cache)
    broad = b.merge(scores, on="id", validate="one_to_one")
    np.testing.assert_allclose(broad.baseline, broad.initial, equal_nan=True)
    f = pd.read_csv(HERE / "forecasts.csv")
    d = f.merge(b[["id", "arm"]], on="id", validate="one_to_one").merge(
        scores, on="id", validate="one_to_one"
    )
    assert len(d) == len(f) == 1296 and d.urine.notna().all()
    methods = [c.removeprefix("select_") for c in f if c.startswith("select_")]
    rows, policies, paired, sensitivity, whole, overlap, errors = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for method in methods:
        mask = d["select_" + method].eq(1)
        overlap.append(
            [
                method,
                mask.sum(),
                (mask & d.select_urine.eq(1)).sum(),
                (mask & d.select_diet.eq(1)).sum(),
            ]
        )
    for method in [col.removesuffix("_arm1") for col in f if col.endswith("_arm1")]:
        estimated = np.where(d.arm.eq(1), d[method + "_arm1"], d[method + "_arm0"])
        valid = d.y1.notna()
        error = estimated[valid] - d.loc[valid, "y1"]
        errors.append(
            [
                method,
                valid.sum(),
                np.sqrt(np.mean(error**2)),
                np.mean(abs(error)),
                np.mean(error),
            ]
        )
    for year in (1, 2, 3):
        y = d[f"y{year}"]
        gain = y - d.baseline
        residual = y - d.pooled
        rule_effect = {}
        for method in methods:
            chosen = d["select_" + method].eq(1)
            q = chosen.mean()
            parts = []
            for label, mask in [("selected", chosen), ("others", ~chosen)]:
                point, inf = contrast(d, mask, residual)
                raw, rawinf = contrast(d, mask, gain)
                rows.append(
                    [
                        year,
                        method,
                        label,
                        *arm_counts(d, mask, y),
                        *limits(point, inf),
                        *limits(raw, rawinf),
                    ]
                )
                parts.append((point, inf))
                if label == "selected" and method in [
                    "urine",
                    "diet",
                    "ridge",
                    "primary_3000",
                    "published_diet",
                ]:
                    for shift in (0, 1):
                        replacement = (
                            d.baseline + np.where(d.arm.eq(1), -shift, shift)
                        ).clip(0, 20)
                        estimate, influence = contrast(
                            d, mask, y.fillna(replacement) - d.pooled
                        )
                        sensitivity.append(
                            [year, method, shift, *limits(estimate, influence)]
                        )
            interaction = parts[0][0] - parts[1][0]
            influence = parts[0][1] - parts[1][1]
            factor = q * (1 - q)
            rule_effect[method] = (interaction * factor, influence * factor)
            policies.append(
                [
                    year,
                    method,
                    q,
                    *limits(interaction, influence),
                    *limits(interaction * factor, influence * factor),
                ]
            )
        for a, bname in [
            ("urine", "diet"),
            ("urine", "primary_3000"),
            ("primary_3000", "ridge"),
            ("primary_3000", "diet"),
        ]:
            delta = rule_effect[a][0] - rule_effect[bname][0]
            inf = rule_effect[a][1] - rule_effect[bname][1]
            paired.append([year, a, bname, *limits(delta, inf)])
        # This also shows the trial-wide complete-pair difference and the exact deposited tertiles.
        for name, mask in [
            ("whole_trial", np.ones(len(broad), bool)),
            ("all_assayed", broad.urine.notna()),
            ("all_low_urine", broad.urine_tertile.eq(0)),
            ("all_low_diet", broad.diet_tertile.eq(0)),
            ("development_population", broad.urine.isna()),
        ]:
            change = broad[f"y{year}"] - broad.baseline
            point, inf = contrast(broad, mask, change)
            means = [change.loc[mask & broad.arm.eq(a)].mean() for a in (1, 0)]
            whole.append(
                [
                    year,
                    name,
                    *arm_counts(broad, mask, change),
                    *means,
                    *limits(point, inf),
                ]
            )
    sizes = ["active_n", "active_measured", "placebo_n", "placebo_measured"]
    ci = ["effect", "lower", "upper"]
    table(
        pd.DataFrame(
            rows,
            columns=[
                "year",
                "rule",
                "stratum",
                *sizes,
                *ci,
                "raw_change_effect",
                "raw_lower",
                "raw_upper",
            ],
        ),
        "randomized_effects.csv",
        write,
    )
    table(
        pd.DataFrame(
            policies,
            columns=[
                "year",
                "rule",
                "q",
                "interaction",
                "interaction_low",
                "interaction_high",
                "words_per_eligible",
                "low",
                "high",
            ],
        ),
        "policy_values.csv",
        write,
    )
    table(
        pd.DataFrame(
            paired,
            columns=[
                "year",
                "first",
                "second",
                "difference_per_eligible",
                "low",
                "high",
            ],
        ),
        "paired_policies.csv",
        write,
    )
    table(
        pd.DataFrame(
            sensitivity, columns=["year", "rule", "missing_shift_per_arm", *ci]
        ),
        "missing_followup.csv",
        write,
    )
    table(
        pd.DataFrame(
            whole,
            columns=["year", "cohort", *sizes, "active_change", "placebo_change", *ci],
        ),
        "trial_effects.csv",
        write,
    )
    table(
        pd.DataFrame(
            overlap, columns=["rule", "selected", "also_low_urine", "also_low_diet"]
        ),
        "selection_overlap.csv",
        write,
    )
    table(
        pd.DataFrame(
            errors,
            columns=[
                "method",
                "measured",
                "rmse_words",
                "mae_words",
                "mean_error_words",
            ],
        ),
        "prediction_error.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    analyze(a.cache, a.write)
