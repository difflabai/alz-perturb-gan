"""Score expanded memory forecasts and held-center everyday-problem outcomes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, VISITS, source, table
from evaluate import arm_effects, boot_counts, interval, score_policy
from expanded import BROAD, FUNCTION, population


def compare_function(d, forecasts, write):
    comparisons = []
    for visit in ["ept4", "ept6"]:
        delta = d[visit] - d.ept1
        for endpoint, outcome in [
            ("change", delta),
            ("maintained", delta.ge(0).astype(float)),
        ]:
            for ref in [2, 4]:
                g = d.loc[d.group.isin([1, ref])].copy()
                g["y"] = outcome.loc[g.index]
                if endpoint == "change":
                    g = g.dropna(subset=["y"])
                arm = g.group.eq(1).to_numpy(int)
                prob = g.assign(arm=arm).groupby("site").arm.transform("mean")
                scores = g.y * (arm / prob - (1 - arm) / (1 - prob))
                comparisons.append(
                    [
                        visit,
                        endpoint,
                        "all_functional",
                        f"memory_vs_group{ref}",
                        len(g),
                        scores.mean(),
                        *interval(boot_counts(g) @ scores / len(g)),
                    ]
                )
            g = d.assign(y=outcome).merge(
                forecasts, on=["id", "site"], validate="one_to_one"
            )
            assert len(g) == len(forecasts)
            if endpoint == "change":
                g = g.dropna(subset=["y"])
            arm = g.group.eq(1).to_numpy(int)
            prob = g.assign(arm=arm).groupby("site").arm.transform("mean")
            diff = g.y * (arm / prob - (1 - arm) / (1 - prob))
            draws = boot_counts(g)
            for ref in ["lottery", "low", "high", "logistic"]:
                scores = (g.offer_primary_3000 - g["offer_" + ref]) * diff
                comparisons.append(
                    [
                        visit,
                        endpoint,
                        "reserved",
                        f"model_vs_{ref}",
                        len(g),
                        scores.mean(),
                        *interval(draws @ scores / len(g)),
                    ]
                )
    table(
        pd.DataFrame(
            comparisons,
            columns=[
                "visit",
                "endpoint",
                "population",
                "comparison",
                "n",
                "difference",
                "lower",
                "upper",
            ],
        ),
        "function_contrasts.csv",
        write,
    )


def evaluate(cache, write):
    broad, positions = population(cache)
    scores = pd.read_csv(source(cache, *BROAD), usecols=VISITS)
    for col in VISITS:
        broad[col] = scores[col].where(scores[col].between(0, 36))
    broad.hvltt = broad.hvltt.where(broad.hvltt.between(0, 36))
    arm_effects(broad, "full_", write)
    frozen = pd.read_csv(HERE / "expanded_forecasts.csv")
    coverage = []
    for name in ["all", "additional"]:
        forecasts = frozen.loc[frozen.cohort.eq(name)].drop(columns="cohort")
        g = broad.loc[broad.id.isin(forecasts.id)]
        score_policy(g, forecasts, name + "_", write)
        for arm, a in g.groupby("group"):
            for v in VISITS:
                z = a[v] - a.hvltt
                coverage.append([name, v, arm, len(a), z.notna().sum(), z.ge(2).sum()])
    table(
        pd.DataFrame(
            coverage, columns=["population", "visit", "group", "n", "paired", "gain"]
        ),
        "held_coverage.csv",
        write,
    )
    fun = broad.iloc[positions].copy().reset_index(drop=True)
    f = pd.read_csv(
        source(cache, *FUNCTION),
        usecols=["ept1", "ept4", "ept6", "hvltt1", "hvltt2", "hvltt3", "hvltt4"],
    )
    np.testing.assert_array_equal(f[["hvltt1", *VISITS]], fun[["hvltt", *VISITS]])
    for v in ["ept1", "ept4", "ept6"]:
        fun[v] = f[v].where(f[v].between(0, 28))
    forecasts = frozen.loc[frozen.cohort == "function"]
    compare_function(fun, forecasts, write)
    rows = []
    for (group), g in fun.groupby("group"):
        for v in ["ept4", "ept6"]:
            diff = g[v] - g.ept1
            rows.append(
                [
                    group,
                    v,
                    len(g),
                    diff.notna().sum(),
                    g.ept1.mean(),
                    g[v].mean(),
                    diff.mean(),
                    diff.ge(0).sum(),
                ]
            )
    table(
        pd.DataFrame(
            rows,
            columns=[
                "group",
                "visit",
                "n",
                "paired",
                "baseline_mean",
                "followup_mean",
                "mean_change",
                "maintained",
            ],
        ),
        "function_outcomes.csv",
        write,
    )
    # Verify overlap of the two memory releases without assuming a common ID.
    sub = broad.loc[broad.extract_id.gt(0)].sort_values("extract_id")
    subset = pd.read_csv(source(cache), usecols=["id", *VISITS]).sort_values("id")
    np.testing.assert_array_equal(sub[VISITS].to_numpy(), subset[VISITS].to_numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    evaluate(args.cache, args.write)
