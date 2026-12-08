"""Check whether unequal assessment could explain the documented-maintenance results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import HERE, baseline, outcomes, table
from evaluate import TOL, ci, weights


def check(cache, write):
    d = baseline(cache).dropna(subset=["badls"])
    d = outcomes(
        cache,
        d,
        ["mean_badls26", "leisure_activities_pwd0", "leisure_activities_pwd26"],
    )
    d["assessed"] = d.mean_badls26.notna()
    d["kept"] = (20 * d.mean_badls26 - d.badls).le(TOL)
    fixed = pd.read_csv(HERE / "forecasts.csv")
    h = d.loc[d.held].merge(fixed, on="id", validate="one_to_one")
    a = h.arm.to_numpy()
    prop = a.mean()
    diff = h.offer_primary_3000 - h.offer_lottery
    coef = diff * (a / prop - (1 - a) / (1 - prop))
    # The AIPW estimator is linear in the missing outcome replacement when the
    # predictions and offers are frozen. This describes assumptions, not imputed observations.
    known = (
        pd.read_csv(HERE / "contrasts.csv")
        .query("adjusted and reference=='lottery'")
        .iloc[0]
        .difference
    )
    offset = coef[~h.assessed].sum() / len(h)
    w = weights(h)
    measures = []
    for label, y in [
        ("assessment", h.assessed),
        ("maintenance", h.kept),
        ("worsening", h.assessed & ~h.kept),
    ]:
        contrib = coef * y
        measures.append((label, contrib.mean(), *ci(w @ contrib)))
    table(
        pd.DataFrame(
            measures, columns=["outcome", "unadjusted_vs_lottery", "low", "high"]
        ),
        "offer_followup.csv",
        write,
    )
    r = d.groupby("arm").agg(
        n=("id", "size"), assessed=("assessed", "sum"), kept=("kept", "sum")
    )
    documented = r.kept / r.n
    missing = 1 - r.assessed / r.n
    intercept = documented[1] - documented[0]
    slope = missing[1] - missing[0]
    rows = []
    for q in [0, 0.25, 0.5, 0.75, 1]:
        rows.append((q, intercept + q * slope, known + q * offset))
    table(
        pd.DataFrame(
            rows,
            columns=[
                "assumed_maintenance_among_missing_in_both_arms",
                "trial_difference",
                "primary_vs_lottery",
            ],
        ),
        "missing_scenarios.csv",
        write,
    )
    entries = []
    for arm, g in d.groupby("arm"):
        leisure = g.leisure_activities_pwd26 - g.leisure_activities_pwd0
        good = g.assessed & leisure.notna()
        for functional in [True, False]:
            for engaged in [True, False]:
                entries.append(
                    (
                        arm,
                        functional,
                        engaged,
                        int(
                            (
                                good & g.kept.eq(functional) & leisure.ge(0).eq(engaged)
                            ).sum()
                        ),
                    )
                )
    table(
        pd.DataFrame(
            entries, columns=["arm", "function_maintained", "leisure_maintained", "n"]
        ),
        "participation.csv",
        write,
    )
    print(
        "Equal missing-outcome fraction that would erase the crude difference",
        -intercept / slope,
    )
    print(
        "Additional control maintenances if all missing therapy outcomes worsened",
        int(np.ceil(documented[1] * r.n[0] - r.kept[0])),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    check(args.cache, args.write)
