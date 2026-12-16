"""Test the cost of replacing a 24-hour observation with another time."""

import argparse

import numpy as np
import pandas as pd

from local_data import BY_TIME, GAP, STUDY, cuts, emit, read


def attach():
    paired = read("matched.csv.gz")
    f = read("../growth_transfer/families.csv")[["key", "family", "role"]]
    a = paired[paired.panel.isin(["listed", "development"])].merge(
        f, on="key", how="left", validate="m:1"
    )
    if a.family.isna().any() or a.duplicated(BY_TIME).any():
        raise ValueError("undocumented pair")
    tr = a[a.panel.eq("development")].copy()
    te = a[a.panel.eq("listed")].copy()
    if (
        not tr.role.eq("development").all()
        or set(tr.family) & set(te.family)
        or set(tr.key) & set(te.key)
    ):
        raise ValueError("family overlap")
    links = read("../parent_levels/current.csv")[["key", "free_peak_min_uM", "result"]]
    te = te.merge(links, on="key", how="left", validate="m:1")
    if te.result.isna().any():
        raise ValueError("missing identity")
    te["within"] = te.pert_dose.le(te.free_peak_min_uM)
    te["gap"] = te.result.eq(GAP)
    return tr, te


def models(train, test):
    # Same weight per training medicine regardless of levels available.
    predictions = {"direct": test.direct, "particle": test.separate}
    if train.empty:
        return {}, predictions
    w = 1 / train.groupby("key").key.transform("size").to_numpy()
    x = train.direct.to_numpy()
    y = train.h24_direct.to_numpy()
    m = np.average(y, weights=w)
    center = np.average(x, weights=w)
    params = {"average": m, "center": center}
    predictions["constant"] = pd.Series(m, index=test.index)
    if train.key.nunique() >= 24:
        denom = np.average((x - center) ** 2, weights=w)
        if denom > 0:
            slope = np.average((x - center) * (y - m), weights=w) / denom
            predictions["calibrated"] = m + slope * (test.direct - center)
            params["slope"] = slope
    return params, predictions


def evaluate(h, group, train, test):
    params, forecasts = models(train, test)
    summary = dict(
        hours=h,
        scope=group,
        train_levels=len(train),
        train_drugs=train.key.nunique(),
        train_families=train.family.nunique(),
        drugs=test.key.nunique(),
        families=test.family.nunique(),
        levels=len(test),
        within=test.within.sum(),
        gaps=test.loc[test.gap, "key"].nunique(),
        **params,
    )
    unit = test[
        [*BY_TIME, "name", "family", "growth", "gap", "within", "h24_direct"]
    ].copy()
    unit["scope"] = group
    for method, pred in forecasts.items():
        unit[method] = pred
        err = pred - test.h24_direct
        unit[method + "_error"] = err.abs()
        z = err.abs().groupby(test.key).mean()
        summary[method + "_mae"] = z.mean()
        summary[method + "_rmse"] = np.sqrt((err**2).groupby(test.key).mean().mean())
        if "constant" in forecasts and method != "constant":
            delta = (
                z
                - (forecasts["constant"] - test.h24_direct)
                .abs()
                .groupby(test.key)
                .mean()
            )
            summary[method + "_better"] = delta.lt(0).sum()
            summary[method + "_worse"] = delta.gt(0).sum()
    if len(test) > 1 and test.direct.nunique() > 1 and test.h24_direct.nunique() > 1:
        summary["spearman"] = test.direct.rank().corr(test.h24_direct.rank())
    goal = test.h24_d
    checks = {
        "early": test.d,
        "particle": test.p,
        "both": test.both,
        "repeat": test.repeat_both,
        "adjusted": test.d_adjusted.eq(True),
    }
    if "calibrated" in forecasts:
        checks["calibrated"] = forecasts["calibrated"].gt(cuts()["direct"])
    summary.update(
        later=goal.sum(),
        later_drugs=test.loc[goal, "key"].nunique(),
        later_repeat=(goal & test.h24_repeat_direct).sum(),
        later_pg=test.h24_p.sum(),
        later_both=test.h24_both.sum(),
        repeat_testable=(test.replicates & test.h24_plates.ge(2)).sum(),
        both_times=test.both_times.sum(),
        repeat_both_times=test.repeated_times.sum(),
        known_growth=(~test.growth_missing).sum(),
        growth_warning=test.growth_warning.sum(),
        both_clear=(test.both_times & test.growth_clear).sum(),
        repeat_clear=(test.repeated_times & test.growth_clear).sum(),
        no_controls=(~test.controls).sum(),
        no_repeat=(~test.replicates).sum(),
        missing_later_repeat=test.h24_plates.lt(2).sum(),
        new_only=(test.p & ~test.d).sum(),
        direct_only=(test.d & ~test.p).sum(),
        first=test["first"].gt(cuts()["direct"]).sum(),
        split=test.d_split.eq(True).sum(),
    )
    for k, flag in checks.items():
        valid = (
            test.controls
            if k == "adjusted"
            else test.replicates
            if k == "repeat"
            else test.key.notna()
        )
        summary.update(
            {
                k + "_n": valid.sum(),
                k + "_yes": (valid & flag).sum(),
                k + "_found": (valid & flag & goal).sum(),
                k + "_false": (valid & flag & ~goal).sum(),
                k + "_missed": (valid & ~flag & goal).sum(),
            }
        )
    return summary, unit


def panels():
    tr, te = attach()
    results = []
    data = []
    for h in sorted(te.pert_time.unique()):
        train = tr[tr.pert_time.eq(h)]
        test = te[te.pert_time.eq(h)]
        train_low = train[train.pert_dose.lt(10)]
        for group, a, b in [
            ("10 uM", train[train.pert_dose.eq(10)], test[test.pert_dose.eq(10)]),
            ("lower", train_low, test[test.pert_dose.lt(10)]),
            ("within estimate", train_low, test[test.within]),
            ("within and missing", train_low, test[test.within & test.gap]),
            ("all", train, test),
        ]:
            stats, units = evaluate(h, group, a, b)
            results.append(stats)
            if not units.empty:
                data.append(units)
    return pd.DataFrame(results), pd.concat(data, ignore_index=True)


def run(check):
    results, data = panels()
    emit("transfer.csv", results, check)
    emit("errors.csv.gz", data, check)
    a = results.query('scope=="all"')
    print(
        STUDY, a.levels.sum(), a.later.sum(), a.early_found.sum(), a.early_false.sum()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
