"""Make the number of repeats comparable without treating them as new drugs."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from sampling import HIGH, KEY, STUDY, cuts, emit, minimum, passes, read, verify


def project_pair(x, groups, cut):
    """Uniform pair of distinct projects, then one plate in each selected project."""
    ids = np.unique(groups)
    cols = (
        "project_low",
        "project_pair",
        "project_hit",
        "project_sign",
        "project_positive",
        "project_any",
        "project_negative",
    )
    if len(ids) < 2:
        return dict.fromkeys(cols, np.nan)
    a = []
    for i, j in combinations(ids, 2):
        y = x[groups == i][:, None]
        z = x[groups == j][None, :]
        crosses = (y > cut) & (z > cut)
        a.append(
            (
                np.minimum(y, z).mean(),
                crosses.mean(),
                ((y > cut).mean() + (z > cut).mean()) / 2,
                (np.sign(y) == np.sign(z)).mean(),
                ((y > 0) & (z > 0)).mean(),
                crosses.any(),
                ((y < 0) & (z < 0)).mean(),
            )
        )
    return dict(zip(cols, np.mean(a, axis=0), strict=True))


def rates(x, g, cut, prefix=""):
    n = len(x)
    k = int((x > cut).sum())
    outcome = {
        "positive": k,
        "one": k / n,
        "two": passes(k, n),
        "three": passes(k, n, 3),
        "four": passes(k, n, 4),
        "low": minimum(x) if n >= 2 else np.nan,
        "average": x.mean(),
        "all_hit": int(k == n) if n >= 2 else np.nan,
        "project_count": len(np.unique(g[x > cut])),
    }
    outcome.update(project_pair(x, g, cut))
    return {prefix + k: v for k, v in outcome.items()}


def summary(plates):
    thresholds = cuts()
    rows = []
    for (key, dose), v in plates.groupby(KEY):
        d = v.direct.to_numpy()
        pg = v.separate.to_numpy()
        g = v.project.to_numpy()
        c = v.controls.to_numpy() >= 4
        ok = (d > thresholds["direct"]) & (pg > thresholds["separate"])
        adjusted = (v.adjusted_direct.to_numpy() > thresholds["direct"]) & (
            v.adjusted_separate.to_numpy() > thresholds["separate"]
        )
        eligible = ok & adjusted & c
        if STUDY != "alz":
            eligible &= v.consistent.to_numpy()
        counts = {
            "key": key,
            "pert_dose": dose,
            "n": len(v),
            "projects": len(np.unique(g)),
            "both": ok.sum(),
            "controls": c.sum(),
            "supported": eligible.sum(),
            "support_codes": len(np.unique(g[eligible])),
            "controlled_hits": (c & (d > thresholds["direct"])).sum(),
        }
        counts.update(rates(d, g, thresholds["direct"]))
        counts.update(rates(pg, g, thresholds["separate"], "pg_"))
        counts.update(
            rates(v.adjusted_direct.to_numpy()[c], g[c], thresholds["direct"], "adj_")
            if c.any()
            else {}
        )
        rows.append(counts)
    return pd.DataFrame(rows)


def pairstats(plates, pairs):
    control = cuts()
    features = []
    p = plates.set_index([*KEY, "rna_plate"])
    # Direct comparison of a two-plate mixture with the two individual readings.
    for view, prefix in [("direct", ""), ("separate", "pg_")]:
        t = p[view]
        left = t.reindex(pd.MultiIndex.from_frame(pairs[[*KEY, "left"]])).to_numpy()
        right = t.reindex(pd.MultiIndex.from_frame(pairs[[*KEY, "right"]])).to_numpy()
        if not np.isfinite(left + right).all():
            raise ValueError("Mismatch")
        cut = control[view]
        y = (left > cut).astype(int) + (right > cut).astype(int)
        if not np.array_equal(y == 2, pairs[view + "_both"]):
            raise ValueError("Counts disagree")
        q = pairs[KEY].copy()
        q["hit"] = pairs[view].gt(cut)
        q["both"] = y == 2
        q["neither"] = (y == 0) & q.hit
        q["raised"] = pairs[view].gt(np.maximum(left, right))
        q["mean"] = pairs[view]
        q["weak"] = np.minimum(left, right)
        q["spread"] = np.abs(left - right)
        stats = q.groupby(KEY).mean()
        stats.columns = [prefix + "mixture_" + k for k in stats.columns]
        features.append(stats)
    return pd.concat(features, axis=1).reset_index()


def make():
    verify("PICKS.sha256")
    plates = read("plates.csv.gz")
    pairs = read("plate_pairs.csv.gz")
    stats = summary(plates).merge(
        pairstats(plates, pairs), on=KEY, how="left", validate="1:1"
    )
    for prefix in ["", "pg_"]:
        for score, key in [("low", "weak"), ("two", "both")]:
            np.testing.assert_allclose(
                stats[prefix + score],
                stats[prefix + "mixture_" + key],
                atol=1e-12,
                equal_nan=True,
            )
    detail = read("../individual_wells/levels.csv.gz").query('role=="listed"')
    fields = [
        "name",
        "family",
        "direct",
        "separate",
        "first",
        "later_direct",
        "first_pg",
        "later_separate",
        "growth",
        "anchor",
        "A549",
        "panel",
        "plates",
    ]
    z = stats.merge(detail[[*KEY, *fields]], on=KEY, validate="1:1")
    if len(z) != len(stats) or not z.plates.eq(z.n).all():
        raise ValueError("Changed roster")
    a = read("../parent_levels/current.csv")
    z = z.merge(
        a[["key", "result", "free_peak_min_uM", "gap"]], on="key", validate="m:1"
    )
    z["within"] = z.pert_dose.le(z.free_peak_min_uM)
    z["repeat"] = z.n.ge(2)
    z["common"] = False
    tests = read("../shared_tests/tests.csv")
    comp = tests[tests.scope.eq(HIGH)]
    z.loc[z.pert_dose.eq(10) & z.key.isin(comp.key), "common"] = True
    d = cuts()["direct"]
    pg = cuts()["separate"]
    z["split_hit"] = (z["first"].gt(d) & z.later_direct.gt(d)).where(z.repeat)
    z["pg_split_hit"] = (z.first_pg.gt(pg) & z.later_separate.gt(pg)).where(z.repeat)
    z["group_hit"] = z.direct.gt(d)
    z["pg_group_hit"] = z.separate.gt(pg)
    z["strict_hit"] = (z.group_hit & z.all_hit.eq(1)).where(z.repeat)
    z["control_complete"] = z.controls.eq(z.n)
    z["growth_clear"] = z.growth.eq("clear")
    z["growth_warning"] = z.growth.eq("warning")
    z["two_strong"] = z.positive.ge(2)
    z["two_adj"] = z.adj_positive.ge(2)
    z["support"] = z.supported.ge(2) & z.growth_clear
    z["two_projects"] = z.project_count.ge(2)
    check = z[z.common].set_index("key").sort_index()
    old = comp.set_index("key").sort_index()
    if not check.index.equals(old.index):
        raise ValueError("Old cohort")
    for new, previous in [
        ("split_hit", "pass"),
        ("pg_split_hit", "pg_pass"),
        ("strict_hit", "strict"),
        ("group_hit", "mean"),
        ("n", "plates_high"),
    ]:
        np.testing.assert_array_equal(
            check[new].astype(int).values, old[previous].values
        )
    return z


def masks(z):
    near = read("../shared_tests/tests.csv").query('scope=="10 and near 1 µM"')
    selected = set(zip(near.key, near.lower_uM, strict=True))
    ids = z.set_index(KEY).index.isin(selected)
    if ids.sum() != len(selected):
        raise ValueError("Near 1 mismatch")
    m = z.common
    return {
        "common": m,
        "all 10": z.pert_dose.eq(10),
        "near 1": ids,
        "lower": z.pert_dose.lt(10),
        "within": z.within,
        "within missing": z.within & z.result.eq("Too little data"),
        "above estimate": z.pert_dose.gt(z.free_peak_min_uM) & z.free_peak_min_uM.gt(0),
        "no estimate": z.free_peak_min_uM.isna() | z.free_peak_min_uM.eq(0),
    }


def mean(g, f):
    if not len(g):
        return np.nan
    return g.groupby("key")[f].mean().mean()


def describe(group):
    x = group[group.repeat].copy()
    out = {
        "available": len(group),
        "all_drugs": group.key.nunique(),
        "levels": len(x),
        "drugs": x.key.nunique(),
        "families": x.family.nunique(),
        "projects": (x.projects >= 2).sum(),
        "no_controls": (~x.control_complete).sum(),
        "ones": x.positive.ge(1).sum(),
        "full": x.group_hit.sum(),
        "split": x.split_hit.eq(True).sum(),
        "all_plates": x.all_hit.sum(),
        "any_two": x.two_strong.sum(),
        "any_pg": x.pg_positive.ge(2).sum(),
        "any_two_projects": x.two_projects.sum(),
        "clear": (x.two_strong & x.growth_clear).sum(),
        "warnings": (x.two_strong & x.growth_warning).sum(),
        "unknown": (x.two_strong & x.growth.eq("unknown")).sum(),
        "controlled": x.two_adj.sum(),
        "both_supported": x.support.sum(),
        "supported_drugs": x.loc[x.support, "key"].nunique(),
        "on_all": x.strict_hit.eq(True).sum(),
        "minimum": x.n.min(),
        "median": x.n.median(),
        "maximum": x.n.max(),
    }
    for field in [
        "low",
        "average",
        "one",
        "two",
        "all_hit",
        "pg_one",
        "pg_two",
        "pg_low",
        "pg_mixture_hit",
        "pg_mixture_neither",
        "mixture_hit",
        "mixture_neither",
        "mixture_spread",
        "mixture_raised",
        "group_hit",
        "pg_group_hit",
        "project_pair",
        "project_hit",
        "project_sign",
        "project_positive",
        "project_negative",
        "project_low",
        "adj_one",
        "adj_two",
        "adj_project_pair",
        "adj_project_hit",
        "adj_project_sign",
    ]:
        out[field] = mean(x, field)
    for f, one, two in [
        ("", "one", "two"),
        ("project_", "project_hit", "project_pair"),
        ("adj_", "adj_one", "adj_two"),
        ("adj_project_", "adj_project_hit", "adj_project_pair"),
    ]:
        mask = x[two].notna()
        den = mean(x[mask], one)
        num = mean(x[mask], two)
        out[f + "eligible"] = mask.sum()
        out[f + "eligible_drugs"] = x.loc[mask, "key"].nunique()
        out[f + "first"] = den
        out[f + "success"] = num
        out[f + "confirmation"] = num / den if den > 0 else np.nan
    return out


def groups(z):
    rows = []
    curves = []
    for group, mask in masks(z).items():
        for scope, v in [
            ("all", mask),
            ("2", mask & z.n.eq(2)),
            ("3", mask & z.n.eq(3)),
            ("4 to 7", mask & z.n.between(4, 7)),
            ("8 or more", mask & z.n.ge(8)),
            ("all controlled", mask & z.control_complete),
            ("multiple projects", mask & z.projects.ge(2)),
        ]:
            selected = z[v]
            if not len(selected) and scope != "all":
                continue
            rows.append(dict(scope=group, plates=scope, **describe(selected)))
        sub = z[mask & z.n.ge(4)]
        for name, prefix in [("direct", ""), ("separate", "pg_")]:
            curves.append(
                dict(
                    scope=group,
                    view=name,
                    levels=len(sub),
                    drugs=sub.key.nunique(),
                    **{
                        k: mean(sub, prefix + k)
                        for k in [
                            "one",
                            "two",
                            "three",
                            "four",
                            "all_hit",
                            "mixture_hit",
                            "group_hit",
                        ]
                    },
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(curves)


def run(check):
    z = make()
    t, c = groups(z)
    emit("levels.csv.gz", z, check)
    emit("rates.csv", t, check)
    emit("counts.csv", c, check)
    emit("within.csv", z[z.within & z.positive.gt(0)].copy(), check)
    print(
        STUDY,
        len(z),
        len(z[z.within]),
        t.iloc[0][
            ["drugs", "any_two", "first", "confirmation", "project_confirmation"]
        ].to_dict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    run(not parser.parse_args().write)
