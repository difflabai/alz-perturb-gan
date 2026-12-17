"""Evaluate frozen forecasts by drug, giving every possible next plate its turn."""

import argparse
import json

import numpy as np
import pandas as pd

from forecast import DIRECT, EARLY, FULL, PG, SHUFFLE, SIMPLE, SUB
from roster import HERE, ROW, STUDY, UNIT, cutoff, dump, read, sha, testing

FAVORITES = [
    DIRECT,
    SIMPLE,
    EARLY,
    FULL,
    SUB,
    PG + " / 22",
    PG + " / 251",
    PG + " measured / 22",
    PG + " measured / 251",
    SHUFFLE,
]
ALL = "All lab readings"
COMMON = "Common list"
HIGH = "10 µM"
LOW = "Below 10 µM"
BLOOD = "Within blood estimate"
ALL_POS = "Repeat all positives"
TEN = "Choose ten"
HALF = "Half of positives"


def load():
    lock = json.loads((HERE / "lock.json").read_text())
    if not all(sha(k) == v for k, v in lock["hashes"].items()):
        raise ValueError("changed forecasts or inputs")
    p = testing()
    q = read("forecasts.csv.gz")
    methods = read("models.csv").method.tolist()
    if q.columns.tolist() != [*ROW, "shuffled_key", *methods]:
        raise ValueError("order")
    t = p.merge(q, on=ROW, how="left", validate="1:1")
    if (
        not t[methods].notna().all(axis=1).eq(t.common).all()
        or len(q) != t.common.sum()
    ):
        raise ValueError("allocation")
    growth = read(
        "../equal_repeats/levels.csv.gz", usecols=[*UNIT, "growth", "free_peak_min_uM"]
    )
    t = t.merge(growth, on=UNIT, how="left", validate="m:1")
    if not t.pert_dose.le(t.free_peak_min_uM).eq(t.within).all():
        raise ValueError("peak")
    return t.sort_values([*UNIT, "rank", "rna_plate"], ignore_index=True), methods


def outcome(rows, cross):
    df = rows.copy()
    df["sq"] = df.direct**2
    df["hit"] = df.direct.gt(cutoff()).astype(int)
    df["one"] = 1
    cols = ["direct", "sq", "hit", "one"]
    total = df.groupby(UNIT)[cols].transform("sum")
    other = total - (
        df.groupby([*UNIT, "project"])[cols].transform("sum") if cross else df[cols]
    )
    ok = other.one.gt(0)
    z = df.loc[ok].copy()
    alt = other.loc[ok]
    z["next_mean"] = alt.direct / alt.one
    z["variance"] = (alt.sq / alt.one - z.next_mean**2).clip(lower=0)
    z["next_hit"] = alt.hit / alt.one
    z["pairs"] = alt.one.astype(int)
    z["weight"] = (
        z.pairs
        / z.groupby(UNIT).pairs.transform("sum")
        / z.groupby("key").pert_dose.transform("nunique")
    )
    return z


def count(z):
    def freq(x):
        return x.key.nunique()

    a = z.groupby(UNIT, as_index=False).agg(
        plates=("rna_plate", "size"),
        successes=("hit", "sum"),
        projects=("project", "nunique"),
        growth=("growth", "first"),
        two=("next_hit", "max"),
    )
    both = z[z.hit.eq(1) & z.next_hit.gt(0)].drop_duplicates(UNIT)
    return {
        "drugs": freq(z),
        "families": z.family.nunique(),
        "levels": len(a),
        "observations": len(z),
        "draws": int(z.pairs.sum()),
        "one_positive": freq(a[a.successes > 0]),
        "two_positive": freq(both),
        "two_levels": len(both),
        "clear": freq(both[both.growth.eq("clear")]),
        "warning": freq(both[both.growth.eq("warning")]),
        "unknown": freq(both[~both.growth.isin(["clear", "warning"])]),
        "movable": int((z.common & z.shuffled_key.ne(z.key)).sum()),
        "one_probability": (z.weight * z.hit).sum() / max(1, freq(z)),
        "two_probability": (z.weight * z.hit * z.next_hit).sum() / max(1, freq(z)),
        "repeat_probability": (z.weight * z.hit * z.next_hit).sum()
        / (z.weight * z.hit).sum()
        if z.hit.sum()
        else np.nan,
    }


def losses(z, methods):
    result = (z[methods].sub(z.next_mean, axis=0) ** 2).add(z.variance, axis=0)
    losses = result.mul(z.weight, axis=0).groupby(z.key).sum()
    drug = (
        z.drop_duplicates("key").set_index("key").loc[losses.index, ["name", "family"]]
    )
    return pd.concat([drug, losses], axis=1).reset_index()


def contrast(d, methods):
    g = d.groupby("family")
    a = g[methods].sum().to_numpy()
    b = g.size().to_numpy()
    count = len(b)
    rng = np.random.default_rng(6217)
    idx = rng.integers(0, count, (5000, count))
    freq = np.bincount(
        (idx + np.arange(len(idx))[:, None] * count).ravel(), minlength=len(idx) * count
    ).reshape(len(idx), count)
    sample = (freq @ a) / (freq @ b)[:, None]
    est = d[methods].mean().to_numpy()
    t = pd.DataFrame({"method": methods, "mse": est, "rmse": np.sqrt(est)})
    for col, ref in [
        ("simple", SIMPLE),
        ("full", FULL),
        ("raw", DIRECT),
        ("prior", EARLY),
    ]:
        j = methods.index(ref)
        lo, hi = np.percentile(sample - sample[:, [j]], [2.5, 97.5], axis=0)
        t["delta_" + col] = est - est[j]
        t["low_" + col] = lo
        t["high_" + col] = hi
        t["reduction_" + col] = 1 - est / est[j]
    return t


def pair(z, cross):
    # z is ordered by the precommitted hash. Keep the earliest eligible plate,
    # then the earliest different plate from an allowed project.
    top = z.drop_duplicates(UNIT)
    trial = z.merge(
        top[[*UNIT, "rna_plate", "project"]].rename(
            columns={"rna_plate": "first_plate", "project": "first_project"}
        ),
        on=UNIT,
        validate="m:1",
    )
    valid = (
        trial.project.ne(trial.first_project)
        if cross
        else trial.rna_plate.ne(trial.first_plate)
    )
    nxt = trial[valid].drop_duplicates(UNIT)
    cols = ["rna_plate", "project", "direct", "hit"]
    out = top.merge(
        nxt[[*UNIT, *cols]].rename(columns={k: "second_" + k for k in cols}),
        on=UNIT,
        validate="1:1",
    )
    if len(out) != len(top) or out.rna_plate.eq(out.second_rna_plate).any():
        raise ValueError("invalid repeat")
    return (
        out.sort_values(["key", "pert_dose"], ascending=[True, False])
        .drop_duplicates("key")
        .copy()
    )


def budget(p, methods, tag):
    yes = p[p.hit.eq(1)]
    pos = yes.second_hit.sum()
    summary = []
    choices = []

    def record(v, plan, rule):
        hits = v[v.hit.eq(1) & v.second_hit.eq(1)]
        summary.append(
            dict(
                **tag,
                policy=plan,
                method=rule,
                pool=len(p),
                positive_first=len(yes),
                possible=pos,
                tests=len(v),
                first=v.hit.sum(),
                second=v.second_hit.sum(),
                both=len(hits),
                missed=pos - len(hits),
                clear=hits.growth.eq("clear").sum(),
                warning=hits.growth.eq("warning").sum(),
                unknown=(~hits.growth.isin(["clear", "warning"])).sum(),
            )
        )
        if rule in FAVORITES or rule == ALL_POS:
            base = v[
                [
                    "key",
                    "name",
                    "pert_dose",
                    "family",
                    "rna_plate",
                    "direct",
                    "hit",
                    "second_rna_plate",
                    "second_direct",
                    "second_hit",
                    "project",
                    "second_project",
                    "growth",
                    "free_peak_min_uM",
                ]
            ].copy()
            choices.append(
                base.assign(**tag, policy=plan, method=rule, order=range(1, len(v) + 1))
            )

    record(yes, "All positives", ALL_POS)
    for rule in methods:
        order = p.sort_values([rule, "key"], ascending=[False, True])
        record(order.head(10), TEN, rule)
        record(order[order.hit.eq(1)].head((len(yes) + 1) // 2), HALF, rule)
    return summary, choices


def run(check):
    data, methods = load()
    coverage = []
    metrics = []
    details = []
    rounds = []
    picks = []
    pairs = []
    for set_name, x in [(COMMON, data[data.common]), (ALL, data)]:
        for panel, subset in [
            (HIGH, x[x.pert_dose.eq(10)]),
            (LOW, x[x.pert_dose.lt(10)]),
            (BLOOD, x[x.within]),
        ]:
            for cross in (False, True):
                tag = {"roster": set_name, "panel": panel, "cross": int(cross)}
                z = outcome(subset, cross)
                coverage.append(dict(**tag, **count(z)))
                if not len(z):
                    continue
                np.testing.assert_allclose(z.groupby("key").weight.sum(), 1.0)
                if set_name == COMMON:
                    m = methods
                else:
                    z[DIRECT] = z.direct
                    m = [DIRECT]
                d = losses(z, m)
                if set_name == COMMON:
                    metrics.append(
                        contrast(d, m).assign(
                            **tag, families=z.family.nunique(), drugs=z.key.nunique()
                        )
                    )
                    details.append(d.assign(**tag))
                if panel != LOW:
                    fixed = pair(z, cross)
                    a, b = budget(fixed, m, tag)
                    rounds += a
                    picks += b
                    pairs.append(
                        fixed[
                            [
                                "key",
                                "family",
                                "name",
                                "pert_dose",
                                "rna_plate",
                                "project",
                                "direct",
                                "hit",
                                "second_rna_plate",
                                "second_project",
                                "second_direct",
                                "second_hit",
                                "growth",
                                "free_peak_min_uM",
                            ]
                        ].assign(**tag)
                    )
    for file, v in [
        ("coverage.csv", pd.DataFrame(coverage)),
        ("metrics.csv", pd.concat(metrics)),
        ("losses.csv.gz", pd.concat(details)),
        ("budget.csv", pd.DataFrame(rounds)),
        ("selections.csv.gz", pd.concat(picks)),
        ("fixed.csv.gz", pd.concat(pairs)),
    ]:
        dump(file, v, check)
    print(STUDY, cutoff(), len(rounds), "decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
