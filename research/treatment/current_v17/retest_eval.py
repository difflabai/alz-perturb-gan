"""Check the frozen retest lists on separate plates and attach measured growth information."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import family_metrics as fm
import retest_fit as f
from retest_fit import (
    BASE,
    FRACTIONS,
    LOCAL,
    PG,
    RANDOM,
    ROUND,
    SEEDS,
    K,
    P,
    r,
    read,
    save,
)

B = 2000
SEED = 20122026
COMPARATORS = [BASE, RANDOM, LOCAL, "Ordering / " + PG, *f.p.FEATURES]


def data(t, cache):
    first, target, _ = f.reads.material(t, cache)
    cols = ["growth", "anchor", "panel", "A549", "lines"]
    info = read(r.OUT / "levels.csv.gz", r.LEVEL + cols)
    x = (
        t.drop(columns=["smiles"])
        .rename(columns={"rule": "identity_rule"})
        .merge(info, on=r.LEVEL, how="left", validate="1:1")
    )
    if (
        not np.array_equal(x.key, t.key)
        or not x.growth.isin(["clear", "warning", "unknown"]).all()
    ):
        raise ValueError("Coverage changed")
    cut = f.cutoff()
    x["first"] = first.direct
    x["later"] = target.direct
    x["weakest"] = target.min_direct
    x["hit"] = x.later > cut
    x["twice"] = x.hit & (x["first"] > cut)
    x["all_plates"] = x.twice & (x.weakest > cut)
    x["unbound"] = np.select(
        [x.peak.isna(), x.plausible], ["unresolved", "within"], default="above"
    )
    x["follow"] = x.all_plates & x.plausible & x.growth.eq("clear")
    # The later score is a cosine of the mean profile. Its value can be more
    # negative than every individual cosine. Audit the minimum on the actual rows.
    held = read(P / "plates.csv.gz")
    measured = read(r.OUT / "plates.csv.gz", r.PLATE + ["direct"])
    plate = held[r.PLATE + ["order"]].merge(
        measured, on=r.PLATE, validate="1:1", how="left"
    )
    if not np.isfinite(plate.direct).all():
        raise ValueError("Missing plate")
    np.testing.assert_allclose(
        plate.groupby("key").direct.min().loc[x.key], x.weakest, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        plate[plate.order.eq(1)].set_index("key").direct.loc[x.key],
        x["first"],
        rtol=0,
        atol=1e-12,
    )
    if not np.isfinite(
        x[["first", "later", "weakest"]]
    ).all().all() or not x.plausible.equals(x[r.DOSE].le(x.peak)):
        raise ValueError("Invalid results or exposure")
    return x


def groups(x, z, short, fraction, draws=B):
    q = z[z.fraction == fraction]
    labels = f.rules(q) if fraction == 1 else f.RULES
    scores = q[labels].to_numpy()
    if not np.array_equal(x.key, q.key):
        raise ValueError("Ordering changed")
    y = x.hit.to_numpy()
    detail, table, where, stats = fm.fixed(x, scores, x.later.to_numpy(), y, labels, K)
    fm.check_selected(x, labels, where, short[short.fraction == fraction])
    j = labels.index(PG)
    v = table.iloc[j]
    table = table.assign(
        additional=v.hits - table.hits,
        gain=v.correct - table.correct,
        **{
            field: x[field].to_numpy()[where].sum(0)
            for field in ["twice", "all_plates", "plausible", "follow"]
        },
    )

    def evaluate(key):
        return fm.uncertainty(
            x, y, stats, j, key, key == "series", draws, SEED, K
        ).add_prefix(key + "_")

    u = pd.concat([table, *[evaluate(field) for field in ("family", "series")]], axis=1)
    v = u.set_index("rule")
    u["seed_gain"] = u.hits < v.loc[SEEDS, "hits"].min()
    u["gain_rule"] = (
        (u.additional >= 2)
        & u.seed_gain
        & (u.family_correct_gain_low > 0)
        & (u.series_correct_gain_low > 0)
    )
    return u.assign(fraction=fraction), detail.assign(fraction=fraction)


def decision(table):
    v = table[table.fraction == 1].set_index("rule", verify_integrity=True)
    return {
        "credit": bool(v.loc[COMPARATORS, "gain_rule"].all()),
        "better": {
            k: bool(v.at[k, "gain_rule"])
            for k in [
                *COMPARATORS,
                f.RIDGE,
                f.EQUAL,
                "Average precision / " + PG,
                "Without profiles / " + PG,
                "Without generated / " + PG,
            ]
        },
    }


def run(cache, check):
    t, z, short = f.frozen()
    x = data(t, cache)
    summary, detail = [
        pd.concat(u, ignore_index=True)
        for u in zip(*(groups(x, z, short, k) for k in FRACTIONS), strict=True)
    ]
    sel = short.merge(x.drop(columns="fold"), on="key", validate="m:1")
    outcomes = pd.DataFrame(
        {"id": f.identifier(t), "outcome": np.where(x.hit, "pass", "fail")}
    )
    for field, value in [
        ("summary.csv", summary),
        ("held_groups.csv", detail),
        ("selected.csv.gz", sel),
        ("observed.csv.gz", x),
        ("decision.json", decision(summary)),
        (ROUND / "outcomes.csv", outcomes),
    ]:
        save(field, value, check)
    print(r.D, len(x), len(sel), decision(summary)["credit"], flush=True)
    print(
        summary.loc[
            (summary.fraction == 1)
            & summary.rule.isin(
                [
                    PG,
                    BASE,
                    RANDOM,
                    LOCAL,
                    "Direct",
                    "Ordering / " + PG,
                    f.RIDGE,
                    "Without profiles / " + PG,
                ]
            ),
            [
                "rule",
                "correct",
                "hits",
                "twice",
                "plausible",
                "follow",
                "family_correct_gain_low",
                "series_correct_gain_low",
            ],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cache", type=Path)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
