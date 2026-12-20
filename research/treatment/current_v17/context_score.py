"""Compare archived forecasts with measured drug outcomes at matched cost."""

import argparse
from unittest.mock import patch

import numpy as np
import pandas as pd

import context_rank as r
from context_data import WIDE, D, publish


def observations():
    a = pd.read_csv(
        WIDE / "outcomes.csv",
        float_precision="round_trip",
        na_values=[""],
        keep_default_na=False,
    )
    if len(a) != r.COUNTS[D][0] or not a.key.is_unique:
        raise ValueError("Wrong tests")
    confirmed = r.evaluate.call(a, D)
    for k in ("outcome", "flag"):
        if not confirmed[k].equals(a[k]):
            raise ValueError("Changed assessment")
    for k in ("target", "slot"):
        np.testing.assert_allclose(
            confirmed[k], a[k], atol=1e-11, rtol=0, equal_nan=True
        )
    if D == "alz":
        t = pd.read_csv(WIDE / "first_calls.csv", keep_default_na=False, na_values=[""])
        first = t[t.direction.eq("A first")][
            ["key", "later", "first_measurement_margin"]
        ]
        a = a.merge(first, on="key", validate="1:1", how="left", indicator=True)
        if not a.pop("_merge").eq("both").all():
            raise ValueError("Missing calls")
    return a


def attach(x, a):
    y = x.merge(
        a.drop(columns="previous"),
        on=["key", "id", "family", "name"],
        how="left",
        validate="m:1",
        indicator=True,
    )
    if not y.pop("_merge").eq("both").all() or len(y) != len(x):
        raise ValueError("Unmatched outcomes")
    return y


def cmp_interval(q, table):
    # The old implementation performs paired whole-family draws on resolved
    # rows, conditional on the ranks. Use the predeclared new comparisons.
    with (
        patch.object(r.evaluate, "PRIME", r.MAIN),
        patch.object(r.evaluate, "COMPS", r.COMPS),
    ):
        raw = r.evaluate.paired(q, table)
    a = pd.DataFrame(raw)
    if set(a.reference) != set(r.COMPS + [r.inputs.MAIN]):
        raise ValueError("Missing comparison")
    return a


def decision(t, d):
    tab = t.set_index("rule", verify_integrity=True)
    main = tab.loc[r.MAIN]
    diff = d.set_index("reference", verify_integrity=True)
    tests = {
        "enough": main.hits_total >= 5,
        "two_families": main.hit_families >= 2,
        "more_hits": (main.hits > tab.loc[r.COMPS, "hits"]).all(),
        "better_precision": (diff.loc[r.COMPS, "low"] > 0).all(),
        "no_extra_flags": main["flags"] <= tab.loc["Chemistry", "flags"],
    }
    return {
        **{k: bool(v) for k, v in tests.items()},
        "retest": bool(all(tests.values())),
    }


def paired(t, ranked, panel):
    z = cmp_interval(ranked, panel)
    tab = t.set_index("rule")
    z["difference"] = tab.loc[r.MAIN, "ap"] - z.reference.map(tab.ap)
    z["extra_hits"] = tab.loc[r.MAIN, "hits"] - z.reference.map(tab.hits)
    return z


def links(primary):
    out = []
    for which in [r.COMBO, r.GEM, r.TARGET, r.REVERSE]:
        for a in [r.cd.MODEL]:
            x = primary[primary.rule.eq(which[a])].set_index("key")
            for b in (r.cd.DIRECT, r.cd.PROJ):
                y = primary[primary.rule.eq(which[b])].set_index("key").loc[x.index]
                if x["rank"].nunique() != len(x) or y["rank"].nunique() != len(x):
                    raise ValueError("Missing order")
                out.append(
                    {
                        "compared": which[a],
                        "vs": which[b],
                        "n": len(x),
                        "same_five": ((x["rank"] <= 5) & (y["rank"] <= 5)).sum(),
                        "median_rank_move": (x["rank"] - y["rank"]).abs().median(),
                        "correlation": x.score.corr(y.score, method="spearman"),
                    }
                )
    return pd.DataFrame(out)


def run(check):
    rankings = r.frozen()
    a = observations()
    t = attach(rankings, a)
    if D == "alz":
        # The earlier first measurement is an additional input at a higher cost.
        ref = t[t.pool.eq(r.NEAR) & t.fraction.eq(1) & t.rule.eq(r.MAIN)].copy()
        ref["score"] = ref.first_measurement_margin
        ref = ref.sort_values(["score", "key"], ascending=[False, True])
        ref["rank"] = np.arange(1, len(ref) + 1)
        ref["rule"] = "First measured test"
        t = pd.concat([t, ref], ignore_index=True)
    metrics = []
    diffs = []
    decision_rows = []
    for (pool, frac), group in t.groupby(["pool", "fraction"]):
        z, ranked = r.evaluate.summary(group, pool, frac)
        metrics.append(z)
        if frac == 1 and pool in (r.NEAR, "strict near"):
            h = paired(z, ranked, group)
            diffs.append(h.assign(pool=pool))
            decision_rows.append({"pool": pool, **decision(z, h)})
    full = t[t.fraction.eq(1) & t.pool.eq(r.NEAR)]
    chosen = full[full["rank"] <= 10].copy()
    selected = a[a.key.isin(full.key)][["id", "outcome"]].sort_values("id")
    if len(selected) != r.COUNTS[D][1]:
        raise ValueError("Roster changed")
    publish(r.ROUND / "outcomes.csv", selected, check)
    for f, u in [
        ("results", pd.concat(metrics, ignore_index=True)),
        ("intervals", pd.concat(diffs, ignore_index=True)),
        ("choices", chosen),
        ("changes", links(full)),
        ("decision", pd.DataFrame(decision_rows)),
    ]:
        publish(f + ".csv", u, check)
    print(D, decision_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
