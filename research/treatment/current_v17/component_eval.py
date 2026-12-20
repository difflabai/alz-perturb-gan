"""Grade locked selections. Never train on or promote from the unresolved subset."""

import argparse

import numpy as np
import pandas as pd

import component_fit as fit
import recheck_eval as ev
from component_data import LATER, OPEN, YES, P
from component_search import (
    BASE,
    CENTER,
    COMBINED,
    FULL,
    JOINT,
    LOCAL,
    PG,
    RANDOM,
    SEPARATE,
)
from three_base import HERE, D, save, stamp, table
from three_fit import method

CHECKS = [
    fit.OLD,
    method(JOINT),
    method(COMBINED),
    method(SEPARATE),
    method(FULL),
    "First logistic",
    "Forest",
    "Joint First logistic",
    "Joint First forest",
    "Joint Full forest",
    "Product Full forest",
    "Stack logistic",
    BASE,
    RANDOM,
    LOCAL,
]
CENTERED = method(CENTER)


def meets(x):
    return (x.extra >= 2) & (x.gain_low > 0) & (x.extra_families >= 0) & (x.worst > 0)


def decision(q):
    a = q[q.subset.eq("Full") & q.fraction.eq(1)].set_index(
        "rule", verify_integrity=True
    )
    if (
        a.at[PG, "extra"]
        or a.at[PG, "worst"]
        or a.at[PG, "best"]
        or a.at[PG, "gain_low"]
    ):
        raise ValueError("Bad reference")
    v = a.loc[CHECKS].reset_index()
    v["met"] = meets(v)
    shift = a.loc[CENTERED]
    # All shared missing readings cancel in both directions.
    r = pd.Series(
        {
            "extra": -shift.extra,
            "gain_low": -shift.gain_high,
            "gain_high": -shift.gain_low,
            "extra_families": -shift.extra_families,
            "worst": -shift.best,
            "best": -shift.worst,
        }
    )
    return v, {
        "compare": PG,
        "advance": bool(v.met.all()),
        "required": CHECKS,
        "hits": int(a.at[PG, "hits"]),
        "unknown": int(a.at[PG, "unknown"]),
        "centered_against_original": {**r.to_dict(), "met": bool(meets(r))},
        "tests": {k: bool(m) for k, m in zip(v.rule, v.met, strict=True)},
    }


def familiar(t, x):
    u = ev.materials(t)
    columns = [
        "key",
        "sid",
        "cid",
        "phase4",
        "previous",
        "testname",
        "parent_name",
        "form",
        "updated_joint",
    ] + [str(k) + "_call" for k in LATER]
    q = u.loc[u.include, columns]
    w = x.merge(q, how="left", validate="1:1", on=["key", "sid", "cid"])
    if (
        not w.key.equals(x.key)
        or w.phase4.isna().any()
        or not np.array_equal(
            w.result,
            [
                ev.ids.calls.require(list(a))
                for a in w[columns[-len(LATER) :]].to_numpy()
            ],
        )
    ):
        raise ValueError("Missing or changed responses")
    w["familiar"] = w.phase4 | w.previous.notna()
    return w


def subset_counts(w, z):
    rows = []
    for k, keep in [
        ("Registry", w.phase4),
        ("Previous", w.previous.notna()),
        ("Either", w.familiar),
    ]:
        u = w[keep]
        groups = u.fold.value_counts().reindex(range(4), fill_value=0)
        rows.append(
            {
                "subset": k,
                "n": len(u),
                "families": u.family.nunique(),
                "positive": u.result.eq(YES).sum(),
                "unknown": u.result.eq(OPEN).sum(),
                "possible": groups.min() >= ev.K,
                **{"group" + str(j): int(m) for j, m in groups.items()},
            }
        )
        if groups.min() >= ev.K:
            raise ValueError("Large enough to grade this subset")
    study = z[z.fraction.eq(1)]
    r = w[w.familiar].merge(
        study[["key", "fold", PG, CENTERED, fit.OLD]],
        on=["key", "fold"],
        validate="1:1",
    )
    if set(r.key) != set(w.key[w.familiar]):
        raise ValueError("Incomplete coverage")
    return pd.DataFrame(rows), r


def diagnostics(z):
    q = table(P / "training.csv")
    q = q[q.fraction.eq(1) & q.method.eq(PG)]
    fields = [
        "spread",
        "example_spread",
        "distance",
        "nearest",
        "distinct",
        "accepted",
        "active",
    ]
    out = []
    for k, v in q.groupby("arm"):
        if (
            len(v) != 8
            or not v.completed.all()
            or not np.isfinite(v[fields].to_numpy(dtype=float)).all()
        ):
            raise ValueError("Missing proposals")
        rat = v[fields].mean().to_dict()
        out.append({"arm": k, "fits": len(v), "improved": int(v.accepted.sum()), **rat})
    return pd.DataFrame(out)


def grade(b, x, z, c):
    q, g, h = ev.grading(b, x, z, c)
    prev = table(ev.P / "orders.csv.gz")
    for src, dst in [(PG, fit.OLD), *((k, k) for k in fit.REFERENCE)]:
        cols = ["subset", "fraction", "hits", "unknown", "hit_families", "failed"]
        a = prev[prev.rule.eq(src)][cols].reset_index(drop=True)
        u = q[q.rule.eq(dst)][cols].reset_index(drop=True)
        if len(a) == 0 or not a.equals(u):
            raise ValueError(f"Reference changed for {src}")
    return q, g, h


def run(check):
    t, a, x, y, z, c = fit.frozen()
    w = familiar(t, ev.merged(t, a, x, y))
    u, r = subset_counts(w, z)
    b, g, h = grade(t, w, z, c)
    picks = c.merge(w, on=["key", "fold"], validate="m:1")
    if len(picks) != len(c) or picks.result.isna().any():
        raise ValueError("Lost selections")
    test, act = decision(b)
    act["evidence"] = {
        str(p.relative_to(HERE)): stamp(p)
        for p in [
            P / "lock.json",
            ev.P / "orders.csv.gz",
            HERE / "recheck_eval.py",
            HERE / "family_metrics.py",
            HERE / "component_eval.py",
        ]
    }
    out = pd.DataFrame({"id": fit.old.identifier(t), "outcome": w.result})
    for name, rows in [
        ("subsets.csv", pd.concat([h, u], ignore_index=True)),
        ("registered.csv", r),
        ("orders.csv.gz", b),
        ("groups.csv.gz", g),
        ("tests.csv", test),
        ("diagnostics.csv", diagnostics(z)),
        ("chosen.csv.gz", picks),
        ("decision.json", act),
        (fit.ROUND / "outcomes.csv", out),
    ]:
        save(P / name, rows, check)
    print(
        D,
        act["advance"],
        act["hits"],
        act["unknown"],
        act["centered_against_original"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
