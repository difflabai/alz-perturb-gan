"""Score only precommitted selections. Keep repaired and ordinary results separate."""

import argparse

import numpy as np
import pandas as pd

import iteration_fit as fit
from iteration_fit import P, cf, it
from iteration_scope import local_imports, require_local

with local_imports():
    import component_eval as ce
    import iteration_precision as fix
    from component_eval import ev
    from three_base import HERE, save, stamp, table

require_local(fit, cf, fit.data, it, ce, ev, ev.fm, fix)
CHECKS = [
    it.ROUND1,
    it.FIXED,
    it.BASE,
    it.RANDOM,
    it.LOCAL,
    it.COV,
    fit.COMPONENT,
    cf.OLD,
    it.SHUFFLE,
    "First logistic",
    "Forest",
    "Joint Full forest",
    "Product Full forest",
    "Minimum Full forest",
    "Stack logistic",
]
CHANGE = {
    it.PG: fix.FIX,
    it.FIXED: fix.STATIC,
    it.SHUFFLE: fix.SHUFFLED,
    **{it.label(it.PG, r): fix.CHECK + str(r) for r in range(1, 4)},
    **{it.PG + " " + str(s): fix.FIX + " " + str(s) for s in it.m.SEEDS},
}
SWAP = {it.PG: fix.FIX, fix.FIX: it.PG}


def decision(b, repair):
    col = fix.FIX if repair else it.PG
    checks = [CHANGE.get(k, k) if repair else k for k in CHECKS]
    rows = b[b.subset.eq("Full") & b.fraction.eq(1)].set_index(
        "rule", verify_integrity=True
    )
    if any(
        rows.at[col, k]
        for k in [
            "extra",
            "worst",
            "best",
            "gain_low",
            "gain_high",
            "order_gain_low",
            "order_gain_high",
        ]
    ):
        raise ValueError("Wrong reference")
    v = rows.loc[checks].reset_index()
    v["met"] = ce.meets(v)
    if len(v) != 15 or len(set(checks)) != 15 or not v.draws.eq(10000).all():
        raise ValueError("Incomplete graded comparisons")
    return v, {
        "rule": col,
        "hits": int(rows.at[col, "hits"]),
        "unknown": int(rows.at[col, "unknown"]),
        "diagnostic": repair,
        "clears_all": bool(v.met.all()),
        "advance": bool(v.met.all() and not repair),
        "tests": dict(zip(v.rule, v.met, strict=True)),
    }


def training_summary(log):
    s = log.copy()
    s["success"] = s.draws.eq(it.SIZE)
    s["previous_hits"] = np.floor(s.before).astype(int)
    s["more"] = s.train_hits > s.previous_hits
    s["failed"] = ~s.success
    if (
        len(s) != 640
        or (s.failed & (s.improved | s.new_examples.ne(0))).any()
        or (s.best < s.before).any()
        or (s.draws % it.SIZE).any()
        or s.fitted.sum() != 224
    ):
        raise ValueError("Run count or retention error")
    return s.groupby(["fraction", "shuffled", "method", "round"], as_index=False).agg(
        searches=("seed", "size"),
        fits=("fitted", "sum"),
        failures=("failed", "sum"),
        draws=("draws", "sum"),
        improved=("improved", "sum"),
        more=("more", "sum"),
        start_hits=("previous_hits", "sum"),
        end_hits=("train_hits", "sum"),
        kept=("new_examples", "sum"),
        distinct=("distinct", "mean"),
        spread=("retained_spread", "mean"),
    )


def changed(a, b):
    if len(a) != 5 or len(b) != 5 or len(set(a)) != 5 or len(set(b)) != 5:
        raise ValueError("Need two complete groups")
    m = len(set(b) - set(a))
    return {
        "new": m,
        "changed": bool(m),
        "positions": int(np.sum(np.asarray(a) != np.asarray(b))),
    }


def changes(c):
    q = {
        (f, k, r): v.sort_values("position").key.to_list()
        for (f, k, r), v in c.groupby(["fraction", "fold", "rule"])
    }
    rows = []
    for f, k, r in q:
        if r == it.PG:
            for name in it.METHODS:
                before = it.BASE
                for j in range(1, 5):
                    after = it.label(name, j)
                    rows.append(
                        dict(
                            test="update",
                            method=name,
                            round=j,
                            before=before,
                            after=after,
                            fraction=f,
                            fold=k,
                            **changed(q[f, k, before], q[f, k, after]),
                        )
                    )
                    before = after
            for before, after in CHANGE.items():
                if before == it.SHUFFLE and f != 1:
                    continue
                rows.append(
                    dict(
                        test="repair",
                        method=before,
                        round=0,
                        before=before,
                        after=after,
                        fraction=f,
                        fold=k,
                        **changed(q[f, k, before], q[f, k, after]),
                    )
                )
    return pd.DataFrame(rows)


def diagnostic(t, w, z, c):
    # Hold the exact same selections fixed and change the bootstrap reference.
    m = c.assign(rule=c.rule.replace(SWAP))
    b, g, h = ce.grade(t, w, z.rename(columns=SWAP), m)
    return b.assign(rule=b.rule.replace(SWAP)), g.assign(rule=g.rule.replace(SWAP)), h


def paired(b, q):
    idx = ["subset", "fraction", "rule"]
    fixed = [
        "hits",
        "unknown",
        "failed",
        "hit_families",
        "revised_and_later",
        "order",
        "budget",
    ]
    a = b.set_index(idx, verify_integrity=True)
    v = q.set_index(idx, verify_integrity=True).loc[a.index]
    if not v[fixed].equals(a[fixed]):
        raise ValueError("A previous measurement changed")
    comp = table(fit.data.P / "orders.csv.gz")
    for name, rule in [(it.PG, fit.COMPONENT), (ce.CENTERED, it.ROUND1)]:
        prev = comp[comp.rule.eq(name) & comp.fraction.eq(1)].set_index("subset")
        rows = b[b.rule.eq(rule) & b.fraction.eq(1)].set_index("subset")
        if not prev[fixed].equals(rows[fixed]):
            raise ValueError("Earlier comparison drift")


def run(check):
    t, q, x, y, z, c = fit.frozen()
    z2, c2 = fix.verify(t, fit.old)
    w = ce.familiar(t, ev.merged(t, q, x, y))
    b, g, h = ce.grade(t, w, z, c)
    b2, g2, h2 = diagnostic(t, w, z2, c2)
    paired(b, b2)
    if not h.equals(h2):
        raise ValueError("Mismatched subsets")
    out = pd.DataFrame({"id": fit.old.identifier(t), "outcome": w.result})
    for repair, orders, groups, picks, scores, root, rd in [
        (False, b, g, c, z, P, fit.ROUND),
        (True, b2, g2, c2, z2, fix.P, fix.ROUND),
    ]:
        u, r = ce.subset_counts(w, scores.rename(columns={it.ROUND1: ce.CENTERED}))
        if repair:
            r = r.merge(
                scores.loc[scores.fraction.eq(1), ["key", "fold", fix.FIX]],
                on=["key", "fold"],
                validate="1:1",
            )
        chosen = picks.merge(w, on=["key", "fold"], validate="m:1")
        if len(chosen) != len(picks) or chosen.result.isna().any():
            raise ValueError("Lost outcomes")
        test, act = decision(orders, repair)
        act["evidence"] = {
            str(a.relative_to(HERE)): stamp(a)
            for a in [
                root / "lock.json",
                fit.data.P / "orders.csv.gz",
                HERE / "iteration_eval.py",
                HERE / "component_eval.py",
                HERE / "recheck_eval.py",
                HERE / "family_metrics.py",
            ]
        }
        for name, v in [
            ("orders.csv.gz", orders),
            ("groups.csv.gz", groups),
            ("chosen.csv.gz", chosen),
            ("subsets.csv", pd.concat([h, u], ignore_index=True)),
            ("registered.csv", r),
            ("tests.csv", test),
            ("decision.json", act),
            ("progress.csv", training_summary(table(root / "training.csv"))),
        ]:
            save(root / name, v, check)
        save(rd / "outcomes.csv", out, check)
        print(
            fit.D,
            act["rule"],
            act["hits"],
            act["unknown"],
            sum(act["tests"].values()),
            flush=True,
        )
    save(P / "changes.csv", changes(c2), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
