"""Inspect the signed search only after locking the held orders."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import signed_fit as fit
    from signed_fit import HERE, D, P, it, save, sg, stamp, table
with local_imports():
    import iteration_eval as original
    from iteration_eval import ce, ev
with local_imports():
    import choice_eval as audit
require_local(fit, sg, original, audit, it, ce, ev, ev.fm)
CHECKS = [*original.CHECKS, *fit.HISTORY.values()]


def decision(b):
    rows = b.loc[b.fraction.eq(1) & b.subset.eq("Full")].set_index(
        "rule", verify_integrity=True
    )
    for key in ("extra", "extra_families", "gain_high", "gain_low", "worst", "best"):
        if rows.at[it.PG, key] != 0:
            raise ValueError("Different reference")
    v = rows.loc[CHECKS].reset_index()
    if (
        len(set(CHECKS)) != 22
        or len(v) != 22
        or not v.draws.eq(10000).all()
        or it.PG in CHECKS
    ):
        raise ValueError("Wrong comparator roster")
    v["met"] = ce.meets(v)
    return v, {
        "hits": int(rows.at[it.PG, "hits"]),
        "unknown": int(rows.at[it.PG, "unknown"]),
        "passing_families": int(rows.at[it.PG, "hit_families"]),
        "tests": dict(zip(v.rule, v.met, strict=True)),
        "proceed": bool(v.met.all()),
    }


def previous(b):
    ref = table(fit.prev.P / "orders.csv.gz")
    a = ["subset", "fraction"]
    fields = ["hits", "unknown", "failed", "hit_families", "budget", "order"]
    for k in fit.REF + [it.BASE, it.ELITE]:
        old = ref[ref.rule.eq(k)].set_index(a)[fields].sort_index()
        new = b[b.rule.eq(fit.HISTORY.get(k, k))].set_index(a)[fields].sort_index()
        pd.testing.assert_frame_equal(old, new, check_exact=True)


def progress(t):
    f = t.assign(
        fail=t.proposals.eq(0),
        new=t.method.eq(it.PG) & t["round"].gt(1),
        before_n=np.floor(t.before).astype(int),
        after_n=np.floor(t.best).astype(int),
    )
    if (
        len(f) != 640
        or int(f.fit.sum()) != 224
        or int(f.new.sum()) != 96
        or not f.proposals.isin([0, it.SIZE]).all()
        or (f.best < f.before).any()
        or (f.fail & (f.retained.gt(0) | f.improved)).any()
        or not f.negative.between(-1e-9, 1 + 1e-9).all()
        or not f.more.eq(f.after_n.gt(f.before_n)).all()
    ):
        raise ValueError("Unexpected training or selection")
    return f.groupby(["fraction", "shuffled", "method", "round"], as_index=False).agg(
        fits=("fit", "sum"),
        new_fits=("new", "sum"),
        failures=("fail", "sum"),
        proposed=("proposals", "sum"),
        retained=("retained", "sum"),
        different_weights=("distinct", "mean"),
        better=("improved", "sum"),
        extra_hit=("more", "sum"),
        start=("before_n", "sum"),
        end=("after_n", "sum"),
        negative=("negative", "mean"),
    )


def check_first(p, base):
    for k in range(4):
        u = p[p.fold.eq(k) & p.method.eq(it.BASE)]
        w = base[base.fold.eq(k) & base.method.eq(it.BASE)]
        if len(u) != 64 or len(w) != len(u):
            raise ValueError("Starting rule count")
        np.testing.assert_array_equal(u[audit.PICKS], w[audit.PICKS])
        a = p[p.fold.eq(k) & p["round"].eq(1)]
        m = a[a.method == it.PG]
        b = a[a.method == it.FIXED]
        np.testing.assert_array_equal(m.digest, b.digest)
        np.testing.assert_array_equal(m[audit.PICKS], b[audit.PICKS])


def diversity(t, w, c, train):
    p = table(P / "proposals.csv.gz")
    if p.duplicated(
        ["fold", "fraction", "shuffled", "seed", "method", "round", "draw"]
    ).any():
        raise ValueError("Duplicate proposal")
    if (
        not p.negative.between(-1e-9, 1 + 1e-9).all()
        or not p.active.between(1, 16).all()
    ):
        raise ValueError("Invalid vector")
    p = p[p.fraction.eq(1) & ~p.shuffled]
    base = table(audit.P / "rules.csv.gz")
    dom = table(audit.P / "dominance.csv.gz")
    check_first(p, base)
    if (
        not np.array_equal(t.key.iloc[dom.idx], dom.key)
        or len(dom) != len(t)
        or not dom.idx.is_unique
    ):
        raise ValueError("Wrong keys")
    if not t.key.equals(w.key) or not t.key.is_unique:
        raise ValueError("Unknown label")
    blocked = set(dom[dom.strict >= sg.PER].idx)
    y = w.result.to_numpy()
    choice = table(P / "weights.csv.gz")
    neg = choice[choice.fraction.eq(1) & ~choice.shuffled].copy()
    neg["negative"] = -np.minimum(0, neg.weight)
    amount = neg.groupby(["rule", "fold"]).negative.sum()
    moves = []
    records = []
    for k in range(4):
        u = audit.assess(p[p.fold.eq(k)].copy(), t, y)
        common = u[u.method.eq(it.BASE)]
        original_set = audit.trials(common)
        if original_set & blocked:
            raise ValueError("Original selection error")
        selected = c[c.fraction.eq(1) & c.fold.eq(k)]
        old = base[base.fold.eq(k)]
        old_pg = audit.trials(old[old.method.eq(it.PG)])
        init = set(t.index[t.key.isin(selected.key[selected.rule.eq(it.BASE)])])
        for method in sg.METHODS:
            selected_last = init
            for num in range(1, 5):
                v = u[u.method.eq(method) & u["round"].eq(num)]
                kname = it.label(method, num)
                ct = train[
                    (train.method == method)
                    & (train["round"] == num)
                    & train.fraction.eq(1)
                    & ~train.shuffled
                    & train.fold.eq(k)
                ]
                if len(ct) != 2 or len(v) != ct.proposals.sum():
                    raise ValueError("Draw totals")
                subtotal = u[u.method.eq(method) & u["round"].le(num)]
                tested = audit.trials(subtotal)
                added = tested - original_set
                chosen = set(t.index[t.key.isin(selected.key[selected.rule.eq(kname)])])
                if (
                    len(chosen) != sg.PER
                    or not (t.fold.iloc[sorted(chosen)] == k).all()
                ):
                    raise ValueError("Incomplete choices")
                novel = chosen - original_set
                detail = {"fold": k, "method": method, "round": num}
                records.append(
                    dict(
                        **detail,
                        negative=amount.loc[kname, k],
                        mean_proposal_negative=v.negative.mean(),
                        draws=len(v),
                        unique_vectors=v.digest.nunique(),
                        distinct_lists=len(audit.members(v)),
                        new_lists=len(audit.members(v) - audit.members(common)),
                        start_compounds=len(original_set),
                        seen=len(tested),
                        added=len(added),
                        added_hits=audit.count(added, y)["passed"],
                        added_open=audit.count(added, y)["unknown"],
                        also_new_to_positive=len(added - old_pg),
                        added_blocked=len(added & blocked),
                        added_blocked_hits=audit.count(added & blocked, y)["passed"],
                        changed=len(chosen - selected_last),
                        chosen_new=len(novel),
                        chosen_new_hits=audit.count(novel, y)["passed"],
                        chosen_new_open=audit.count(novel, y)["unknown"],
                        selected=audit.count(chosen, y)["passed"],
                        unknown=audit.count(chosen, y)["unknown"],
                    )
                )
                for idx in sorted(added | novel):
                    moves.append(
                        dict(
                            **detail,
                            idx=idx,
                            key=t.key.iloc[idx],
                            result=y[idx],
                            proposed=idx in added,
                            chosen=idx in novel,
                            positive_proposal=idx in old_pg,
                            blocked=idx in blocked,
                        )
                    )
                selected_last = chosen
    if len(records) != 80:
        raise ValueError("Missing search")
    return pd.DataFrame(records), pd.DataFrame(
        moves,
        columns=[
            "fold",
            "method",
            "round",
            "idx",
            "key",
            "result",
            "proposed",
            "chosen",
            "positive_proposal",
            "blocked",
        ],
    )


def run(check):
    t, q, x, y, z, c = fit.frozen()
    w = ce.familiar(t, ev.merged(t, q, x, y))
    b, g, h = ce.grade(t, w, z, c)
    previous(b)
    v, act = decision(b)
    u, reg = ce.subset_counts(w, z.rename(columns={it.ROUND1: ce.CENTERED}))
    train = table(P / "training.csv")
    stats = progress(train)
    groups, added = diversity(t, w, c, train)
    picks = c.merge(w, on=["key", "fold"], validate="m:1")
    if len(picks) != len(c) or picks.result.isna().any():
        raise ValueError("Lost outcome")
    act["evidence"] = {
        str(a.relative_to(HERE)): stamp(a)
        for a in [
            P / "lock.json",
            fit.prev.P / "orders.csv.gz",
            audit.P / "rules.csv.gz",
            audit.P / "dominance.csv.gz",
            *[
                HERE / n
                for n in (
                    "iteration_eval.py",
                    "choice_eval.py",
                    "component_eval.py",
                    "recheck_eval.py",
                    "family_metrics.py",
                )
            ],
        ]
    }
    for name, out in [
        ("orders.csv.gz", b),
        ("groups.csv.gz", g),
        ("chosen.csv.gz", picks),
        ("subsets.csv", pd.concat([h, u], ignore_index=True)),
        ("registered.csv", reg),
        ("decision.json", act),
        ("tests.csv", v),
        ("progress.csv", stats),
        ("diversity.csv", groups),
        ("additional.csv.gz", added),
    ]:
        save(P / name, out, check)
    labels = pd.DataFrame({"id": fit.old.identifier(t), "outcome": w.result})
    save(fit.prev.ROUND / "outcomes.csv", labels, True)
    save(fit.ROUND / "outcomes.csv", labels, check)
    print(D, act["hits"], act["unknown"], int(v.met.sum()), len(v))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
