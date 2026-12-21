"""Score the family-held choices against the locked panel and count reachable drugs."""

import argparse
import json

import pandas as pd

import directions_rank as rank
from directions_rank import CHECKS, HERE, PG, ROUND, P, fit, it, rr, save, stamp, table
from iteration_scope import local_imports, require_local

with local_imports():
    import iteration_eval as reference
    from iteration_eval import ce, ev

require_local(rank, reference, ce, ev, ev.fm)


def swap(q):
    return q.assign(rule=q.rule.replace({PG: it.PG, it.PG: PG}))


def compare(scores):
    full = scores[scores.fraction.eq(1) & scores.subset.eq("Full")].set_index(
        "rule", verify_integrity=True
    )
    if any(
        full.at[PG, k]
        for k in [
            "extra",
            "extra_families",
            "worst",
            "best",
            "gain_low",
            "gain_high",
            "order_gain_low",
            "order_gain_high",
        ]
    ):
        raise ValueError("Wrong reference")
    tests = full.loc[CHECKS].reset_index()
    if (
        reference.CHECKS != rank.PREVIOUS
        or len(tests) != 22
        or tests.rule.nunique() != 22
        or not tests.draws.eq(10000).all()
    ):
        raise ValueError("Wrong method inventory")
    tests["met"] = ce.meets(tests)
    return tests, {
        "rule": PG,
        "hits": int(full.at[PG, "hits"]),
        "failed": int(full.at[PG, "failed"]),
        "unknown": int(full.at[PG, "unknown"]),
        "advance_to_independent_test": bool(tests.met.all()),
        "tests": dict(zip(tests.rule, tests.met, strict=True)),
    }


def assess(t, w, z, c):
    a, b, h = ce.grade(t, w, z.rename(columns={PG: it.PG, it.PG: PG}), swap(c))
    a, b = swap(a), swap(b)
    tests, decision = compare(a)
    return a, b, h, tests, decision


def covered(w, c, draws):
    reach = draws[draws.method.eq(PG) & draws.fraction.eq(1) & ~draws.shuffled]
    names = ["choice" + str(i + 1) for i in range(5)]
    seen = reach.melt(id_vars=["fold", "draw"], value_vars=names, value_name="key")
    if seen.duplicated(["fold", "draw", "key"]).any():
        raise ValueError("Repeated choices")
    counts = seen.groupby(["key", "fold"]).size().rename("times_proposed").reset_index()
    panel = w[
        [
            "key",
            "fold",
            "family",
            "phase4",
            "previous",
            "parent_name",
            "testname",
            "familiar",
            "result",
        ]
    ].copy()
    panel = panel.merge(counts, on=["key", "fold"], how="left", validate="1:1")
    if panel.times_proposed.sum() != len(seen):
        raise ValueError("Unknown or misplaced proposal")
    panel["times_proposed"] = panel.times_proposed.fillna(0).astype(int)
    for label, method in [
        ("chosen", PG),
        ("before", rr.ORD),
        ("untrained", rank.INIT),
        ("local", rank.RESAMPLE),
        ("gaussian", rank.GAUSS),
    ]:
        selected = c[c.rule.eq(method) & c.fraction.eq(1)]
        panel[label] = panel.key.isin(selected.key)
        if panel[label].sum() != 20:
            raise ValueError("Shortlist must contain 20 different compounds")
    return panel


def run(check):
    t, q, x, y, _, _ = fit.frozen()
    z, c = rank.verify(t)
    w = ce.familiar(t, ev.merged(t, q, x, y))
    outcomes = pd.DataFrame({"id": fit.old.identifier(t), "outcome": w.result})
    save(rr.ROUND / "outcomes.csv", outcomes, True)
    a, b, h, tests, decision = assess(t, w, z, c)
    prev = table(rr.P / "orders.csv.gz")
    prev = prev[prev.comparison.eq(rr.ORD)]
    cols = [
        "rule",
        "subset",
        "fraction",
        "hits",
        "failed",
        "unknown",
        "hit_families",
        "order",
    ]
    # Control values are invariant, paired intervals depend on the new reference.
    if (
        not a.loc[a.rule.isin(prev.rule), cols]
        .reset_index(drop=True)
        .equals(prev[cols].reset_index(drop=True))
    ):
        raise ValueError("Different results on the original choices")
    chosen = c[c.rule.isin(json.loads((ROUND / "picks.json").read_text()))]
    selected = chosen.merge(
        w, on=["key", "fold"], how="left", validate="m:1", suffixes=("", "_source")
    )
    if len(chosen) != len(selected) or selected.result.isna().any():
        raise ValueError("Unlinked outcomes")
    panel = covered(w, c, table(P / "reach.csv.gz"))
    decision["evidence"] = {
        str(p.relative_to(HERE)): stamp(p)
        for p in [
            P / "lock.json",
            HERE / "directions_eval.py",
            HERE / "iteration_eval.py",
            HERE / "component_eval.py",
            HERE / "recheck_eval.py",
            HERE / "family_metrics.py",
            rr.P / "orders.csv.gz",
        ]
    }
    for p, rows in [
        (P / "decision.json", decision),
        (P / "tests.csv", tests),
        (P / "orders.csv.gz", a),
        (P / "groups.csv.gz", b),
        (P / "subsets.csv", h),
        (P / "chosen.csv.gz", selected),
        (P / "reached.csv.gz", panel),
        (P / "registered.csv", panel[panel.familiar]),
        (ROUND / "outcomes.csv", outcomes),
    ]:
        save(p, rows, check)
    print(
        fit.D,
        decision["hits"],
        decision["failed"],
        decision["unknown"],
        sum(decision["tests"].values()),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
