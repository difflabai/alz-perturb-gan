"""Grade locked replays against the same independent-family controls as before."""

import argparse
import json

import pandas as pd

import ridge_rank as rr
from iteration_scope import local_imports, require_local
from ridge_rank import HERE, ORD, ROUND, SENS, SH, P, fit, it, old, save, stamp, table

with local_imports():
    import iteration_eval as reference
    from iteration_eval import ce, ev

require_local(rr, reference, ce, ev, ev.fm)


def swap_rules(q, swap):
    return q.assign(rule=q.rule.replace(swap))


def grade(t, w, z, c, name):
    swap = {name: it.PG, it.PG: name}
    scores, groups, counts = ce.grade(t, w, z.rename(columns=swap), swap_rules(c, swap))
    scores = swap_rules(scores, swap)
    groups = swap_rules(groups, swap)
    # The new calculation can never retrospectively promote a method.
    mapping = {
        name: old.FIX,
        old.FIX: name,
        name + SH: old.SHUFFLED,
        old.SHUFFLED: name + SH,
    }
    tests, decision = reference.decision(swap_rules(scores, mapping), True)
    tests = swap_rules(tests, mapping)
    decision.update(rule=name, tests=dict(zip(tests.rule, tests.met, strict=True)))
    if decision["advance"] or name + SH not in decision["tests"]:
        raise ValueError("Wrong comparison")
    return scores, groups, counts, tests, decision


def run(check):
    t, q, x, y, _, _ = fit.frozen()
    z, c = rr.verify(t)
    w = ce.familiar(t, ev.merged(t, q, x, y))
    outcomes = pd.DataFrame({"id": fit.old.identifier(t), "outcome": w.result})
    save(old.ROUND / "outcomes.csv", outcomes, True)
    keep = {}
    results = {}
    for name in (ORD, SENS):
        scores, groups, coverage, tests, decision = grade(t, w, z, c, name)
        for key, data in [("orders", scores), ("groups", groups), ("tests", tests)]:
            keep.setdefault(key, []).append(data.assign(comparison=name))
        results[name] = decision
        print(
            fit.D,
            name,
            decision["hits"],
            decision["unknown"],
            sum(decision["tests"].values()),
            flush=True,
        )
    ids = json.loads((ROUND / "picks.json").read_text())
    subset = c[c.rule.isin(ids)]
    chosen = subset.merge(
        w, on=["key", "fold"], how="left", validate="m:1", suffixes=("", "_source")
    )
    if len(chosen) != len(subset) or chosen.result.isna().any():
        raise ValueError("Missing test outcomes")
    common = [
        "rule",
        "subset",
        "fraction",
        "hits",
        "failed",
        "unknown",
        "hit_families",
        "order",
    ]
    left, right = keep["orders"]
    if not left[common].equals(right[common]):
        raise ValueError("Changing reference must preserve hits")
    registered = w.loc[
        w.familiar, ["key", "fold", "result", "previous", "phase4"]
    ].merge(
        z.loc[z.fraction.eq(1), ["key", "id", "fold", it.PG, old.FIX, ORD, SENS]],
        on=["key", "fold"],
        validate="1:1",
    )
    # Account for ordering changes separately from moved cutoffs.
    names = table(P / "membership.csv")
    names = names.merge(outcomes, on="id", how="left", validate="m:1")
    if names.outcome.isna().any():
        raise ValueError("Unmatched selection")
    evidence = {
        str(p.relative_to(HERE)): stamp(p)
        for p in [
            P / "lock.json",
            HERE / "ridge_eval.py",
            HERE / "iteration_eval.py",
            HERE / "component_eval.py",
            HERE / "recheck_eval.py",
            HERE / "family_metrics.py",
            fit.data.P / "orders.csv.gz",
            old.P / "orders.csv.gz",
        ]
    }
    for path, rows in [
        (ROUND / "outcomes.csv", outcomes),
        (P / "decision.json", {"results": results, "evidence": evidence}),
        (P / "changed_picks.csv", names),
        (P / "registered.csv", registered),
        (P / "subsets.csv", coverage),
        (P / "chosen.csv.gz", chosen),
    ]:
        save(path, rows, check)
    for k, pair in keep.items():
        save(
            P / (k + ".csv" + ("" if k == "tests" else ".gz")),
            pd.concat(pair, ignore_index=True),
            check,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
