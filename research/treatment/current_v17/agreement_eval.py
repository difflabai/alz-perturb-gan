"""Evaluate fixed fifth choices alongside the signed and earlier comparisons."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import agreement_fit as af
    from agreement_fit import HERE, MAIN, D, P, fit, it, save, sg, stamp, table
with local_imports():
    import signed_eval as se
    from signed_eval import ce, ev
require_local(af, fit, se, ce, ev, ev.fm)
CHECKS = [
    *se.CHECKS,
    af.RAW,
    af.INITIAL,
    af.SHUFFLED,
    *(af.slot(name) for name in sg.METHODS if name != it.PG),
    *(name + vote for name in sg.METHODS for vote in (" votes", " points")),
]


def compare(b):
    f = b[b.fraction.eq(1) & b.subset.eq("Full")].set_index(
        "rule", verify_integrity=True
    )
    u = f.loc[CHECKS].reset_index()
    if (
        len(set(CHECKS)) != 39
        or MAIN in CHECKS
        or not u.draws.eq(10000).all()
        or len(f) != 82
    ):
        raise ValueError("Unexpected methods")
    u["met"] = ce.meets(u)
    return u, {
        "proceed": bool(u.met.all()),
        "passed": int(u.met.sum()),
        "comparisons": len(u),
        "hits": int(f.at[MAIN, "hits"]),
        "unknown": int(f.at[MAIN, "unknown"]),
    }


def previous(b):
    old = table(fit.P / "orders.csv.gz")
    key = ["rule", "fraction", "subset"]
    fields = ["hits", "unknown", "failed", "hit_families", "budget", "order"]
    before = (
        old.assign(rule=old.rule.replace({it.PG: af.RAW}))
        .set_index(key)[fields]
        .sort_index()
    )
    now = (
        b[b.rule.isin(set(before.index.get_level_values(0)))]
        .set_index(key)[fields]
        .sort_index()
    )
    pd.testing.assert_frame_equal(before, now, check_exact=True)


def details(w, c):
    fields = [
        "key",
        "sid",
        "cid",
        "family",
        "label",
        "first",
        "revised",
        "result",
        "familiar",
        "phase4",
        "previous",
        "testname",
        "parent_name",
        *(str(x) + "_call" for x in ce.LATER),
    ]
    e = table(P / "additional.csv.gz")
    support = table(P / "support.csv")
    details = e.merge(w[fields + ["fold"]], on=["fold", "key"], validate="m:1")
    if len(e) != len(details) or not (details.prior > 5).all():
        raise ValueError("Wrong held compound")
    labels = ["fold", "fraction", "shuffled", "method"]
    sub = details[details.position.eq(1)].drop(columns=["previous"])
    chosen = support.merge(sub, on=labels, validate="1:1", how="left")
    if not (chosen.replaced == chosen.key.notna()).all() or not chosen.loc[
        chosen.replaced, "key"
    ].equals(chosen.loc[chosen.replaced, "now"]):
        raise ValueError("Extra test changed")
    before = w[["key", "sid", "result", "familiar"]].rename(
        columns=lambda a: "prior_" + a
    )
    chosen = chosen.merge(
        before, left_on="previous", right_on="prior_key", validate="m:1"
    )
    if len(chosen) != len(support):
        raise ValueError("Missing comparison")
    chosen["picked"] = np.where(chosen.replaced, chosen.result, chosen.prior_result)
    rows = []
    for (method, f, sh), part in chosen.groupby(["method", "fraction", "shuffled"]):
        a = part[part.replaced]
        label = af.SHUFFLED if sh else af.slot(method)
        prior = it.SHUFFLE if sh else af.RAW if method == it.PG else method

        def get(k, f=f):
            return c[c.fraction.eq(f) & c.rule.eq(k)].sort_values(["fold", "position"])

        x, y = get(prior), get(label)
        if not (
            x[x.position.lt(5)].key.tolist() == y[y.position.lt(5)].key.tolist()
            and x[x.position.eq(5)].key.tolist()
            == part.sort_values("fold").previous.tolist()
            and y[y.position.eq(5)].key.tolist()
            == part.sort_values("fold").now.tolist()
        ):
            raise ValueError("Wrong slot")
        rows.append(
            {
                "method": method,
                "fraction": f,
                "shuffled": sh,
                "changed": len(a),
                "spent": len(a),
                "open_slots": 4 - len(a),
                "passed": a.result.eq("pass").sum(),
                "unknown": a.result.eq("unknown").sum(),
                "failed": a.result.eq("fail").sum(),
                "earlier": a.prior_result.eq("pass").sum(),
                "earlier_open": a.prior_result.eq("unknown").sum(),
                "from_list": a.familiar.eq(True).sum(),
                "both": (a.result.eq("pass") & a["first"].eq("pass")).sum(),
                "two_seeds": a.seeds.eq(2).sum(),
                "multiple_rounds": a.rounds.gt(1).sum(),
            }
        )
    return details, chosen, pd.DataFrame(rows)


def run(check):
    t, q, x, y, z, c = af.frozen()
    w = ce.familiar(t, ev.merged(t, q, x, y))
    b, g, h = ce.grade(t, w, z, c)
    previous(b)
    tests, verdict = compare(b)
    data, slots, totals = details(w, c)
    picks = c.merge(w, on=["fold", "key"], validate="m:1")
    if len(picks) != len(c):
        raise ValueError("Missing outcome")
    for k, v in [
        ("orders.csv.gz", b),
        ("groups.csv.gz", g),
        ("subsets.csv", h),
        ("tests.csv", tests),
        ("chosen.csv.gz", picks),
        ("evidence.csv.gz", data),
        ("slots.csv", slots),
        ("spending.csv", totals),
    ]:
        save(P / k, v, check)
    verdict["sources"] = {
        str(p.relative_to(HERE)): stamp(p)
        for p in [
            P / "lock.json",
            fit.P / "decision.json",
            fit.P / "orders.csv.gz",
            HERE / "signed_eval.py",
            HERE / "agreement_eval.py",
        ]
    }
    save(P / "decision.json", verdict, check)
    labels = pd.DataFrame({"id": fit.old.identifier(t), "outcome": w.result})
    save(fit.ROUND / "outcomes.csv", labels, True)
    save(af.ROUND / "outcomes.csv", labels, check)
    print(D, verdict["hits"], verdict["unknown"], verdict["passed"], len(tests))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
