"""Compare the frozen forecasts against lower viable cell counts in microscopy."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import neural_rank as r
from neural_rank import COMPS, HERE, MAIN, NQ, SELECTIONS, publish


def align(q, raw):
    t = r.pick(raw, q.policy.iloc[0])
    a = q.merge(
        t[["plate", "id", "name", "key", "warning"]],
        on=["plate", "id", "name", "key"],
        how="left",
        validate="m:1",
        indicator=True,
    )
    if not a.pop("_merge").eq("both").all():
        raise ValueError("Label mismatch")
    return a


def precision(labels, weights=None):
    # The fixed ordering already breaks ties by the full chemical identity.
    if weights is None:
        weights = np.ones(len(labels))
    pos = weights * labels
    denom = weights.cumsum(-1)
    numer = pos.cumsum(-1)
    return ((numer / np.maximum(denom, 1)) * pos).sum(-1) / np.maximum(pos.sum(-1), 1)


def summarize(t):
    rows = []
    selection = {}
    for (which, f), x in t.groupby(["policy", "fraction"]):
        main = set(x[x.rule.eq(MAIN) & x["rank"].le(5)].id)
        if len(main) != 5:
            raise ValueError("Primary missing")
        for rule, v in x.groupby("rule"):
            v = v.sort_values("rank")
            z = v.iloc[:5]
            w = v.warning.to_numpy()
            if (
                len(v) != 77
                or not v.id.is_unique
                or not v.score.is_monotonic_decreasing
            ):
                raise ValueError("Missing or reordered test")
            selection[which, f, rule] = v
            rows.append(
                {
                    "policy": which,
                    "fraction": f,
                    "rule": rule,
                    "n": len(v),
                    "warnings": w.sum(),
                    "hits": w[:5].sum(),
                    "hits10": w[:10].sum(),
                    "ap": precision(w),
                    "warning_families": z[z.warning.eq(1)].family.nunique(),
                    "overlap": len(main & set(z.id)),
                    "constant": int(v.constant.astype(str).eq("True").sum())
                    if rule not in r.AUX
                    else np.nan,
                }
            )
    return pd.DataFrame(rows), selection


def comparison(selection):
    x = selection[SELECTIONS[0], 1, MAIN]
    families = pd.Index(sorted(set(x.family)))
    weights = np.random.default_rng(20122026).multinomial(
        len(families), np.full(len(families), 1 / len(families)), size=10000
    )
    covered = weights[:, families.get_indexer(x.family)] @ x.warning.to_numpy() > 0

    def distribution(t):
        j = families.get_indexer(t.family)
        if min(j) < 0 or set(x.key) != set(t.key):
            raise ValueError("Changed family")
        return precision(t.warning.to_numpy(), weights[covered][:, j])

    a = distribution(x)
    rows = []
    for rule in (*COMPS, *r.AUX):
        ref = selection[SELECTIONS[0], 1, rule]
        if (
            not x.set_index("key")
            .warning.sort_index()
            .equals(ref.set_index("key").warning.sort_index())
        ):
            raise ValueError("Outcomes changed")
        diff = a - distribution(ref)
        low, high = np.quantile(diff, [0.025, 0.975])
        rows.append(
            {
                "reference": rule,
                "draws": len(diff),
                "low": low,
                "high": high,
                "ap_difference": precision(x.warning.to_numpy())
                - precision(ref.warning.to_numpy()),
            }
        )
    return pd.DataFrame(rows)


def judge(scores, intervals):
    full = scores[scores.fraction.eq(1)]
    rows = []
    for rule in COMPS:

        def diff(policy, field, rule=rule):
            x = full[full.policy.eq(policy)].set_index("rule", verify_integrity=True)
            return x.at[MAIN, field] - x.at[rule, field]

        first = full[full.policy.eq(SELECTIONS[0]) & full.rule.eq(MAIN)].iloc[0]
        flags = {
            "gained": diff(SELECTIONS[0], "hits") > 0,
            "two_families": first.warning_families >= 2,
            "confirmed_precision": intervals.set_index(
                "reference", verify_integrity=True
            ).at[rule, "low"]
            > 0,
            "ten": diff(SELECTIONS[0], "hits10") >= 0,
            "other_plate": diff(SELECTIONS[1], "hits") >= 0
            and diff(SELECTIONS[1], "hits10") >= 0,
        }
        rows.append({"reference": rule, **flags, "passes": all(flags.values())})
    return pd.DataFrame(rows)


def counts(raw):
    result = []
    for which in SELECTIONS:
        v = r.pick(raw, which)
        for scope, t in [("all", v), ("matched", v[v.key.ne("")])]:
            f = r.after(t)
            for method, score in f.items():
                a = t.assign(score=score).sort_values(
                    ["score", "key", "id"], ascending=[False, True, True]
                )
                w = a.warning.to_numpy()
                threshold = 0.5 if method == r.AUX[-1] else np.log(2)
                high = a.score.to_numpy() > threshold
                tp = w[high].sum()
                result.append(
                    {
                        "policy": which,
                        "scope": scope,
                        "rule": method,
                        "n": len(w),
                        "warnings": w.sum(),
                        "hits": w[:5].sum(),
                        "hits10": w[:10].sum(),
                        "ap": precision(w),
                        "flagged": high.sum(),
                        "true_alarms": tp,
                        "false_alarms": high.sum() - tp,
                        "missed": w.sum() - tp,
                        "sensitivity": tp / w.sum(),
                        "false_positive_rate": (high.sum() - tp) / (len(w) - w.sum()),
                    }
                )
    return pd.DataFrame(result)


def signals(raw):
    t = r.read(HERE / "treated/neural_doses.csv")
    z = t[
        t.comparison.eq("common")
        & t.panel.eq("all")
        & t.controls.eq("shared")
        & t.method.eq("generated")
    ]
    out = z[
        [
            "plate",
            "drug",
            "inchikey",
            "low",
            "high",
            "well_low",
            "well_high",
            "every",
            "previous",
        ]
    ].rename(columns={"drug": "name", "inchikey": "key"})
    q = out.merge(
        raw, how="left", on=["plate", "name", "key"], validate="1:1", indicator=True
    )
    if not q.pop("_merge").eq("both").all() or len(q) != 63 or q.every.sum() != 6:
        raise ValueError("Wrong screen")
    return q


def score(path, check):
    q = r.frozen()
    raw = r.microscopy(path, r.raw_counts())
    exposure = raw[["plate", "id", "name", "warning"]].sort_values(["id", "plate"])
    t = pd.concat([align(a, raw) for _, a in q.groupby("policy")], ignore_index=True)
    scores, selection = summarize(t)
    interval = comparison(selection)
    tests = judge(scores, interval)
    a = selection[SELECTIONS[0], 1, MAIN]
    outcomes = (
        a[["display", "warning"]].rename(columns={"display": "id"}).sort_values("id")
    )
    outcomes["outcome"] = outcomes.pop("warning").map({1: "pass", 0: "fail"})
    publish(r.ROUND / "outcomes.csv", outcomes, check)
    for name, frame in [
        ("microscopy", exposure),
        ("choices", t[t.fraction.eq(1) & t["rank"].le(10)]),
        ("scores", scores),
        ("intervals", interval),
        ("comparisons", tests),
        ("counts", counts(raw)),
        ("repeats", signals(raw)),
    ]:
        publish(NQ / (name + ".csv"), frame, check)
    print("Passes every check?", tests.passes.all())
    print(
        scores[
            scores.policy.eq(SELECTIONS[0])
            & scores.fraction.eq(1)
            & scores.rule.isin([MAIN, *COMPS, *r.AUX])
        ][["rule", "hits", "hits10", "ap"]].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--check", action="store_true")
    arg = parser.parse_args()
    score(arg.source, arg.check)
