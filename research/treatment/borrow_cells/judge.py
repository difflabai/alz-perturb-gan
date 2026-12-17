"""Compare locked predictions on identical compound sets. No fitted models here."""

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from freeze import verify
from outcomes import targets
from study import (
    ALL,
    BASE,
    DIRECT,
    EXTRA,
    GEN,
    HERE,
    MAIN,
    PRES,
    ROOT,
    SEEDS,
    SHUF,
    STUDY,
    K,
    modelname,
    read,
    save,
)


def interval(families, weights, seed=221217):
    # 10,000 n-out-of-n family bootstrap sums. The zeros also enter the draw.
    values = np.zeros(len(families), int)
    for i, family in enumerate(sorted(families)):
        values[i] = weights.get(family, 0)
    uq, n = np.unique(values, return_counts=True)
    sims = (
        np.random.default_rng(seed).multinomial(
            len(values), n / len(values), size=10_000
        )
        @ uq
    )
    runs = Counter({0: 1})
    for v in values[values != 0]:
        after = Counter()
        for k, c in runs.items():
            after[k + v] += c
            after[k - v] += c
        runs = after
    p = sum(c for k, c in runs.items() if abs(k) >= abs(values.sum())) / sum(
        runs.values()
    )
    lo, hi = np.quantile(sims, [0.025, 0.975])
    return int(np.count_nonzero(values)), lo, hi, p


def diff(first, second, known, families, complete):
    a, b = set(first), set(second)
    if len(a) != K or len(b) != K:
        raise ValueError("Unequal budget")
    net = Counter()
    for key in (a ^ b) & set(known):
        net[families[key]] += int(known[key]) * (1 if key in a else -1)
    delta = sum(net.values())
    lost = len(b - a - set(known))
    gained = len(a - b - set(known))
    out = {
        "shared": len(a & b),
        "difference": delta,
        "minimum": delta - lost,
        "maximum": delta + gained,
        "only_first_unknown": gained,
        "only_second_unknown": lost,
    }
    if complete:
        if not (a | b) <= set(known):
            raise ValueError("Selections do not share complete data")
        count, lower, upper, p = interval({families[key] for key in known}, net)
        out.update(nonzero_families=count, low95=lower, high95=upper, p=p)
    return out


def pairs():
    rows = [
        (EXTRA, j)
        for j in [
            BASE,
            PRES,
            SHUF,
            "Other cells",
            "Three neighbors",
            "Fingerprint",
            DIRECT,
            GEN,
        ]
    ]
    for seed in SEEDS:
        plus = modelname(MAIN, "with", seed)
        rows.extend(
            (plus, k)
            for k in [
                modelname(MAIN, "without", seed),
                EXTRA,
                BASE,
                "Other cells",
                "Three neighbors",
                "Fingerprint",
                DIRECT,
            ]
            + [
                modelname(j, "with", seed)
                for j in [
                    "Example mean",
                    "Unchanged",
                    "Random search",
                    "Gaussian search",
                    "Centered",
                    "Measured swap",
                ]
            ]
        )
    return rows


def precision(y, s):
    # Include all equal scores at their threshold.
    order = np.argsort(-s, kind="stable")
    last = np.r_[s[order][:-1] != s[order][1:], True]
    cum = np.cumsum(y[order])[last]
    if not cum[-1]:
        return np.nan
    return (np.diff(np.r_[0, cum]) @ (cum / np.flatnonzero(np.r_[False, last]))) / cum[
        -1
    ]


def evaluate(s, t, events, lists):
    s = s.set_index("key")
    table = []
    comparisons = []
    follow = []
    allorders = {}
    for scope, orders in lists.items():
        short = scope.split(" • ")[0]
        target = events[short]
        keys = sorted(k for k in target.index if scope == short or t.loc[k, "used"] > 0)
        outcomes = target.loc[keys]
        labels = outcomes.hit.to_dict()
        family = t.loc[keys, "family"].to_dict()
        hi = int(outcomes.hit.sum())
        y = outcomes.hit.to_numpy()
        ranks = rankdata(outcomes.score.to_numpy())
        for method, choices in orders.items():
            v = s.loc[keys, method].to_numpy()
            pos = np.argsort(-v, kind="stable")
            if not np.isfinite(v).all() or [keys[i] for i in pos[:K]] != choices:
                raise ValueError("Inconsistent ordering")
            hits = sum(labels[k] for k in choices)
            if scope == ALL:
                allorders[method] = [keys[i] for i in pos]
            table.append(
                {
                    "pool": scope,
                    "method": method,
                    "n": len(keys),
                    "families": len(set(family.values())),
                    "hits_in_pool": hi,
                    "budget": K,
                    "hits": hits,
                    "missed": hi - hits,
                    "hit_families": len({family[k] for k in choices if labels[k]}),
                    "available": int(t.loc[choices, "used"].gt(0).sum()),
                    "average_precision": precision(y, v),
                    "spearman": np.corrcoef(rankdata(v), ranks)[0, 1]
                    if np.ptp(v) and np.ptp(ranks)
                    else np.nan,
                    "drugs": "|".join(choices),
                    "signals": "|".join(t.loc[k, "name"] for k in choices if labels[k]),
                }
            )
        for ref, old in pairs():
            if ref in orders and old in orders:
                ans = diff(orders[ref], orders[old], labels, family, True)
                comparisons.append(dict(pool=scope, first=ref, second=old, **ans))
    for k, v in allorders.items():
        if k in [BASE, EXTRA, "Three neighbors", "Other cells"] or k.startswith(
            MAIN + " • "
        ):
            t["rank_" + k] = pd.Series({drug: i + 1 for i, drug in enumerate(v)})
    for scope, f in events.items():
        truth = f.hit.to_dict()
        for method, choices in lists[ALL].items():
            observed = [k for k in choices if k in truth]
            h = sum(truth[k] for k in observed)
            follow.append(
                {
                    "outcome": scope,
                    "method": method,
                    "hits": h,
                    "unknown": K - len(observed),
                    "maximum": h + K - len(observed),
                    "signals": "|".join(t.loc[k, "name"] for k in observed if truth[k]),
                }
            )
        for a, b in pairs():
            if a in lists[ALL] and b in lists[ALL] and scope != ALL:
                ans = diff(
                    lists[ALL][a], lists[ALL][b], truth, t.family.to_dict(), False
                )
                comparisons.append(
                    dict(pool=scope + " • original picks", first=a, second=b, **ans)
                )
    return pd.DataFrame(table), pd.DataFrame(comparisons), pd.DataFrame(follow)


def decisions(t):
    a = read(ROOT / "parent_levels/current.csv").set_index("key")
    t["prior_decision"] = a.result
    t["what_is_missing"] = a.missing_evidence
    if t.prior_decision.isna().any():
        raise ValueError("Omitted medicine")
    b = read(ROOT / "active_parent/plans.csv")
    b = (
        b[b.kept]
        .set_index("key")[["name", "support", "new_high", "new_low", "comparisons"]]
        .copy()
    )
    b["original_panel"] = b.index.isin(t.index)
    b["has_extra_profile_in_test"] = t.used.gt(0)
    b["ratio_high"] = 10 / b.new_high
    b["ratio_low"] = 10 / b.new_low
    b["rank_without"] = t["rank_" + BASE]
    b["rank_with"] = t["rank_" + EXTRA]
    if b.new_high.ge(10).any() or b.new_low.le(0).any():
        raise ValueError("Unexpected plan range")
    return b.reset_index()


def run(check):
    s = verify()
    t, events = targets()
    lists = json.loads((HERE / "lists.json").read_text())
    results, contrast, follow = evaluate(s, t, events, lists)
    plans = decisions(t)
    log = []
    for k, z in events.items():
        for state in ["all", "usable", "no usable measurement"]:
            w = (
                z
                if state == "all"
                else z.loc[(t.loc[z.index, "used"] > 0) == (state == "usable")]
            )
            if not len(w):
                continue
            log.append(
                {
                    "question": k,
                    "state": state,
                    "drugs": len(w),
                    "families": t.loc[w.index, "family"].nunique(),
                    "signals": w.hit.sum(),
                    "ranked": len(w) >= K,
                }
            )
    for f, frame in [
        ("outcomes.csv", t.reset_index()),
        ("methods.csv", results),
        ("differences.csv", contrast),
        ("follow.csv", follow),
        ("plans.csv", plans),
        ("coverage.csv", pd.DataFrame(log)),
    ]:
        save(frame, f, check)
    print(STUDY, len(results), len(contrast))
    print(
        contrast[contrast["first"].eq(EXTRA) & contrast["second"].eq(BASE)]
        .head(5)[["pool", "shared", "difference", "low95", "high95", "p"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
