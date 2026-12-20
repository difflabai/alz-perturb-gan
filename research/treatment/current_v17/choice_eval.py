"""Diagnose held decisions. The ceilings here require the answers and cannot rank treatments."""

import argparse
import json

import numpy as np
import pandas as pd

from choice_replay import (
    BASE,
    METHODS,
    OUTPUTS,
    PER,
    PG,
    D,
    P,
    it,
    old,
    receipt,
    save,
    table,
)

PICKS = ["pick" + str(k + 1) for k in range(PER)]


def assess(q, t, y):
    idx = q[PICKS].to_numpy(int)
    if (
        not ((idx >= 0) & (idx < len(t))).all()
        or (np.diff(np.sort(idx, axis=1), axis=1) == 0).any()
    ):
        raise ValueError("Pick repeated or missing")
    if not np.all(t.fold.to_numpy()[idx] == q.fold.to_numpy()[:, None]):
        raise ValueError("Crossed held groups")
    values = y[idx]
    if not np.isin(values, ["pass", "fail", "unknown"]).all():
        raise ValueError("Unsupported outcome")
    return q.assign(
        credited=(values == "pass").sum(1),
        unclear=(values == "unknown").sum(1),
        members=[tuple(sorted(row)) for row in idx],
    )


def members(q):
    return set(q.members)


def trials(q):
    return set(q[PICKS].to_numpy().ravel())


def count(x, y):
    ii = np.array(sorted(x), int)
    return {
        "n": len(x),
        "passed": int((y[ii] == "pass").sum()),
        "unknown": int((y[ii] == "unknown").sum()),
    }


def describe(k, name, a, s, policies, y):
    f = a.drop_duplicates("weight_hash")
    both = pd.concat([s, a]).drop_duplicates("weight_hash")
    earned = both[both.hits_train.eq(both.hits_train.max())]
    winner = earned.sort_values("utility", ascending=False, kind="stable").iloc[0]
    if winner.utility != both.utility.max():
        raise ValueError("Training priority changed")
    best = policies.loc[(name, 0)]
    seeds = [policies.loc[(name, b)] for b in it.m.SEEDS] if name != BASE else [best]
    for b, v in zip(it.m.SEEDS if name != BASE else [0], seeds, strict=True):
        subset = both[both.seed.isin([0, b])]
        pick = subset.sort_values("utility", ascending=False, kind="stable").iloc[0]
        if pick.members != v.members:
            raise ValueError("Different training survivor")
    # A perfect selector choosing one sampled rule in this held fold is not a prediction.
    added = trials(f) - trials(s)
    previous = policies.loc[(BASE, 0)]
    additional = count(added, y)
    return {
        "fold": k,
        "method": name,
        "rules": len(a),
        "distinct_weights": len(f),
        "distinct_lists": len(members(f)),
        "new_lists": len(members(f) - members(s)),
        "ties": int(f.tie.sum()),
        "selected_compounds": len(trials(f)),
        "new_compounds": additional["n"],
        "new_passes": additional["passed"],
        "new_unresolved": additional["unknown"],
        "retained": int(a.retained.sum()),
        "won": int(a.top.sum()),
        "cut_changed": int(a.changed_by_projection.eq(True).sum()),
        "top_train": int(earned.hits_train.max()),
        "top_train_rules": len(earned),
        "top_train_lists": len(members(earned)),
        "top_train_best": int(earned.credited.max()),
        "top_train_worst": int(earned.credited.min()),
        "top_train_pair_winner": int(winner.credited),
        "held_max_single": int(f.credited.max()),
        "held_max_combined": int(both.credited.max()),
        "held_max_if_unresolved_pass": int((both.credited + both.unclear).max()),
        "held_min_combined": int(both.credited.min()),
        "held_mean": float(f.credited.mean()),
        "train_mean": float(f.hits_train.mean()),
        "seed_same": len({r.members for r in seeds}) == 1,
        "mean_is_seed": best.members in {r.members for r in seeds},
        "mean_is_new": best.members not in members(both),
        "mean_above_both": best.credited > max(r.credited for r in seeds),
        "mean_below_both": best.credited < min(r.credited for r in seeds),
        "mean_vs_best": best.credited - max(r.credited for r in seeds),
        "swapped": len(set(best.members) - set(previous.members)),
        "passes": int(best.credited),
        "unknown": int(best.unclear),
    }


def group(k, rules, policies, raw, y):
    rows = []
    kinds = []
    pairwise = []
    q = rules[rules.fold.eq(k)]
    s = q[q.method.eq(BASE)]
    if len(q) != 1024 or len(s) != 64 or q.idx.duplicated().any():
        raise ValueError("Missing candidates")
    b = policies[policies.fold.eq(k)].set_index(
        ["method", "seed"], verify_integrity=True
    )
    for name in [BASE, *METHODS]:
        a = q[q.method.eq(name)]
        if len(a) != (64 if name == BASE else 192):
            raise ValueError("Unequal budgets")
        rows.append(describe(k, name, a, s, b, y))
        if name == BASE:
            continue
        seen = members(s)
        seen_ids = trials(s)
        for number in range(1, 5):
            h = a[a["round"].eq(number)]
            if len(h) != 48:
                raise ValueError("Wrong round")
            new = members(h) - seen
            add = count(trials(h) - seen_ids, y)
            kinds.append(
                {
                    "fold": k,
                    "method": name,
                    "round": number,
                    "lists": len(members(h)),
                    "new_lists": len(new),
                    "new": add["n"],
                    "new_passes": add["passed"],
                    "new_unclear": add["unknown"],
                    "retained": int(h.retained.sum()),
                    "won": int(h.top.sum()),
                    "max_if_answers_known": int(h.credited.max()),
                }
            )
            seen |= members(h)
            seen_ids |= trials(h)
    for name in it.FEATURES:
        a = raw[raw.fold.eq(k) & raw.channel.eq(name)].set_index(
            "scale", verify_integrity=True
        )
        before, after = a.loc["raw"], a.loc["rank"]
        pairwise.append(
            {
                "channel": name,
                "fold": k,
                "n": before.n,
                "above": before.above,
                "below": before.below,
                "lost_distinct": before.distinct - after.distinct,
                "raw_tied": before.tie,
                "rank_tied": after.tie,
                "substituted": len(set(before.members) - set(after.members)),
                "raw_passes": before.credited,
                "rank_passes": after.credited,
                "raw_unknown": before.unclear,
                "rank_unknown": after.unclear,
            }
        )
    return rows, kinds, pairwise


def run(check):
    if receipt() != json.loads((P / "lock.json").read_text()):
        raise ValueError("Selections changed")
    t, _, _, a, _, prior = old.frozen()
    y = a.result.to_numpy()
    rr, s, raw, dom = [table(P / name) for name in OUTPUTS]
    rules, policies, base = [assess(v, t, y) for v in [rr, s, raw]]
    dom = dom.sort_values("idx")
    if not np.array_equal(dom.key, t.key) or not np.array_equal(
        dom.idx, np.arange(len(t))
    ):
        raise ValueError("Different compounds")
    if np.any(dom.beats < dom.strict) or np.any(
        dom.loc[
            dom.idx.isin(
                trials(rules) | trials(policies[policies.method.ne(it.SHUFFLE)])
            ),
            "beats",
        ]
        >= PER
    ):
        raise ValueError("Computed selection violates dominance")
    for row in policies.itertuples():
        if row.seed and row.method != PG:
            continue
        name = row.method + (" " + str(row.seed) if row.seed else "")
        b = prior[
            prior.fraction.eq(1) & prior.fold.eq(row.fold) & prior.rule.eq(name)
        ].sort_values("position")
        if b.key.to_list() != t.key.iloc[[getattr(row, n) for n in PICKS]].to_list():
            raise ValueError("Different locked pick")
    totals, progress, feature = [], [], []
    bygroup = []
    for k in range(4):
        b, h, ref = group(k, rules, policies, base, y)
        totals.extend(b)
        progress.extend(h)
        feature.extend(ref)
        i = dom.fold.eq(k)
        sub = rules[rules.fold.eq(k)]
        for name, mask in [
            ("All", i),
            ("Strictly excluded", dom.strict >= PER),
            ("Excluded with tie rule", dom.beats >= PER),
            ("Identical inputs", dom.identical > 0),
            ("Any starting rule", dom.idx.isin(trials(sub[sub.method.eq(BASE)]))),
            ("Any ParticleGAN proposal", dom.idx.isin(trials(sub[sub.method.eq(PG)]))),
            (
                "Any start or ParticleGAN proposal",
                dom.idx.isin(trials(sub[sub.method.isin([PG, BASE])])),
            ),
            ("Any tested rule", dom.idx.isin(trials(sub))),
            (
                "Chosen",
                dom.idx.isin(
                    trials(
                        policies[
                            policies.fold.eq(k)
                            & policies.method.eq(PG)
                            & policies.seed.eq(0)
                        ]
                    )
                ),
            ),
        ]:
            bygroup.append(
                dict(fold=k, subset=name, **count(dom.loc[i & mask, "idx"], y))
            )
    chosen = policies.drop(columns="members")
    for name, q in [
        ("diagnosis.csv", pd.DataFrame(totals)),
        ("rounds.csv", pd.DataFrame(progress)),
        ("transform.csv", pd.DataFrame(feature)),
        ("range.csv", pd.DataFrame(bygroup)),
        ("graded.csv", chosen),
    ]:
        save(P / name, q, check)
    print(D, len(t), len(totals), len(progress))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
