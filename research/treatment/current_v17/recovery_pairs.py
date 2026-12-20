"""Compare original lists twice, keeping the first and second trial distinct."""

import argparse
import json

import numpy as np
import pandas as pd

import recovery as r
from recovery import ARCHIVE, HERE, K, P, read, save

MAIN = {"structure": "gene_generated", "target": "generated"}
DIRECT = {"structure": "gene_direct", "target": "direct"}
N_BOOT = 5000
YES, NO, OPEN = "pass", "fail", "unknown"


def studies(t):
    if t.trial.duplicated().any() or not t.outcome.isin([YES, NO, OPEN]).all():
        raise ValueError("Use one preselected measure per trial")
    a = t.sort_values(["enrolled", "trial"], ascending=[False, True], ignore_index=True)
    if (
        a.parent.isna().any()
        or a.trial.isna().any()
        or not np.isfinite(a.enrolled).all()
        or (a.enrolled <= 0).any()
    ):
        raise ValueError("Missing drug or study identity")
    a["identity"] = a.parent.where(a.parent.ne("unresolved"), a.trial)
    a["sequence"] = a.groupby("identity").cumcount() + 1
    if not a.selected.eq(a.sequence.eq(1)).all():
        raise ValueError("Wrong first trial")
    return a


def both(a, b):
    if not {a, b}.issubset({OPEN, NO, YES}):
        raise ValueError("Invalid outcome")
    if NO in (a, b):
        return NO
    return YES if a == b == YES else OPEN


def big(test, size):
    if test == NO or test == YES and size == "no":
        return NO
    return YES if test == YES and size == "yes" else OPEN


def pairs(t):
    first = t[t.sequence.eq(1)].set_index("identity", verify_integrity=True)
    second = t[t.sequence.eq(2)].set_index("identity", verify_integrity=True)
    rows = []
    for i, a in first.iterrows():
        b = second.loc[i] if i in second.index else None
        y = a.outcome
        z = b.outcome if b is not None else OPEN
        u = big(y, a.larger)
        v = big(z, b.larger) if b is not None else OPEN
        status = (
            "missing repeat"
            if b is None
            else "both pass"
            if both(y, z) == YES
            else "at least one miss"
            if both(y, z) == NO
            else "unresolved pair"
        )
        if b is not None and (
            a.parent != b.parent or a.trial == b.trial or a.parent == "unresolved"
        ):
            raise ValueError("Unrelated trials")
        rows.append(
            {
                "parent": a.parent,
                "drug": a.drug,
                "trial": a.trial,
                "second_trial": "" if b is None else b.trial,
                "studies": int(t.identity.eq(i).sum()),
                "reported": y,
                "larger": u,
                "repeat": z,
                "second_present": b is not None,
                "pair_status": status,
                "two_passes": both(y, z),
                "two_larger": both(u, v),
                "observed_pair": both(y, z) if b is not None else OPEN,
                "first_safety_flag": pd.notna(a.safety_review),
                "repeat_safety_flag": pd.notna(b.safety_review)
                if b is not None
                else None,
                "first_safety_gap": pd.notna(a.missing_safety),
                "repeat_safety_gap": pd.notna(b.missing_safety)
                if b is not None
                else None,
                "known_test_after_gap": (y == OPEN and z != OPEN),
                "large_scenario": NO
                if u == OPEN and a.range_vs_threshold == "below"
                else u,
                "repeat_without_late_analysis": both(
                    y, OPEN if b is not None and b.trial == "NCT04456673" else z
                ),
                "safety_flag": (
                    pd.notna(a.safety_review)
                    or (b is not None and pd.notna(b.safety_review))
                ),
                "safety_gap": (
                    pd.notna(a.missing_safety)
                    or b is None
                    or pd.notna(b.missing_safety)
                ),
                "interval": a.reading,
                "repeat_interval": "" if b is None else b.reading,
                "first_units": a.unit,
                "second_units": "" if b is None else b.unit,
                "first_visit": a.reported,
                "second_visit": "" if b is None else b.reported,
            }
        )
    return pd.DataFrame(rows).astype(
        {"repeat_safety_flag": "boolean", "repeat_safety_gap": "boolean"}
    )


def weights(target_sets, n=N_BOOT):
    # Same transitive family definition and multinomial draws as the original analysis.
    labels = np.arange(len(target_sets))
    seen = {}
    for i, v in enumerate(target_sets):
        for target in sorted(v):
            if target in seen:
                labels[labels == labels[i]] = labels[seen[target]]
            seen[target] = i
    groups, idx = np.unique(labels, return_inverse=True)
    a = np.random.default_rng(20261224).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=n
    )
    return a[:, idx], len(groups), idx


def compare(x, y, u, b):
    if not np.isin(x, [-1, 0, 1]).all() or x.sum() != 0 or (y & u).any():
        raise ValueError("Unbalanced lists or overlapping labels")
    hit = x @ y
    res = b @ (x * y)
    low, high = np.quantile(res, [0.025, 0.975])
    return {
        "observed": hit,
        "minimum": hit + np.minimum(0, x[u]).sum(),
        "maximum": hit + np.maximum(0, x[u]).sum(),
        "boot_low": low,
        "boot_high": high,
    }


def rank_accuracy(score, y, u, clusters):
    # Descriptive comparison over different target groups with observed results.
    i, j = np.where(
        y[:, None] & (~y & ~u)[None, :] & (clusters[:, None] != clusters[None, :])
    )
    if not len(i):
        return 0, np.nan
    return len(i), np.mean((np.sign(score[i] - score[j]) + 1) / 2)


def evaluate(q):
    ranks = read(ARCHIVE / "ranks.csv")
    methods = read(ARCHIVE / "methods.csv")
    links = read(ARCHIVE / "dependence.csv").groupby("parent").target.agg(set).to_dict()
    old = read(ARCHIVE / "paired.csv")
    old = old[old.subset.eq("all")].set_index(
        ["panel", "against"], verify_integrity=True
    )
    old_sum = read(ARCHIVE / "comparison.csv")
    old_sum = old_sum[old_sum.subset.eq("all")].set_index(
        ["panel", "method"], verify_integrity=True
    )
    summary, uncertainty, picks, priority = [], [], [], []
    for panel, main in MAIN.items():
        methods0 = methods[methods.panel == panel]
        ids = json.loads(
            (
                HERE.parents[1]
                / ("rounds/2026-12-20-everyday-" + panel + "/picks.json")
            ).read_bytes()
        )
        z = ranks[ranks.panel.eq(panel)]
        a = (
            q[q.parent.isin(z.parent)]
            .sort_values("parent")
            .set_index("parent", verify_integrity=True)
        )
        if not len(a) or set(a.index) != set(z.parent) or not methods0.k.eq(K).all():
            raise ValueError("Drug panel changed")
        keys = list(a.index)
        samples, families, cl = weights([links.get(k, set()) for k in keys])
        chosen = {}
        scores = {}
        for m in methods0.itertuples():
            f = z[z.method.eq(m.method)].sort_values("rank").reset_index(drop=True)
            sel = f[f.picked]
            if (
                sel.parent.tolist() != ids[m.name]
                or not f.parent.is_unique
                or set(f.parent) != set(keys)
                or len(sel) != K
                or not f.picked.eq(f["rank"] <= K).all()
                or not np.array_equal(f["rank"], np.arange(1, len(f) + 1))
                or not np.array_equal(f.trial, a.loc[f.parent].trial)
                or not f.score.is_monotonic_decreasing
            ):
                raise ValueError("Changed prediction or list")
            v = f.set_index("parent").loc[keys]
            chosen[m.method] = v.picked.to_numpy(int)
            scores[m.method] = v.score.to_numpy()
            picks.append(
                sel[["panel", "method", "rank", "score", "parent"]].merge(
                    a.reset_index(), on="parent", validate="1:1"
                )
            )
        for test in [
            "reported",
            "larger",
            "large_scenario",
            "repeat",
            "two_passes",
            "two_larger",
            "observed_pair",
            "repeat_without_late_analysis",
        ]:
            y = a[test].eq(YES).to_numpy()
            u = a[test].eq(OPEN).to_numpy()
            for m, sel in chosen.items():
                pairs, rank = rank_accuracy(scores[m], y, u, cl)
                s = {
                    "panel": panel,
                    "method": m,
                    "scenario": test,
                    "drugs": len(a),
                    "families": families,
                    "budget": K,
                    "hits": sel @ y,
                    "unknown": sel @ u,
                    "miss": sel @ (~y & ~u),
                    "possible": sel @ (y | u),
                    "repeated": sel @ a.second_present,
                    "missing_repeat": sel @ (~a.second_present),
                    "no_answer_for_present_repeat": sel
                    @ (a.second_present & a["repeat"].eq(OPEN)),
                    "filled_gaps": sel @ a.known_test_after_gap,
                    "flagged": sel @ a.safety_flag,
                    "gaps": sel @ a.safety_gap,
                    "pairs": pairs,
                    "accuracy": rank,
                }
                if test == "reported":
                    old_row = old_sum.loc[panel, m]
                    if (s["hits"], s["unknown"], families) != (
                        old_row.hits,
                        old_row.unresolved,
                        old_row.families,
                    ):
                        raise ValueError("Earlier summary drift")
                summary.append(s)
                if m == main:
                    continue
                delta = chosen[main] - sel
                stats = compare(delta, y, u, samples)
                overlap = sel @ chosen[main]
                if test == "reported":
                    ref = old.loc[panel, m]
                    if overlap != ref.overlap or any(
                        not np.isclose(v, ref[name]) for name, v in stats.items()
                    ):
                        raise ValueError("Earlier comparison drift")
                uncertainty.append(
                    dict(
                        panel=panel,
                        method=main,
                        against=m,
                        scenario=test,
                        budget=K,
                        overlap=overlap,
                        different_slots=K - overlap,
                        can_gain_two=stats["maximum"] >= 2,
                        **stats,
                    )
                )
                if m == DIRECT[panel]:
                    for idx in np.flatnonzero(delta):
                        row = a.iloc[idx]
                        priority.append(
                            {
                                "panel": panel,
                                "scenario": test,
                                "drug": row.drug,
                                "parent": keys[idx],
                                "first": row.trial,
                                "second": row.second_trial,
                                "slot": "model" if delta[idx] > 0 else "measured",
                                "result": row[test],
                            }
                        )
    return (
        pd.DataFrame(summary),
        pd.DataFrame(uncertainty),
        pd.concat(picks, ignore_index=True),
        pd.DataFrame(
            priority,
            columns=[
                "panel",
                "scenario",
                "drug",
                "parent",
                "first",
                "second",
                "slot",
                "result",
            ],
        ),
    )


def run(check):
    interval = r.analyze()
    save(P / "intervals.csv", interval, True)
    cols = [
        "trial",
        "reading",
        "effect",
        "low",
        "high",
        "range_vs_threshold",
        "excluded",
        "interval_unit",
        "threshold",
    ]
    harm = read(ARCHIVE / "harms.csv")[
        [
            "trial",
            "safety_review",
            "missing_safety",
            "warning",
            "deaths_per_100",
            "serious_per_100",
        ]
    ]
    a = (
        r.frozen()
        .merge(interval[cols], on="trial", validate="1:1")
        .merge(harm, on="trial", validate="1:1")
    )
    if len(a) != r.N:
        raise ValueError("Lost trials")
    t = studies(a)
    q = pairs(t)
    s, u, x, p = evaluate(q)
    cols = [
        "parent",
        "drug",
        "sequence",
        "trial",
        "enrolled",
        "result_type",
        "active",
        "control",
        "unit",
        "reported",
        "outcome",
        "larger",
        "benefit",
        "reading",
        "effect",
        "low",
        "high",
        "range_vs_threshold",
        "threshold",
        "interval_unit",
        "excluded",
        "deaths_per_100",
        "serious_per_100",
        "safety_review",
        "missing_safety",
        "warning",
        "registry",
        "report",
        "note",
    ]
    summary = {
        "studies": len(t),
        "drugs": len(q),
        "pairs": int(q.second_present.sum()),
        "both": int(q.two_passes.eq(YES).sum()),
        "filled": int(q.known_test_after_gap.sum()),
        "no_first": int(q.reported.eq(OPEN).sum()),
        "intervals": int(interval.interval.ne("").sum()),
        "unclear": int(interval.status.eq(OPEN).sum()),
        "recovered": int((interval.interval.ne("") & interval.status.eq(OPEN)).sum()),
        "checked": int(interval.check.sum()),
        "agreed": int(interval.agrees.eq(True).sum()),
        "fully_clear_pairs": int(
            (q.second_present & q["repeat"].ne(OPEN) & q.reported.ne(OPEN)).sum()
        ),
        "both_larger": int(q.two_larger.eq(YES).sum()),
        "all_filters": int(
            (q.two_larger.eq(YES) & ~q.safety_flag & ~q.safety_gap).sum()
        ),
        "smaller": int(
            (interval.range_vs_threshold.eq("below") & interval.status.eq(OPEN)).sum()
        ),
    }
    for f, z in [
        ("trials.csv", t[cols]),
        ("pairs.csv", q),
        ("methods.csv", s),
        ("comparisons.csv", u),
        ("picks.csv", x),
        ("different.csv", p),
        ("summary.json", summary),
    ]:
        save(P / f, z, check)
    print(r.D, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
