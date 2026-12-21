"""Grade locked direct contrasts and compare fixed lists on the same additional drugs."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from iteration_scope import local_imports, require_local

with local_imports():
    import comparators_rank as r
    from comparators_rank import HERE, D, P, publish, stamp
with local_imports():
    import second_gene_eval as old
    from second_gene_eval import ec
with local_imports():
    import comparators_read as clinical
require_local(r, old, ec, clinical)
PAIR_FIELDS = [
    "trial",
    "panel",
    "method",
    "primary",
    "left",
    "right",
    "active",
    "control",
    "shared_targets",
    "available",
    "score_left",
    "score_right",
    "prediction",
    "direction",
    "winner",
    "sign_credit",
    "winner_credit",
]
PAIR_STATS = [
    "panel",
    "method",
    "primary",
    "pairs",
    "available",
    "ties",
    "oriented",
    "sign_hits",
    "resolved",
    "winner_hits",
    "wins",
    "losses",
    "winner_ties",
    "groups",
    "proceed",
]
SUM_FIELDS = [
    "panel",
    "method",
    "n",
    "groups",
    "k",
    "positive",
    "negative",
    "unknown",
    "hits",
    "miss",
    "unresolved",
    "fractional",
    "fractional_open",
    "ap",
    "picks",
    "large",
    "safety_flags",
    "safety_missing",
    "tail",
]
PAIR_DIFF = [
    "panel",
    "method",
    "against",
    "overlap",
    "observed",
    "minimum",
    "maximum",
    "boot_low",
    "boot_high",
    "share_diff",
    "share_low",
    "share_high",
    "added",
    "removed",
]
RANKS = [
    *r.FIELDS,
    "share",
    "outcome",
    "larger",
    "safety_review",
    "missing_safety",
    "deaths_per_100",
    "serious_per_100",
    "warning",
    "group",
]


def credit(which, pred):
    if which not in ["left", "right"] or pred == "unavailable":
        return np.nan
    if pred == "tie":
        return 0.5
    if pred not in ["left", "right"]:
        raise ValueError("Unknown prediction")
    return float(which == pred)


def grade_pairs(pair, arms, t):
    lookup = arms.set_index("parent", verify_integrity=True)
    p = t[t.design.eq("head")].set_index("trial", verify_integrity=True)
    if set(pair.trial) != set(p.index):
        raise ValueError("Unmatched direct trial")
    rows = []
    stats = []
    for (panel, method), g in pair.groupby(["panel", "method"], sort=True):
        if set(g.trial) != set(p.index) or not g.trial.is_unique:
            raise ValueError("Repeated or missing pair")
        group = []
        for v in g.itertuples(index=False):
            m = p.loc[v.trial]
            if not (
                v.active == m.parent
                and v.control == m.against
                and v.left == m.drug
                and v.right == m.right
                and v.available == (v.prediction != "unavailable")
            ):
                raise ValueError("Wrong pair")
            raw = credit(m.direction, v.prediction)
            correct = credit(m.winner, v.prediction)
            rows.append(
                dict(
                    **v._asdict(),
                    direction=m.direction,
                    winner=m.winner,
                    sign_credit=raw,
                    winner_credit=correct,
                )
            )
            if np.isfinite(correct):
                together = {"drug:" + v.active, "drug:" + v.control}
                for key in (v.active, v.control):
                    together.update(set(lookup.target[key].split("|")) - {""})
                group.append(together)
        values = pd.DataFrame(rows[-len(g) :])
        y = values.winner_credit
        z = values.sign_credit
        groups = len(np.unique(ec.families(group))) if group else 0
        if groups >= 10:
            raise ValueError(
                "Assess paired improvement with uncertainty before expanding"
            )
        stats.append(
            {
                "panel": panel,
                "method": method,
                "primary": method == r.MAIN[panel],
                "pairs": len(g),
                "available": g.available.sum(),
                "ties": g.prediction.eq("tie").sum(),
                "oriented": z.count(),
                "sign_hits": z.sum(),
                "resolved": y.count(),
                "winner_hits": y.sum(),
                "wins": y.eq(1).sum(),
                "losses": y.eq(0).sum(),
                "winner_ties": y.eq(0.5).sum(),
                "groups": groups,
                "proceed": False,
            }
        )
    return pd.DataFrame(rows, columns=PAIR_FIELDS), pd.DataFrame(
        stats, columns=PAIR_STATS
    )


def grade_lists(arms, a, methods, coverage, t, check):
    audits = []
    contrasts = []
    allrows = []
    decisions = {}
    sources = {}
    for v in coverage.itertuples():
        panel, n, k = v.panel, v.n, v.k
        subset, key = panel.split("-")
        main = r.MAIN[key]
        mv = methods[methods.panel.eq(panel)]
        data = a[a.panel.eq(panel)]
        expected = r.subpanel(t.assign(left=t.drug), arms, key, subset)
        if not (
            n == len(expected)
            and k == min(n // 2, r.r.daily.BUDGET)
            and v.parents == "|".join(expected.parent)
        ):
            raise ValueError("Altered selection")
        if k == 0:
            if not mv.empty or not data.empty:
                raise ValueError("No comparison")
            decisions[panel] = {
                "n": n,
                "k": 0,
                "proceed": False,
                "reason": "Fewer than two drugs",
            }
            continue
        if (
            len(data) != len(mv) * n
            or set(mv.method) != set(r.TITLES[key])
            or not mv.method.is_unique
            or mv.method[mv.primary].tolist() != [main]
            or not mv.k.eq(k).all()
        ):
            raise ValueError("Panel changed")
        tab = (
            t[t.trial.isin(expected.trial)]
            .set_index("parent", verify_integrity=True)
            .sort_index()
            .copy()
        )
        if (
            len(tab) != n
            or not tab.design.isin(r.ADDED).all()
            or not set(tab.outcome) <= set(old.RESULTS)
        ):
            raise ValueError("Treatment labels")
        tab["targets"] = [
            set(arms.set_index("parent").target[j].split("|")) - {""} for j in tab.index
        ]
        for field in ("safety_review", "missing_safety"):
            tab[field] = tab[field].replace("", np.nan)
        families = ec.families(tab.targets)
        draws = ec.draws(families)
        rows = {}
        picks = {}
        stats = []
        diff = []
        for m in mv.itertuples():
            rule = m.method
            q = old.labels(tab, data[data.method.eq(rule)], k)
            q["group"] = pd.Series(families, index=tab.index).loc[q.parent].values
            allrows.extend(q.to_dict("records"))
            s = old.method_summary(q, "daily", rule, len(np.unique(families)))
            s["panel"] = panel
            s["tail"] = hypergeom.sf(s["hits"] - 1, n, s["positive"], k)
            stats.append(s)
            picks[m.name] = q.parent[q.picked].tolist()
            rows[rule] = q.sort_values("parent").reset_index(drop=True)
        for other, values in rows.items():
            if other == main:
                continue
            diff.append(
                dict(
                    panel=panel,
                    method=main,
                    against=other,
                    **old.compare(rows[main], values, draws),
                )
            )
        audits.extend(stats)
        contrasts.extend(diff)
        rivals = [i for i in rows if i != main]
        dec = old.decision(pd.DataFrame(stats), pd.DataFrame(diff), main, rivals)
        decisions[panel] = dict(n=n, k=k, **dec)
        if subset == "both":
            folder = r.folder(key)
            if json.loads((folder / "picks.json").read_text()) != picks:
                raise ValueError("Different choices")
            publish(
                folder / "outcomes.csv",
                pd.DataFrame({"id": tab.index, "outcome": tab.outcome.to_numpy()}),
                check,
            )
            sources[str((folder / "outcomes.csv").relative_to(HERE.parents[1]))] = (
                stamp(folder / "outcomes.csv")
            )
    return (
        pd.DataFrame(allrows, columns=RANKS),
        pd.DataFrame(audits, columns=SUM_FIELDS),
        pd.DataFrame(contrasts, columns=PAIR_DIFF),
        decisions,
        sources,
    )


def run(check):
    t = clinical.frozen()
    arms, pairs, a, methods, c = r.frozen()
    grade, head = grade_pairs(pairs, arms, t)
    scored, summary, paired, decisions, files = grade_lists(
        arms, a, methods, c, t, check
    )
    values = {
        "pair_grades.csv": grade,
        "direct.csv": head,
        "graded.csv.gz": scored,
        "summary.csv": summary,
        "paired.csv": paired,
    }
    for name, z in values.items():
        publish(P / name, z, check)
    for x in [
        HERE / "comparators_eval.py",
        P / "review.json",
        *(P / k for k in values),
    ]:
        files[str(x.relative_to(HERE.parents[1]))] = stamp(x)
    publish(P / "decisions.json", {"choices": decisions, "files": files}, check)
    print(
        D,
        len(grade),
        len(summary),
        len(scored),
        sum(v["proceed"] for v in decisions.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
