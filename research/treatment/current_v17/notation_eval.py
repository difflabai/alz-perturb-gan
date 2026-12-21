"""Check notation robustness without upgrading developmental trial evidence."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import notation_rank as rank
    import second_gene_eval as review
    from notation_rank import HERE, MAIN, P, old, publish, read, stamp
require_local(rank, review, old)
FILES = [
    "summary.csv",
    "paired.csv",
    "graded.csv.gz",
    "picks.csv",
    "ranges.csv",
    "retention.csv",
    "decisions.csv",
]


def describe(v):
    return {
        "n": len(v),
        "matched": int(v.matched.sum()),
        "any_change": int(v.range.gt(0).sum()),
        "top_k": v.slots.iloc[0],
        "stable": int(v.stable.sum()),
        "sometimes": int(v.sometimes.sum()),
        "mean_range": v.range.mean(),
        "median_range": v.range.median(),
        "max_range": v.range.max(),
        "max_solo": v.solo_range.max(),
        "moved_alone": int(v.solo_range.gt(0).sum()),
        "stable_pair": int(v.pair_stable.sum()),
        "held_out_original": int(
            ((v.original <= v.slots) & (v.without_original <= v.slots)).sum()
        ),
    }


def results(movement, main):
    rows = []
    for (panel, rule), q in movement.groupby(["panel", "rule"]):
        for label, test in [("all", q), ("matched length", q[q.matched])]:
            if not test.empty:
                rows.append(
                    dict(panel=panel, rule=rule, subset=label, **describe(test))
                )
    grades = pd.DataFrame(rows)
    chosen = grades[(grades.subset == "all") & grades.rule.eq(MAIN)]
    if len(chosen) != 2:
        raise ValueError("Missing main comparison")
    all_status = []
    for r in chosen.itertuples():
        q = main[main.panel == r.panel]
        raw = q[q.version.isin(rank.BASE)].set_index("version", verify_integrity=True)
        mean = q[q.version == "all"].iloc[0]
        pair = q[q.version.str.startswith("without_")]
        all_status.append(
            {
                "panel": r.panel,
                "slots": r.top_k,
                "stable": r.stable,
                "pair_stable": r.stable_pair,
                "rewrites_keep": r.held_out_original,
                "min_hits": raw.hits.min(),
                "max_hits": raw.hits.max(),
                "mean_vector_hits": mean.hits,
                "mean_vector_unresolved": mean.unresolved,
                "min_pair_hits": pair.hits.min(),
                "max_pair_hits": pair.hits.max(),
                "all_survive": bool(r.stable == r.top_k),
                "new_validation": False,
            }
        )
    return grades, pd.DataFrame(all_status)


def run(check):
    scores, methods, movement, _ = rank.frozen()
    verified = read(old.P / "summary.csv")
    rows = []
    tables = []
    compare = []
    files = [
        rank.LOCK,
        HERE / "notation_eval.py",
        HERE / "second_gene_eval.py",
        old.P / "summary.csv",
        old.P / "sources.json",
    ]
    for i, (panel, base) in enumerate(old.TODAY.items()):
        labels, prior = review.inputs(panel, old.NPANEL[i], base)
        folder = rank.folder(panel)
        publish(folder / "outcomes.csv", prior, check)
        files.extend(
            [folder / "outcomes.csv", base / "outcomes.csv", review.COHORT[panel]]
        )
        picks = json.loads((folder / "picks.json").read_bytes())
        f = review.ec.families(labels.targets)
        draws = review.ec.draws(f) if panel == "daily" else None
        pieces = {}
        for r in methods[methods.panel == panel].itertuples():
            q = review.labels(
                labels,
                scores[(scores.panel == panel) & (scores.method == r.method)],
                int(r.k),
            )
            if q.parent[q.picked].tolist() != picks[r.name]:
                raise ValueError("Different choice")
            q["group"] = pd.Series(f, index=labels.index).loc[q.parent].values
            out = review.method_summary(q, panel, r.method, len(np.unique(f)))
            if r.version in ("original", "fixed"):
                z = verified[
                    (verified.panel == panel) & (verified.method == r.rule)
                ].iloc[0]
                for k in ("hits", "unresolved", "miss", "picks", "k"):
                    if out[k] != z[k]:
                        raise ValueError("Outcome labels changed")
            rows.append(dict(**out, version=r.version, rule=r.rule))
            pieces[r.method] = q.sort_values("parent").reset_index(drop=True)
            tables.append(q)
        for key, t in pieces.items():
            if key != MAIN + "_all":
                compare.append(
                    dict(
                        panel=panel,
                        method=MAIN + "_all",
                        against=key,
                        **review.compare(pieces[MAIN + "_all"], t, draws),
                    )
                )
    full = pd.concat(tables, ignore_index=True)
    a = pd.DataFrame(rows)
    m = full[(full.rule == MAIN) & (full.version == "original")][
        ["panel", "parent", "outcome", "rank", "group"]
    ]
    detail = movement.merge(
        m.drop(columns="rank"), on=["panel", "parent"], validate="many_to_one"
    )
    if len(detail) != len(movement):
        raise ValueError("Missing moved drug")
    grades, decisions = results(movement, a[a.rule == MAIN])
    for name, table in zip(
        FILES,
        [a, pd.DataFrame(compare), full, full[full.picked], detail, grades, decisions],
        strict=True,
    ):
        publish(P / name, table, check)
    files.extend(P / n for n in FILES)
    publish(
        P / "evaluation.json",
        {str(f.relative_to(HERE.parents[1])): stamp(f) for f in files},
        check,
    )
    print(decisions.to_string(index=False))
    print(
        a[(a.panel == "daily") & a.rule.eq(MAIN)][
            ["version", "hits", "unresolved", "picks"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
