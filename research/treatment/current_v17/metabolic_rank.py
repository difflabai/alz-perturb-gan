"""Freeze drug lists before downloading event counts."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import metabolic_infer as inf
    from metabolic_infer import HERE, D, P, prep, publish, read, stamp
with local_imports():
    import second_gene_rank as r
require_local(inf, prep, r)
K = 3
MAIN = {"target": "generated", "molecule": r.MAIN}
TARGET = r.daily.BASE.copy()
SIGNAL = {
    k + "_" + s: f"{t} · {q}" for k, q in r.RULES.items() for s, t in r.TISSUE.items()
}
METHODS = {"target": TARGET, "molecule": TARGET | SIGNAL}
FILES = ["scores.csv", "orders.csv", "methods.csv"]
LOCK = P / "lock.json"


def folder(panel):
    return HERE.parents[1] / "rounds" / ("2026-12-21-metabolic-" + panel)


def metadata(panel):
    panel_name = "all 15 medicines" if panel == "target" else "nine small molecules"
    return {
        "title": "Which three of "
        + panel_name
        + " merit a closer look at serious event reports?",
        "design": "Retrospective. Trials for other conditions. Unknown includes absent or inconclusive reports. A flag only merits review. Target ties use alphabetical order.",
        "endpoint": "Fewer serious reports coded “"
        + prep.LABELS[D][0]
        + "” in at least two informative trials, with a pooled upper 95% odds ratio limit below one.",
        "source": "research/treatment/current_v17/METABOLIC_PLAN.md",
    }


def combine():
    _t, b, _ = prep.frozen()
    keys, tissue, profiles = inf.frozen()
    model = r.scores(keys, tissue, profiles)
    out = b.merge(model, on="parent", how="left", validate="one_to_one")
    if (
        not np.array_equal(out.molecule, out.parent.isin(keys))
        or set(model.parent) != set(out.parent[out.molecule])
        or len(out) != 15
    ):
        raise ValueError("Changed trial panel")
    return out


def order(b, method, how):
    if (
        not b.drug.is_unique
        or not b.parent.is_unique
        or len(b) <= K
        or not np.isfinite(b[method]).all()
    ):
        raise ValueError("Invalid ranking")
    q = b.sort_values([method, "drug"], ascending=[False, True]).reset_index(drop=True)
    low = q[method].rank(method="min", ascending=False).astype(int)
    high = q[method].rank(method="max", ascending=False).astype(int)
    share = ((K - low + 1) / (high - low + 1)).clip(0.0, 1.0)
    if abs(share.sum() - K) > 1e-12:
        raise ValueError("Unequal budget")
    return q[["drug", "parent", "group"]].assign(
        method=method,
        title=how,
        score=q[method],
        rank=q.index + 1,
        best=low,
        worst=high,
        share=share,
        picked=q.index < K,
    )


def ranking(x):
    rows = []
    notes = []
    for panel, rules in METHODS.items():
        b = x if panel == "target" else x[x.molecule]
        for name, title in rules.items():
            s = order(b, name, title)
            if len(s) != (15 if panel == "target" else 9):
                raise ValueError("Panel mismatch")
            rows.append(s.assign(panel=panel))
            notes.append(
                {
                    "panel": panel,
                    "method": name,
                    "title": title,
                    "primary": name == MAIN[panel],
                    "distinct": s.score.nunique(),
                    "boundary_tie": s.iloc[K - 1].worst > K,
                    "first_three": "|".join(s.loc[s.picked, "drug"]),
                }
            )
    return pd.concat(rows, ignore_index=True), pd.DataFrame(notes)


def picks(t, panel):
    selected = t[t.picked & t.panel.eq(panel)]
    out = {name: g.parent.tolist() for name, g in selected.groupby("title")}
    if any(len(set(k)) != K or len(k) != K for k in out.values()) or len(out) != len(
        METHODS[panel]
    ):
        raise ValueError("Unequal budget")
    return out


def receipt():
    paths = [
        P / "inputs.json",
        P / "predictions.json",
        HERE / "metabolic_rank.py",
        HERE / "second_gene_rank.py",
        HERE / "everyday_rank.py",
        *[P / k for k in FILES],
        *[folder(p) / f for p in MAIN for f in ("picks.json", "round.json")],
    ]
    return {str(k.relative_to(HERE.parents[1])): stamp(k) for k in paths}


def frozen():
    prep.frozen()
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Changed predictions")
    return [read(P / f) for f in FILES]


def run(check):
    x = combine()
    t, m = ranking(x)
    for name, rows in zip(FILES, [x, t, m], strict=True):
        publish(P / name, rows, check)
    for panel in MAIN:
        publish(folder(panel) / "picks.json", picks(t, panel), check)
        publish(folder(panel) / "round.json", metadata(panel), check)
    publish(LOCK, receipt(), check)
    frozen()
    print(D, m[m.primary].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
