"""Choose from add-on trials and predict head-to-head comparisons before grading."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import comparators_panel as prep
    from comparators_panel import ADDED, HERE, D, P, publish, read, stamp
with local_imports():
    import comparators_infer as inf
with local_imports():
    import second_gene_rank as r
require_local(prep, inf, r)
BASE = r.daily.BASE
MOLECULE = {
    a + "_" + k: b + " · " + v for a, b in r.RULES.items() for k, v in r.TISSUE.items()
}
MAIN = {"target": "generated", "molecule": r.MAIN}
TITLES = {"target": BASE, "molecule": BASE | MOLECULE}
SELECT = ["both", "placebo", "added", "new"]
FILES = ["arms.csv", "pairs.csv", "list.csv", "methods.csv", "coverage.csv"]
FIELDS = ["panel", "method", "parent", "trial", "drug", "rank", "score", "picked"]
LABELS = ["panel", "method", "name", "k", "source", "primary"]


def folder(panel):
    return HERE.parents[1] / "rounds" / ("2026-12-21-comparators-" + panel)


def assembled():
    t, b, _ = prep.frozen()
    keys, tissue, profiles = inf.frozen()
    model = r.scores(keys, tissue, profiles)
    b = b.merge(model, on="parent", how="left", validate="1:1")
    old, _ = r.frozen()
    a = old[old.panel.eq("daily") & old.method.isin(MOLECULE)]
    for method, rows in a.groupby("method"):
        matched = rows[rows.parent.isin(model.parent)]
        np.testing.assert_allclose(
            model.set_index("parent").loc[matched.parent, method],
            matched.score,
            atol=1e-14,
            rtol=0,
        )
    if not b.molecule.eq(b.parent.isin(keys)).all():
        raise ValueError("Structure mismatch")
    return t, b


def pairs(t, b):
    rows = []
    lookup = b.set_index("parent", verify_integrity=True)
    for a in t[t.design == "head"].itertuples():
        x, y = lookup.loc[a.parent], lookup.loc[a.against]
        for panel, titles in TITLES.items():
            ok = (
                (x.mapped and y.mapped)
                if panel == "target"
                else (x.molecule and y.molecule)
            )
            targets = sorted(
                (set(x.target.split("|")) & set(y.target.split("|"))) - {""}
            )
            for method in titles:
                left, right = (x[method], y[method]) if ok else (np.nan, np.nan)
                if ok and method == "enrolled":
                    left = right = a.enrolled
                if ok and not np.isfinite([left, right]).all():
                    raise ValueError("Unrankable pair")
                vote = (
                    ("tie" if left == right else "left" if left > right else "right")
                    if ok
                    else "unavailable"
                )
                rows.append(
                    {
                        "trial": a.trial,
                        "panel": panel,
                        "method": method,
                        "primary": method == MAIN[panel],
                        "left": x.drug,
                        "right": y.drug,
                        "active": a.parent,
                        "control": a.against,
                        "shared_targets": "|".join(targets),
                        "available": ok,
                        "score_left": left,
                        "score_right": right,
                        "prediction": vote,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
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
        ],
    )


def subpanel(t, b, kind, subset):
    if subset not in SELECT:
        raise ValueError("Wrong study")
    g = t[t.design.isin(ADDED if subset in ("both", "new") else [subset])]
    g = g.sort_values(["enrolled", "trial"], ascending=[False, True]).drop_duplicates(
        "parent"
    )
    a = g[["trial", "enrolled", "parent"]].merge(
        b.drop(columns=["trial", "enrolled"]), on="parent", validate="1:1"
    )
    keep = a.mapped if kind == "target" else a.molecule
    if subset == "new":
        keep = keep & a.new
    return a[keep].reset_index(drop=True)


def rankings(t, b):
    all_rows = [pd.DataFrame(columns=FIELDS)]
    labels = [pd.DataFrame(columns=LABELS)]
    budgets = []
    rounds = {}
    for key, names in TITLES.items():
        for subset in SELECT:
            panel = subset + "-" + key
            a = subpanel(t, b, key, subset)
            k = min(r.daily.BUDGET, len(a) // 2)
            budgets.append(
                {"panel": panel, "n": len(a), "k": k, "parents": "|".join(a.parent)}
            )
            if not k:
                continue
            u, w, picks = r.rank_panel(a, panel, names, k)
            w["primary"] = w.method.eq(MAIN[key])
            w["source"] = np.where(w.method.isin(BASE), "target", "CellGemma")
            all_rows.append(u)
            labels.append(w)
            if subset == "both":
                rounds[key] = picks
    return (
        pd.concat(all_rows, ignore_index=True),
        pd.concat(labels, ignore_index=True),
        pd.DataFrame(budgets),
        rounds,
    )


def receipt():
    files = [
        HERE / "comparators_rank.py",
        r.P / "lock.json",
        P / "predictions.json",
        *(P / k for k in FILES),
    ]
    for kind in TITLES:
        if D != "osteo":
            files.extend(folder(kind) / k for k in ("round.json", "picks.json"))
    return {str(a.relative_to(HERE.parents[1])): stamp(a) for a in files}


def frozen():
    prep.frozen()
    if json.loads((P / "lock.json").read_bytes()) != receipt():
        raise ValueError("Ranking changed")
    return [read(P / name) for name in FILES]


def run(check):
    t, b = assembled()
    pair = pairs(t, b)
    a, m, c, rounds = rankings(t, b)
    if len(pair) != sum(map(len, TITLES.values())) * t.design.eq("head").sum() or len(
        rounds
    ) != (0 if D == "osteo" else 2):
        raise ValueError("Incomplete comparison")
    for k, x in zip(FILES, (b, pair, a, m, c), strict=True):
        publish(P / k, x, check)
    for kind, picks in rounds.items():
        desc = {
            "title": r.daily.STUDY + " · Additional controls · " + kind,
            "design": "Retrospective comparison of interventions with matched placebo or common background. Select the largest trial per drug.",
            "endpoint": "Nominal superiority on the selected patient outcome. Harms and clinical size assessed separately.",
            "source": "research/treatment/current_v17/COMPARATORS_PLAN.md",
        }
        publish(folder(kind) / "round.json", desc, check)
        publish(folder(kind) / "picks.json", picks, check)
    publish(P / "lock.json", receipt(), check)
    frozen()
    print(D, len(pair), len(a), len(m), len(rounds))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
