"""Train on documented complete passes, keeping inconclusive observations separate for reporting."""

import argparse
import json

import numpy as np
import pandas as pd

import component_data as data
import component_search as search
import recheck_fit as old
from component_data import CLEAR, FEATURES, FRAC, SINGLE, P
from component_search import ARMS, CTRL, JOINT, SEARCH
from three_base import HERE, D, save, stamp, table
from three_fit import method, slug
from three_search import PG, first, m

OLD = "Earlier ParticleGAN"
REFERENCE = [
    "Deposited score",
    "First logistic",
    "Full logistic",
    "Full ridge",
    "Forest",
]
ROUND = HERE.parents[1] / "rounds/2026-12-20-components"


def arms(f):
    return list(ARMS) if f == 1 else ["All", JOINT]


def load_scores(k, f, shuffled, tr, te, t):
    a = table(data.filename(k, f, shuffled))
    u, v = [a.loc[a.training == b].reset_index(drop=True) for b in [True, False]]
    if (
        not np.array_equal(u.idx, tr)
        or not np.array_equal(v.idx, te)
        or not np.array_equal(u.key, t.key.iloc[tr])
        or not np.array_equal(v.key, t.key.iloc[te])
    ):
        raise ValueError("Different split")
    raw, query = u[FEATURES].to_numpy(), v[FEATURES].to_numpy()
    return m.midrank(raw, raw), m.midrank(raw, query), v


def compare(t, x, z, a, y, e):
    b = a[SINGLE + [CLEAR]].copy()
    b["Equal vote"] = z.mean(1)
    b["Stack logistic"] = first.logistic(x, y, z)
    b["Stack ridge"] = m.linear(x, y.astype(float), z)
    b["Stack forest"] = data.forest(x, y, z)
    if not np.array_equal(t.key, e.key):
        raise ValueError("Original ranking misaligned")
    b[OLD] = e[PG].to_numpy()
    b[REFERENCE] = e[REFERENCE].to_numpy()
    return b


def one(t, study, k, f, train, ref, refit, check):
    tr, te = study.split(k, f)
    y = train[:, 0]
    g, fam = study.group[tr], study.family[tr]
    if set(fam) & set(study.family[te]) or len(y) != len(tr):
        raise ValueError("Families not separated")
    x, z, raw = load_scores(k, f, False, tr, te, t)
    desc = (
        t.iloc[te]
        .assign(id=old.identifier(t.iloc[te]), fraction=f)[old.META]
        .reset_index(drop=True)
    )
    results = compare(t.iloc[te], x, z, raw, y, ref.iloc[te])
    proposals = {}
    diag = []
    weights = []
    for arm in arms(f):
        a, b, v = x, z, y
        if arm == JOINT:
            a, b, *_ = study.design(tr, te, v)
        if arm == CTRL:
            v = data.scramble(g, train, k)[:, 0]
            a, b, _ = load_scores(k, f, True, tr, te, t)
        label = slug(arm, k, f)
        meta = {
            "name": label,
            "code": stamp(HERE / "component_fit.py"),
            "search": stamp(HERE / "component_search.py"),
            "source": stamp(P / "inputs.json"),
        }
        out, log = search.search(
            a, b, g, fam, v, arm, meta, P / "fits" / (label + ".json.gz"), refit, check
        )
        diag.append(
            log.assign(
                fold=k,
                fraction=f,
                arm=arm,
                train=len(v),
                passes=int(v.sum()),
                held=len(te),
            )
        )
        catalog = search.setup(arm)[0]
        for name in SEARCH:
            rule = method(arm, name)
            proposals[rule] = b @ out[name]
            weights.extend(
                [
                    {
                        "fold": k,
                        "fraction": f,
                        "rule": rule,
                        "feature": key,
                        "weight": value,
                    }
                    for key, value in zip(catalog, out[name], strict=True)
                ]
            )
        print(D, label, "complete", flush=True)
    row = pd.concat([desc, results, pd.DataFrame(proposals)], axis=1)
    if (
        row.columns.has_duplicates
        or not np.isfinite(row[old.rules(row)].to_numpy(float)).all()
    ):
        raise ValueError("Invalid scores")
    return row, pd.concat(diag, ignore_index=True), pd.DataFrame(weights)


def receipt():
    paths = [
        P / k
        for k in [
            "inputs.json",
            "scores.csv.gz",
            "choices.csv.gz",
            "training.csv",
            "weights.csv.gz",
        ]
    ]
    paths.extend(
        [
            HERE / k
            for k in [
                "component_search.py",
                "component_fit.py",
                "three_search.py",
                "mixture_rules.py",
                "first_fit.py",
            ]
        ]
    )
    paths.extend([ROUND / "round.json", ROUND / "picks.json"])
    jobs = {slug(a, k, f) + ".json.gz" for k in range(4) for f in FRAC for a in arms(f)}
    fits = {p.name: stamp(p) for p in sorted((P / "fits").glob("*.json.gz"))}
    if jobs != set(fits):
        raise ValueError("Incomplete fit set")
    return {"sources": {p.name: stamp(p) for p in paths}, "fits": fits}


def frozen():
    if (
        json.loads((P / "inputs.json").read_text()) != data.manifest()
        or json.loads((P / "lock.json").read_text()) != receipt()
    ):
        raise ValueError("Changed fit")
    t, q, x, y, _, _ = old.frozen()
    scores = table(P / "scores.csv.gz")
    picks, keys = old.select(t, scores)
    save(P / "choices.csv.gz", picks, True)
    save(ROUND / "picks.json", keys, True)
    return t, q, x, y, scores, picks


def run(only, refit, check):
    t, study, _, labels = data.frozen()
    earlier = table(data.BASE / "scores.csv.gz")
    results = []
    for k in only if only else range(4):
        for f in FRAC:
            ref = earlier[earlier.fraction.eq(f)].reset_index(drop=True)
            tr, _ = study.split(k, f)
            results.append(one(t, study, k, f, labels[tr], ref, refit, check))
    if only:
        return
    scores, diag, wt = [
        pd.concat(x, ignore_index=True) for x in zip(*results, strict=True)
    ]
    scores = scores.sort_values(["fraction", "key"], ignore_index=True)
    choices, ids = old.select(t, scores)
    meta = {
        "title": "Predicting separate control results",
        "source": "research/treatment/current_v17/COMPONENT_PLAN.md",
        "design": "Known outcomes, four held groups of families. Five choices each.",
        "endpoint": old.ENDPOINT + ". An unresolved result is never counted as a pass.",
    }
    for dest, u in [
        ("scores.csv.gz", scores),
        ("choices.csv.gz", choices),
        ("training.csv", diag),
        ("weights.csv.gz", wt),
        (ROUND / "round.json", meta),
        (ROUND / "picks.json", ids),
    ]:
        save(P / dest, u, check)
    save(P / "lock.json", receipt(), check)
    frozen()
    print(D, "locked", len(ids), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", choices=range(4))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
