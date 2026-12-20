"""Rank second measurements. Fitted features have no access to the query outcomes."""

import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import first_read as r
import warning_fit as w
from controller_fit import pct
from first_read import HERE, D, P, s, save, stamp
from warning_fit import m

sys.path.append(str(s.LUNG / "current_v17"))
import mixture_rules as mix
from mixture_rules import BASE, ELITE, FORCED, LOCAL, PG, RANDOM, SEEDS

HEAD = [
    "First score",
    "First detail A",
    "First detail B",
    "First regression",
    "Similar first hits",
    "Similar first values",
]
INDEX = [0, 1, 4, 5, 6, 7, 9, 11, 13, 15]
TAIL = [m.FEATURES[j] for j in INDEX]
FEATURES = HEAD + TAIL
GROUPS = [FEATURES, HEAD, TAIL, HEAD[:4], HEAD[3:], TAIL[:2], TAIL[2:6], TAIL[6:]]
SEARCH = [BASE, ELITE, PG, *SEEDS, FORCED, RANDOM, LOCAL]
ARMS = {
    "All": [],
    "Without first": HEAD,
    "Without generated": TAIL[-1:],
    "Without CellGemma": TAIL[-4:],
    "First only": TAIL,
}
RIDGE = "Ridge"
FULL = "Full regression"
EQUAL = "Equal vote"
META = ["key", "id", "fold", "reverse", "fraction"]
FRACTIONS = [(False, 0.25), (False, 0.5), (False, 1.0), (True, 1.0)]
ROUND = s.ROOT.parent / "rounds/2026-12-20-first"
TITLE = {
    "alz": "Alzheimer’s · a second tau and energy reading",
    "copd": "COPD · growth in a second donor",
    "osteo": "Osteoporosis · low activity at day 14",
}[D]


def logistic(x, y, z):
    if not len(y) or not np.isin(y, [0, 1]).all() or len(y) != len(x):
        raise ValueError("Invalid training outcome")
    if np.unique(y).size == 1:
        return np.full(len(z), float(y[0]))
    scales = StandardScaler().fit(x)
    fit = LogisticRegression(C=1.0, max_iter=1000).fit(
        scales.transform(x), y.astype(int)
    )
    return fit.predict_proba(scales.transform(z))[:, 1]


def raw(study, info, tr, te, response, target):
    score, extra, small = info
    if (
        len(tr) != len(target)
        or len(tr) != len(response)
        or not set(study.family[tr]).isdisjoint(study.family[te])
    ):
        raise ValueError("Training targets or families misaligned")
    labs = study.raw(tr, pct(response), te)[:, INDEX]
    logistic_score = logistic(small[tr], target, small[te])
    scales = StandardScaler().fit(small[tr])
    neighbors = m.neighbors(
        -cdist(scales.transform(small[te]), scales.transform(small[tr]))
    )
    return np.column_stack(
        [
            score[te],
            extra[te],
            logistic_score,
            neighbors @ target.astype(float),
            neighbors @ response,
            labs,
        ]
    )


def design(study, info, tr, te, response, target):
    groups = study.group[tr]
    x = np.full((len(tr), len(FEATURES)), np.nan)
    for k in np.unique(groups):
        subset = groups == k
        x[subset] = raw(
            study, info, tr[~subset], tr[subset], response[~subset], target[~subset]
        )
    z = raw(study, info, tr, te, response, target)
    if not np.isfinite(x[:, :6]).all() or not np.isfinite(z[:, :6]).all():
        raise ValueError("Incomplete first readings")
    return m.midrank(x, x), m.midrank(x, z), z


def identifier(t):
    return t.name + " (" + t.key + ")"


def one(t, data, study, k, f, reverse, refit, check):
    tr, te = study.split(k, f)
    a, _, b, c, y, target = r.views(data, reverse)
    x, z, unscaled = design(study, (a, b, c), tr, te, y[tr], target[tr])
    pairs = m.pairs(study.group[tr], study.family[tr], target[tr])
    sample = t.iloc[te]
    q = (
        sample[["key", "fold"]]
        .copy()
        .assign(id=identifier(sample), reverse=reverse, fraction=f)
    )
    q[FEATURES] = z
    q[HEAD[:4]] = unscaled[:, :4]
    q[EQUAL] = z.mean(1)
    q[RIDGE] = m.linear(x, target[tr].astype(float), z)
    q[FULL] = logistic(x, target[tr], z)
    stats = []
    weights = []
    for arm in ARMS if f == 1 and not reverse else ["All"]:
        key = f"{int(reverse)}-{int(f * 100)}-{k}-{arm.replace(' ', '-')}"
        meta = {
            "panel": stamp(P / "panel.json"),
            "fold": k,
            "fraction": f,
            "reverse": reverse,
            "arm": arm,
            "code": stamp(HERE / "first_fit.py"),
        }
        if len(pairs[0]):
            params, dg = mix.search(
                x,
                pairs,
                z,
                P / "runs" / (key + ".json.gz"),
                FEATURES,
                GROUPS,
                ARMS[arm],
                meta,
                refit,
                check,
            )
            ok = True
        else:
            ok = False
            params = {name: np.eye(16)[0] for name in SEARCH}
            dg = pd.DataFrame({"seed": m.SEEDS, "method": PG, "accepted": False})
        dg = dg.assign(
            fold=k,
            fraction=f,
            reverse=reverse,
            variant=arm,
            run=key,
            completed=ok,
            train=len(tr),
            pairs=len(pairs[0]),
            held=len(te),
        )
        stats.append(dg)
        for name in SEARCH:
            v = params[name]
            if (
                not np.isclose(v.sum(), 1)
                or v.min() < 0
                or (ok and v[np.isin(FEATURES, ARMS[arm])].any())
            ):
                raise ValueError("Unexpected weights")
            code = name if arm == "All" else arm + " / " + name
            q[code] = z @ v if ok else unscaled[:, 0]
            weights.append(
                dict(
                    rule=code,
                    fold=k,
                    reverse=reverse,
                    fraction=f,
                    run=key,
                    **dict(zip(FEATURES, v, strict=True)),
                )
            )
        print(key, len(tr), len(te), len(pairs[0]), flush=True)
    return q, pd.concat(stats, ignore_index=True), pd.DataFrame(weights)


def rules(q):
    return [j for j in q if j not in META and not q[j].isna().all()]


def select(z, t):
    choices = []
    picks = {}
    for rev, f in FRACTIONS:
        q = z[(z.reverse == rev) & (z.fraction == f)]
        if (
            not np.array_equal(q.key, t.key)
            or not np.array_equal(q.id, identifier(t))
            or not np.array_equal(q.fold, t.fold)
        ):
            raise ValueError("Lost alignment")
        for k in rules(q):
            if not np.isfinite(q[k]).all():
                raise ValueError("Missing prediction")
            ids = []
            for fold in range(4):
                sel = (
                    q[q.fold == fold]
                    .sort_values([k, "key"], ascending=[False, True])
                    .head(5)
                )
                if len(sel) != 5:
                    raise ValueError("Wrong budget")
                ids += sel.id.tolist()
                choices.append(
                    sel[META].assign(rule=k, score=sel[k], position=np.arange(1, 6))
                )
            if not rev and f == 1:
                picks[k] = ids
    return pd.concat(choices, ignore_index=True), picks


def receipt():
    paths = [
        P / "panel.json",
        P / "scores.csv.gz",
        P / "choices.csv.gz",
        P / "training.csv",
        P / "weights.csv",
        ROUND / "picks.json",
        ROUND / "round.json",
        HERE / "first_fit.py",
        HERE / "controller_fit.py",
        s.LUNG / "current_v17/mixture_rules.py",
        s.LUNG / "measurement_plan/proposal_model.py",
    ]
    meta = {p.name: stamp(p) for p in paths}
    meta["runs"] = {p.name: stamp(p) for p in sorted((P / "runs").glob("*.json.gz"))}
    t = s.table(P / "training.csv")
    if len(set(t.run)) != 32 or set(meta["runs"]) != {
        v + ".json.gz" for v in t[t.completed].run
    }:
        raise ValueError("Missing or stale training runs")
    return meta


def frozen():
    t, data = r.locked()
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Predictions changed")
    z = s.table(P / "scores.csv.gz")
    q, b = select(z, t)
    save("choices.csv.gz", q, True)
    save(ROUND / "picks.json", b, True)
    return t, data, z, q


def run(only, refit, check):
    t, data = r.locked()
    study = w.study(t)
    records = [
        one(t, data, study, k, f, rev, refit, check)
        for rev, f in FRACTIONS
        for k in (only if only else range(4))
    ]
    if only:
        return
    z, stat, weight = [
        pd.concat(parts, ignore_index=True) for parts in zip(*records, strict=True)
    ]
    z = z.sort_values(["reverse", "fraction", "key"]).reset_index(drop=True)
    q, b = select(z, t)
    info = {
        "title": TITLE,
        "design": "Earlier measurement given to the method. Keep related drugs in the same held group. Five choices per group.",
        "source": "research/treatment/current_v17/FIRST_PLAN.md",
        "endpoint": TITLE + " in a historical screen. Laboratory measurements only.",
    }
    for path, value in [
        ("scores.csv.gz", z),
        ("choices.csv.gz", q),
        ("training.csv", stat),
        ("weights.csv", weight),
        (ROUND / "round.json", info),
        (ROUND / "picks.json", b),
    ]:
        save(path, value, check)
    save("lock.json", receipt(), check)
    frozen()
    print(D, len(b), "rankings", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--only", nargs="+", type=int, choices=range(4))
    a.add_argument("--refit", action="store_true")
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
