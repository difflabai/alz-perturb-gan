"""Build control-aware scores using only other families' adjudicated measurements."""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import recheck_fit as old
from recheck_fit import FRAC, first, prepare
from recheck_read import CROSS, HEAD, LATER, NO, OPEN, YES, ids
from three_base import HERE, D, save, stamp, table

P = HERE / "components"
BASE = old.P
SEED = 20261220
MODELS = [
    "First logistic",
    "First forest",
    "First boosting",
    "Full logistic",
    "Full forest",
]
OPS = ["Joint", "Product", "Minimum", "Average"]
TASKS = ["Complete"] + ["Requirement " + str(a) for a in LATER]
CLEAR = "Readable"
FEATURES = [a + " " + b for a in ("Joint", "Product", "Minimum") for b in MODELS] + [
    "Product consensus"
]
SINGLE = [a + " " + b for a in OPS for b in MODELS] + ["Product consensus"]
OLD = old.FEATURES


def receipt():
    return {
        p.name: stamp(p)
        for p in [
            HERE / "COMPONENT_PLAN.md",
            HERE / "component_data.py",
            HERE / "recheck_fit.py",
            HERE / "recheck_read.py",
            HERE / "warning_model.py",
            BASE / "lock.json",
            BASE / "panel.json",
        ]
    }


def inputs():
    t, a, q, x, y = old.r.frozen()
    if json.loads((BASE / "lock.json").read_text()) != old.receipt():
        raise ValueError("Verify first comparison")
    v = table(BASE / "later.csv.gz")
    req = v.pivot(index="sid", columns="aid", values="call").loc[t.sid, LATER]
    if not req.isin([YES, NO, OPEN]).all().all():
        raise ValueError("Missing component")
    recorded = [ids.calls.require(list(row)) for row in req.to_numpy()]
    if not np.array_equal(recorded, y.result):
        raise ValueError("Unexpected requirement")
    labels = np.column_stack([y.result.eq(YES), req.eq(YES), y.result.ne(OPEN)])
    if not np.array_equal(labels[:, 0], labels[:, 1:-1].all(1)):
        raise ValueError("Wrong joint label")
    static = x[HEAD + CROSS].to_numpy(float)
    if np.isinf(static).any():
        raise ValueError("Unbounded input")
    return t, prepare(t, a, q, x), static, labels


def forest(x, y, z):
    if np.unique(y).size < 2:
        return np.full(len(z), float(y.mean()))
    rf = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=5,
        random_state=SEED,
        n_jobs=1,
    )
    return rf.fit(x, y.astype(int)).predict_proba(z)[:, 1]


def boost(x, y, z):
    if np.unique(y).size < 2:
        return np.full(len(z), float(y.mean()))
    model = HistGradientBoostingClassifier(
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=15,
        learning_rate=0.08,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    )
    return model.fit(x, y.astype(int)).predict_proba(z)[:, 1]


def fill(a, b):
    med = np.array(
        [np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0 for x in a.T]
    )

    def one(x):
        return np.column_stack([np.where(np.isfinite(x), x, med), ~np.isfinite(x)])

    return one(a), one(b)


def derive(raw):
    if (
        raw.ndim != 3
        or raw.shape[1:] != (len(TASKS), len(MODELS))
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > 1 + 1e-10
    ):
        raise ValueError("Invalid activity probabilities")
    p = raw[:, 1:, :]
    z = np.column_stack(
        [
            raw[:, 0, :],
            p.prod(axis=1),
            p.min(axis=1),
            p.mean(axis=1),
            p.mean(axis=2).prod(axis=1),
        ]
    )
    return pd.DataFrame(z, columns=SINGLE)


def bank(study, static, tr, te, targets):
    if targets.shape != (len(tr), len(TASKS) + 1) or not np.array_equal(
        targets[:, 0], targets[:, 1:-1].all(1)
    ):
        raise ValueError("Rows or tasks missing")
    if set(study.family[tr]) & set(study.family[te]) or len(set(study.group[tr])) < 2:
        raise ValueError("Check split")
    a, b = fill(static[tr], static[te])
    raw = []
    for y in targets[:, :-1].T:
        x, z, *_ = study.design(tr, te, y)
        raw.append(
            np.column_stack(
                [
                    first.logistic(a, y, b),
                    forest(a, y, b),
                    boost(a, y, b),
                    first.logistic(x, y, z),
                    forest(x, y, z),
                ]
            )
        )
    data = np.stack(raw, axis=1)
    probs = derive(data)
    for j, label in enumerate(TASKS[1:], 1):
        for i, name in enumerate(MODELS):
            probs[label + " " + name] = data[:, j, i]
    probs[CLEAR] = first.logistic(a, targets[:, -1], b)
    return probs


def split(study, tr, te):
    g = study.group[tr]
    for k in np.unique(g):
        yield np.flatnonzero(g != k), np.flatnonzero(g == k)


def one(t, study, static, tr, te, labels):
    if labels.shape != (len(tr), len(TASKS) + 1):
        raise ValueError("Unexpected supervision")

    # For a training item, leave its entire inner group out of all the fits.
    def part(train, query, target, trainrow):
        q = bank(study, static, train, query, target)
        return q.assign(key=t.key.iloc[query].to_numpy(), idx=query, training=trainrow)

    oof = [part(tr[i], tr[j], labels[i], True) for i, j in split(study, tr, te)]
    test = part(tr, te, labels, False)
    row = pd.concat(oof + [test], ignore_index=True).sort_values(
        "idx", ignore_index=True
    )
    if (
        not np.array_equal(row.idx, np.sort(np.r_[tr, te]))
        or not np.isfinite(row[SINGLE].to_numpy()).all()
    ):
        raise ValueError("Broken row predictions")
    return row


def scramble(g, y, k):
    v = y.copy()
    rng = np.random.default_rng(SEED + k)
    for f in np.unique(g):
        v[g == f] = rng.permutation(v[g == f], axis=0)
    return v


def filename(k, f, shuffle):
    return (
        P
        / "predictions"
        / (f"{k}-{int(f * 100)}-" + ("shuffle" if shuffle else "fit") + ".csv.gz")
    )


def jobs(k):
    return [(k, f, False) for f in FRAC] + [(k, 1.0, True)]


def record(t, study, static, labels, k, f, shuffle, refit, check):
    file = filename(k, f, shuffle)
    tr, te = study.split(k, f)
    v = labels[tr]
    if shuffle:
        v = scramble(study.group[tr], v, k)
    if refit and (check or not file.is_file()):
        pred = one(t, study, static, tr, te, v)
        save(file, pred, check)
    q = table(file)
    if (
        not np.array_equal(q.idx, np.sort(np.r_[tr, te]))
        or not np.array_equal(q.key, t.key.iloc[q.idx])
        or not np.array_equal(q.idx[q.training], tr)
        or not np.array_equal(q.idx[~q.training], te)
    ):
        raise ValueError("Check out-of-family predictions")
    if not np.isfinite(q[SINGLE + [CLEAR]].to_numpy()).all():
        raise ValueError("Nonfinite")
    print(D, k, f, shuffle, len(q), flush=True)
    return file


def manifest():
    return {
        "sources": receipt(),
        "files": {
            filename(*j).name: stamp(filename(*j)) for k in range(4) for j in jobs(k)
        },
    }


def frozen():
    if json.loads((P / "inputs.json").read_text()) != manifest():
        raise ValueError("Changed training scores")
    return inputs()


def run(refit, check, only):
    t, study, static, labels = inputs()
    for k in only if only else range(4):
        for job in jobs(k):
            record(t, study, static, labels, *job, refit, check)
    if not only:
        save(P / "inputs.json", manifest(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--only", type=int, choices=range(4), nargs="+")
    run(**vars(p.parse_args()))
