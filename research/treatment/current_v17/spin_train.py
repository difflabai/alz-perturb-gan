"""Learn a 16-way mixture using paired OP3 and LINCS records from the training drugs only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import rankdata

import blood_bridge as br
import blood_first as bf
import blood_lab as bl
import spin_screen as ss
from spin_screen import HERE, ROOT, D, bs, load, save, stamp

SEED = 20261222
SEEDS = br.SEEDS
SPACES = ("landmark", "expanded")
G = ("generated", "direct", "projected", "vehicle")
METHODS = ("library", "center", "whiten", "ridge", *G)
NAMES = tuple(s + "_" + x for s in SPACES for x in METHODS)
PRIMARY = "search"
RIVALS = ("best", "uniform", "elite", "nnls", "local", "random")
SIZES = (1, 2, 3)
COHORT = bf.ba.bd.TRAIN[0]
ANALYSIS = ("search", "forced", "random", "local")
UNIT = bf.ba.unit


def split(train):
    # Assign entire families in a reproducible random order. Nest the subsets.
    rng = np.random.default_rng(SEED)
    if train.family.isna().any() or not train.inchikey.is_unique:
        raise ValueError("Missing family or duplicate compound")
    groups = rng.permutation(sorted(train.family.unique()))
    code = train.family.map({k: i for i, k in enumerate(groups)}).to_numpy()
    fold = code % 5
    if len(groups) < 30 or set(fold) != set(range(5)):
        raise ValueError("Too few families")
    return [(fold, code < len(groups) * j / 3) for j in SIZES]


def lincs(t, x, ids):
    if (
        not t.index.equals(pd.RangeIndex(len(t)))
        or len(t) != len(x)
        or not t.sig_id.is_unique
    ):
        raise ValueError("Mismatched rows")
    use = t[t.inchikey.isin(ids)]
    if set(use.inchikey) != set(ids) or not ids.is_unique:
        raise ValueError("Missing signatures")
    lines = use.groupby("inchikey").cell_iname.transform("nunique").to_numpy()
    rep = use.groupby(["inchikey", "cell_iname"]).row.transform("size").to_numpy()
    w = 1.0 / (lines * rep)
    loc = ids.get_indexer(use.inchikey)
    np.testing.assert_allclose(np.bincount(loc, weights=w), 1.0)
    mean = np.zeros((len(ids), x.shape[1]))
    np.add.at(mean, loc, UNIT(x[use.index]) * w[:, None])
    return UNIT(mean)


def genes(panel, space):
    if space not in SPACES:
        raise ValueError("Unexpected panel")
    keep = (
        panel.landmark.to_numpy(bool)
        if space == SPACES[0]
        else np.ones(len(panel), bool)
    )
    return panel.gene[keep], keep


def gemma(state, values, which, ix, ext=False):
    result = {}
    for k in G:
        matrix = values[k if k == "vehicle" else f"{state}_{k}"]
        z = matrix[1:] - matrix[0] if ext else matrix[:-1] - matrix[-1]
        result[k] = UNIT(z[which][:, ix])
    return result


def observed(folder, symbols, labels):
    panel, t, x, _ = next(bl.profiles(folder, symbols))
    if panel != "myeloid" or not labels.is_unique:
        raise ValueError("Bad OP3 grouping")
    donors = []
    for _, v in t[t.kind == "test"].groupby("unit"):
        donors.append(
            x[
                v.reset_index()
                .set_index("drug", verify_integrity=True)
                .loc[labels, "index"]
            ]
        )
    if len(donors) != 3:
        raise ValueError("Wrong donor count")
    return np.stack(donors)


def training(folder):
    ss.frozen()
    axes, c, values = bf.frozen()
    table = load("train.csv")
    train = table[table.training].reset_index(drop=True)
    if set(train.family) & set(load("test.csv").family):
        raise ValueError("Family overlap")
    idx = pd.Index(c.inchikey).get_indexer(train.inchikey)
    if idx.min() < 0 or not np.array_equal(c.drug.iloc[idx], train.drug):
        raise ValueError("Wrong training compounds")
    panel = load("panel.csv")
    _, s, x, g = bs.panels(folder, True)
    columns = pd.Index(g.gene).get_indexer(panel.gene)
    if columns.min() < 0 or not np.array_equal(
        g.landmark.iloc[columns], panel.landmark
    ):
        raise ValueError("Panel mismatch")
    y = observed(folder, panel.gene, pd.Index(train.drug))
    parts = {}
    for space in SPACES:
        names, mask = genes(panel, space)
        feats = lincs(s, x[:, columns[mask]], pd.Index(train.inchikey))
        ix = axes.index.get_indexer(names)
        if ix.min() < 0:
            raise ValueError("Missing gene")
        parts[space] = (feats, UNIT(y[:, :, mask]), gemma(COHORT, values, idx, ix))
    return train, parts


def transform(a, obs, x):
    if (
        obs.ndim != 3
        or obs.shape[1:] != a.shape
        or x.shape[1] != a.shape[1]
        or len(a) < 3
    ):
        raise ValueError("Invalid transfer")
    z = x - a.mean(0)
    scale = a.std(0)
    floor = 0.5 * np.median(scale[scale > 0])
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Constant features")
    u = a - a.mean(0)
    y = obs.mean(0)
    dual = np.linalg.solve(u @ u.T + np.eye(len(a)), y - y.mean(0))
    return {
        "library": UNIT(x),
        "center": UNIT(z),
        "whiten": UNIT(z / np.maximum(floor, scale)),
        "ridge": UNIT((z @ u.T) @ dual),
    }


def features(ref, pred):
    if tuple(pred) != METHODS:
        raise ValueError("Feature order")
    m = np.stack([pred[k] for k in METHODS])
    # Each drug on each donor is compared against forecasts for every held drug.
    return np.stack([ref @ np.ascontiguousarray(h.T) for h in m], axis=-1)


def votes(cos):
    q = cos.shape[-3]
    if q < 2 or cos.shape[-2] != q or not np.isfinite(cos).all():
        raise ValueError("Use square groups")
    return (rankdata(cos, axis=-2, method="average") - (q + 1) / 2) / (q - 1)


def margin(z):
    # Put the held drug first in every pair. Keep all rivals and all donors.
    if z.ndim != 4 or z.shape[1] != z.shape[2]:
        raise ValueError("Expected donor x query x candidate x feature")
    n = z.shape[1]
    ix, j = np.nonzero(~np.eye(n, dtype=bool))
    return (z[:, ix, ix, :] - z[:, ix, j, :]).reshape(z.shape[0], n, n - 1, -1)


def validation(parts, fold, keep):
    out = []
    for k in range(5):
        train = np.flatnonzero((fold != k) & keep)
        test = np.flatnonzero((fold == k) & keep)
        if min(len(train), len(test)) < 3 or len(np.intersect1d(train, test)) > 0:
            raise ValueError("Incomplete fold")
        z = []
        for space in SPACES:
            x, y, fc = parts[space]
            model = transform(x[train], y[:, train], x[test])
            model.update({j: v[test] for j, v in fc.items()})
            z.append(features(y[:, test], model))
        out.append(margin(votes(np.concatenate(z, axis=-1))))
    return out


def results(data):
    x = np.vstack([z.reshape(-1, 16) for z in data])
    w = np.concatenate(
        [np.full(z.shape[:3], 1 / (len(z) * z.shape[2])).ravel() for z in data]
    )
    w /= w.sum()
    sw = np.sqrt(w)
    fit, _ = nnls(sw[:, None] * x, sw, maxiter=1000)
    if fit.sum() == 0:
        raise ValueError("No informative margin")

    def score(weights):
        v = np.atleast_2d(weights)
        gain = x @ v.T
        return w @ ((gain > 1e-12) + 0.5 * (abs(gain) <= 1e-12))

    return score, fit / fit.sum()


def optimize(margins, j, refit, check):
    score, fit = results(margins)
    start = np.vstack(
        [
            np.eye(16),
            np.full((1, 16), 1 / 16),
            np.random.default_rng(SEED + j).dirichlet(np.ones(16), 239),
        ]
    )
    value = score(start)
    best = np.argsort(-value, kind="stable")[:24]
    w = start[best]
    center = w.mean(0)
    scale = max(abs(w - center).max(), 1e-6)
    example = (w - center) / scale
    result = {
        **dict(zip(NAMES, np.eye(16), strict=True)),
        "uniform": start[16],
        "best": w[0],
        "elite": center,
        "nnls": fit,
    }
    logs = []
    for seed in SEEDS:
        path = ROOT / "search" / f"{j}-{seed}.json"
        record = br.attempt(example, seed, path, refit, check)
        rng = np.random.default_rng([SEED, j, seed])
        banks = {
            "random": rng.dirichlet(np.ones(16), 24),
            "local": br.simplex(
                w[rng.integers(0, 24, size=24)] + rng.normal(size=w.shape) * w.std(0)
            ),
        }
        for r in record["steps"]:
            raw = np.array(r["raw"])
            if raw.shape != (24, 16) or not np.isfinite(raw).all():
                raise ValueError("Invalid proposals")
            forced = br.simplex(center + scale * raw)
            for k, b in {"forced": forced, **banks}.items():
                s = score(b)
                ix = s.argmax()
                extra = s[ix] - value[best[0]]
                logs.append(
                    {
                        "size": j,
                        "seed": seed,
                        "search": k,
                        "step": r["step"],
                        "start": value[best[0]],
                        "proposed": s[ix],
                        "gain": extra,
                        "improved": extra > 1e-12,
                        "distinct": len(np.unique(b.round(9), axis=0)),
                    }
                )
                if r["step"] == 1200:
                    if k == "forced":
                        result[f"forced_{seed}"] = b[ix]
                    name = PRIMARY if k == "forced" else k
                    result[f"{name}_{seed}"] = b[ix] if extra > 1e-12 else w[0]
    for k in ANALYSIS:
        result[k] = np.mean([result[f"{k}_{s}"] for s in SEEDS], 0)
    weights = pd.DataFrame.from_dict(result, orient="index", columns=NAMES)
    np.testing.assert_allclose(weights.sum(1), 1.0)
    if (weights < 0).any(axis=None) or not np.isfinite(weights).all(axis=None):
        raise ValueError("Invalid weight")
    weights.insert(0, "performance", score(weights.to_numpy()))
    weights.insert(0, "size", j)
    return weights.rename_axis("method").reset_index(), pd.DataFrame(logs)


def evidence():
    sources = [
        "spin_screen.py",
        "spin_train.py",
        "blood_lab.py",
        "blood_bridge.py",
        "spin/source.json",
        "blood/second/source.json",
        "blood/forecast.json",
        "spin/folds.csv",
        "spin/weights.csv",
        "spin/search.csv",
    ]
    sources += ["spin/search/" + f"{j}-{s}.json" for j in SIZES for s in SEEDS]
    common = ["measurement_plan/proposal_model.py", "repurpose/release.py"]
    return {
        "source": {k: stamp(HERE / k) for k in sources},
        "common": {k: stamp(bs.LUNG / k) for k in common},
    }


def locked():
    ss.frozen()
    if json.loads((ROOT / "training.json").read_text()) != evidence():
        raise ValueError("Training changed")
    return load("weights.csv")


def run(folder, refit, check):
    t, parts = training(folder)
    logs = []
    tables = []
    splits = []
    for j, (fold, keep) in enumerate(split(t), start=1):
        splits.append(t.assign(size=j, included=keep, fold=fold))
        margins = validation(parts, fold, keep)
        a, b = optimize(margins, j, refit, check)
        a.insert(2, "compounds", int(keep.sum()))
        tables.append(a)
        logs.append(b)
        print(
            D,
            j,
            keep.sum(),
            a.loc[
                a.method.isin(RIVALS + (PRIMARY, "forced")), ["method", "performance"]
            ]
            .round(4)
            .T.to_string(index=False, header=False),
            flush=True,
        )
    save("folds.csv", pd.concat(splits, ignore_index=True), check)
    save("weights.csv", pd.concat(tables, ignore_index=True), check)
    save("search.csv", pd.concat(logs, ignore_index=True), check)
    save("training.json", evidence(), check)
    locked()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.cache, a.refit, a.check)
