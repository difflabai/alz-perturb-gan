"""Apply frozen models to an untouched-in-fitting panel. No new model selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from freeze import fitted, gan, verify
from study import (
    DIRECT,
    GEN,
    HERE,
    MODES,
    OLD,
    ROOT,
    SEEDS,
    STUDY,
    K,
    digest,
    models,
    read,
    roster,
    save,
)


def historic():
    t = roster()
    u = read(OLD / "universe.csv")
    g = (
        read(ROOT / "growth_transfer/families.csv")
        .set_index("key")
        .loc[u.key]
        .reset_index()
    )
    if not u.key.equals(g.key) or not u.inchikey.equals(g.inchikey):
        raise ValueError("Incorrect chemical registry")
    h = u[u.role.eq("history") & g.role.eq("development")][
        ["key", "name", "role", "inchikey"]
    ].copy()
    h["family"] = g.family
    if (
        len(h) != {"copd": 231, "osteo": 88, "alz": 67}[STUDY]
        or set(h.family) & set(t.family)
        or not h.key.is_unique
    ):
        raise ValueError("Family overlap")
    h["index"] = h.index
    h["fold"] = -1
    return h.reset_index(drop=True)


def extra(h, matrix, registry):
    import h5py

    from extract import IDENTITY, MATRIX, project

    if digest(matrix) != MATRIX or digest(registry) != IDENTITY:
        raise ValueError("Source change")
    g = read(registry)
    ids = (
        h[["key", "inchikey"]]
        .merge(g[["key", "inchikey", "CID"]], on=["key", "inchikey"], validate="1:m")
        .sort_values("CID")
        .reset_index(drop=True)
    )
    if len(ids) != g.key.isin(h.key).sum():
        raise ValueError("Identity check")
    a = (
        read(OLD / "contrasts.csv.gz")
        .set_index("gene")[["direct", "separate"]]
        .dropna()
    )
    with h5py.File(matrix, "r") as f:
        gene = pd.Index(f["var/_index"].asstr()[:])
        line = pd.Index(f["obs/_index"].asstr()[:])
        if not line.str.fullmatch(r"[0-9]+::THP-1::24h::10000\.0").all():
            raise ValueError("Experimental setting")
        names = a.index.intersection(gene, sort=False)
        rows = line.str.split("::").str[0].astype(int).get_indexer(ids.CID)
        cols = gene.get_indexer(names)
        if min(rows) < 0 or min(cols) < 0:
            raise ValueError("Missing IDs")
        m = np.stack([f["layers/logFC"][i, :][cols] for i in rows]).astype(float)
    n, good, v, z = project(m, a.loc[names].to_numpy())
    ids["usable"] = good
    ids["genes"] = n
    ids["total"] = len(names)
    ids[["direct", "separate"]] = v
    df = ids.groupby("key").agg(
        ids=("CID", "size"),
        used=("usable", "sum"),
        direct=("direct", "mean"),
        separate=("separate", "mean"),
    )
    p = h[["key", "name", "family", "role", "fold"]].join(df, on="key", validate="1:1")
    p[["ids", "used"]] = p[["ids", "used"]].fillna(0).astype(int)
    m = np.zeros((len(h), len(names)))
    np.add.at(m, pd.Index(p.key).get_indexer(ids.key), z)
    m /= np.maximum(1, p.used.to_numpy()[:, None])
    return p, ids, m, names


def build(matrix, registry, work, products, bridge, check):
    from features import forecasts, matrices

    verify()
    h = historic()
    p, ids, m, names = extra(h, matrix, registry)
    _x, z, a, r = matrices(work, products, bridge)
    with np.load(work / (STUDY + ".npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(names, f["gene"])
    take = a.fold.ge(0)
    old = roster().loc[take]
    t = pd.concat([old, h], ignore_index=True)
    u = read(OLD / "inputs.csv").iloc[t["index"]].reset_index(drop=True)
    if (
        not u.key.equals(t.key)
        or not u.development.equals(t.outcome)
        or not t.fold.lt(0).equals(t.outcome.isna())
    ):
        raise ValueError("Label leakage")
    b = pd.concat([a.loc[take], p], ignore_index=True)
    base = forecasts(t, (u, z, b, np.vstack([r[take], m])))
    known = read(HERE / "features_100.csv.gz")
    oldrows = known[known.fold.ge(0)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        base.iloc[: len(oldrows)], oldrows, atol=1e-12, rtol=1e-12
    )
    hist = base.iloc[len(oldrows) :].reset_index(drop=True)
    if not hist.key.equals(h.key):
        raise ValueError("Key order")
    save(ids, "history_ids.csv", check)
    save(p, "history_profiles.csv", check)
    save(hist, "history_features.csv", check)
    return score(check)


def values():
    dev = read(HERE / "features_100.csv.gz")
    h = read(HERE / "history_features.csv")
    if (
        not h.key.equals(historic().key)
        or not h.outcome.isna().all()
        or not h.fold.eq(-1).all()
    ):
        raise ValueError("Unexpected test information")
    return pd.concat([dev[dev.fold.ge(0)], h], ignore_index=True)


def save_lists(s):
    use = s[DIRECT].notna()
    if (
        len(s) < K
        or not s.key.is_monotonic_increasing
        or not s.key.is_unique
        or not use.equals(s[GEN].notna())
    ):
        raise ValueError("Invalid scores")
    return {
        scope: {
            m: g.key.iloc[np.argsort(-g[m].to_numpy(), kind="stable")[:K]].tolist()
            for m in g.columns[1:]
            if g[m].notna().all()
        }
        for scope, g in [("all", s), ("profiles", s[use])]
        if len(g) >= K
    }


def score(check):
    verify()
    b = values()
    x = np.tanh(10 * (b[models].to_numpy() - b.center.to_numpy()[:, None]))
    s = b.loc[b.fold.lt(0), ["key", *models]].reset_index(drop=True)
    for method, result in fitted(b, x).items():
        s[method] = result
    for mode in MODES:
        for seed in SEEDS:
            for method, result in gan(b, x, mode, seed).items():
                s[method] = result
    if not np.isfinite(s[s.columns[1:]].to_numpy()).all():
        raise ValueError("Score gaps")
    p = read(HERE / "history_profiles.csv")
    if not p.key.equals(s.key):
        raise ValueError("Wrong drug order")
    s[DIRECT] = p.direct
    s[GEN] = p.separate
    save(s, "history_scores.csv", check)
    save(save_lists(s), "history_lists.json", check)
    files = [
        "HISTORY.md",
        "history.py",
        "history_ids.csv",
        "history_profiles.csv",
        "history_features.csv",
        "history_scores.csv",
        "history_lists.json",
        "locked.json",
    ]
    save({k: digest(HERE / k) for k in files}, "history_lock.json", check)
    print(STUDY, s.shape, p.direct.count())


def verify_history():
    verify()
    saved = json.loads((HERE / "history_lock.json").read_text())
    if any(digest(HERE / k) != v for k, v in saved.items()):
        raise ValueError("History predictions changed")
    s = read(HERE / "history_scores.csv")
    selections = save_lists(s)
    save(selections, "history_lists.json", True)
    return s, selections


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["matrix", "registry", "work", "products", "bridge"]:
        p.add_argument(name, nargs="?", type=Path)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    if opts.matrix:
        build(**vars(opts))
    else:
        score(True)
