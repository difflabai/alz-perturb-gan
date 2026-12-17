"""Freeze every top ten on the same predefined sets before comparing outcomes."""

import argparse
import itertools

import numpy as np
import pandas as pd
from scipy.linalg import solve

from study import (
    ALL,
    BASE,
    CONFIG,
    DIRECT,
    EXTRA,
    GEN,
    HERE,
    MAIN,
    MODES,
    OLD,
    PRES,
    ROOT,
    SAVED,
    SEEDS,
    SHUF,
    STUDY,
    K,
    digest,
    measured,
    modelname,
    models,
    pools,
    read,
    save,
    sensitive,
    sizes,
)


def data(percent):
    t = read(HERE / f"features_{percent}.csv.gz")
    if not t.outcome.isna().equals(t.fold.lt(0)) or not t.key.is_monotonic_increasing:
        raise ValueError("Incorrect fold")
    return t, np.tanh(10 * (t[models].to_numpy() - t.center.to_numpy()[:, None]))


def fitted(t, x):
    tr = t.fold.ge(0).to_numpy()
    y = t.outcome.to_numpy()[tr]
    has = t.available.to_numpy()

    def ridge(z):
        m = z[tr].mean(axis=0)
        v = z[tr] - m
        b = solve(v.T @ v + np.eye(v.shape[1]), v.T @ (y - y.mean()), assume_a="pos")
        return y.mean() + (z[~tr] - m) @ b

    scrambled = x.copy()
    rng = np.random.default_rng(221217)
    for w in [tr, ~tr]:
        index = np.flatnonzero(has & w)
        scrambled[index, 13:] = x[rng.permutation(index), 13:]
    return {
        BASE: ridge(x[:, :13]),
        EXTRA: ridge(x),
        PRES: ridge(np.column_stack([x[:, :13], has])),
        SHUF: ridge(scrambled),
    }


def gan(t, x, mode, seed):
    prefix = f"{mode}_{seed}"
    z = x[t.fold.lt(0)].copy()
    if mode == "without":
        z[:, 13:] = 0
    a = read(HERE / (prefix + "_weights.csv")).set_index("method")
    if not a.index.is_unique or list(a) != models or MAIN not in a.index or len(a) != 8:
        raise ValueError("Missing weights")
    y = {modelname(k, mode, seed): z @ w for k, w in zip(a.index, a.to_numpy())}
    z[:, sensitive] = z[:, measured]
    y[modelname("Measured swap", mode, seed)] = z @ a.loc[MAIN].to_numpy()
    return y


def flat():
    t, x = data(100)
    m = t[t.fold.lt(0)].reset_index(drop=True)
    s = m[models].copy()
    for f in sizes:
        sub, v = data(f)
        if not sub.loc[sub.fold.lt(0), "key"].reset_index(drop=True).equals(m.key):
            raise ValueError("Study membership changed")
        for method, values in fitted(sub, v).items():
            if f == 100 or method in [BASE, EXTRA]:
                s[method if f == 100 else f"{method} • {f}%"] = values
    for mode, seed in itertools.product(MODES, SEEDS):
        for name, scores in gan(t, x, mode, seed).items():
            s[name] = scores
    prev = read(OLD / "rankings.csv")
    prev = prev[prev.role.eq("listed")].reset_index(drop=True)
    if not prev.key.equals(m.key):
        raise ValueError("Wrong earlier panel")
    s = pd.concat([s, prev.iloc[:, 4:].add_prefix(SAVED)], axis=1)
    if not np.isfinite(s.to_numpy()).all() or not s.columns.is_unique:
        raise ValueError("Incomplete scores")
    a = read(HERE / "profiles.csv").set_index("key").loc[m.key]
    s[DIRECT] = a.direct.to_numpy()
    s[GEN] = a.separate.to_numpy()
    s.insert(0, "key", m.key)
    return s


def rankings(s):
    a = read(HERE / "profiles.csv")
    observed = set(a.loc[a.used.gt(0), "key"])
    if not s.key.is_unique or not s.key.is_monotonic_increasing:
        raise ValueError("Use key order for ties")
    if not all(
        set(s.key[s[k].notna()]) == observed & set(s.key) for k in (DIRECT, GEN)
    ):
        raise ValueError("Profile mask")
    allsets = pools()
    for name, keys in list(allsets.items()):
        allsets[name + " • profiles"] = keys & observed
    tasks = {}
    for scope, keys in allsets.items():
        if len(keys) < K:
            continue
        r = s[s.key.isin(keys)]
        if len(r) != len(keys):
            raise ValueError("Nonmatching keys")
        tasks[scope] = {
            k: r.key.iloc[np.argsort(-r[k].to_numpy(), kind="stable")[:K]].tolist()
            for k in s.columns[1:]
            if r[k].notna().all()
        }
    return tasks


def locked():
    names = [
        "PLAN.md",
        "study.py",
        "extract.py",
        "features.py",
        "fit.py",
        "freeze.py",
        "profiles.csv",
        "by_id.csv",
        "scores.csv.gz",
        "lists.json",
    ]
    for p in sizes:
        names.append(f"features_{p}.csv.gz")
    for prefix in (f"{m}_{s}" for m, s in itertools.product(MODES, SEEDS)):
        names.extend(
            prefix + suffix
            for suffix in [".json", "_draws.csv.gz", "_search.csv", "_weights.csv"]
        )
    paths = (
        [HERE / f for f in names]
        + [
            OLD / f
            for f in [
                "inputs.csv",
                "rankings.csv",
                "freeze.json",
                "contrasts.csv.gz",
                "search.py",
                "predictors.py",
                "release.py",
                "universe.csv",
            ]
        ]
        + [ROOT / "growth_transfer/families.csv", ROOT / "shared_tests/eligible.csv"]
    )
    import gzip
    import hashlib

    return {
        "study": STUDY,
        "version": CONFIG["release"],
        "recipe": CONFIG["recipe"],
        "threshold": CONFIG["cutoff"],
        "hashes": {
            str(p.relative_to(ROOT)): hashlib.sha256(
                gzip.decompress(p.read_bytes())
            ).hexdigest()
            if p.suffix == ".gz"
            else digest(p)
            for p in paths
        },
    }


def verify():
    save(locked(), "locked.json", True)
    s = read(HERE / "scores.csv.gz")
    save(rankings(s), "lists.json", True)
    return s


def run(check):
    s = flat()
    save(s, "scores.csv.gz", check)
    selections = rankings(s)
    save(selections, "lists.json", check)
    save(locked(), "locked.json", check)
    verify()
    print(STUDY, s.shape, len(selections[ALL]), len(selections))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
