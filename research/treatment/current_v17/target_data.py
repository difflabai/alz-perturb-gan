"""Freeze coverage, target summaries and disjoint family folds before prediction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import formulation_profiles as u
    import molecule_data as m
require_local(m, u, m.a)
a, s, D, HERE, K, INPUTS, ID = m.a, m.s, m.D, m.HERE, m.K, m.INPUTS, m.ID
P = HERE / "target_forecast"
LOCK = P / "inputs.json"
PLAN = HERE / "TARGET_FORECAST_PLAN.md"
DELTA = u.P / u.INPUT / "differences.csv.gz"
TABLES = [
    (HERE / "everyday/targets.csv", "parent", "drug", "gene"),
    (HERE.parent / "trial_effects/targets.csv", "parent", "name", "genes"),
    (HERE.parent / "repurpose/mechanisms.csv", "key", "name", "gene"),
]
if D == "osteo":
    TABLES.append((HERE / "comparators/targets.csv", "parent", "drug", "gene"))
PREV = m.P / "queries.csv"
FILES = [
    Path(__file__),
    PLAN,
    DELTA,
    u.LOCK,
    PREV,
    a.OUT / "pairs.csv",
    HERE / "molecule_data.py",
    *[p for p, *_ in TABLES],
]
ADD = {
    "tozorakimab": "IL33",
    "hydromethylthionine": "MAPT",
    "arzoxifene": "ESR1|ESR2",
    "bazedoxifene": "ESR1|ESR2",
    "lasofoxifene": "ESR1|ESR2",
}
GROUPS = [
    {"itepekimab", "tozorakimab", "astegolimab"},
    {"semagacestat", "scyllo_inositol", "lanabecestat", "verubecestat", "donanemab"},
    {"ceperognastat", "hydromethylthionine"},
    {"riluzole", "troriluzole"},
]
N = {"copd": (47, 20, 40, 5), "osteo": (14, 11, 12, 2), "alz": (41, 32, 26, 14)}[D]


def tags():
    out = []
    for path, pid, name, genes in TABLES:
        z = pd.read_csv(
            path, usecols=[pid, name, genes], dtype=str, keep_default_na=False
        )
        for k, n, g in z[[pid, name, genes]].itertuples(index=False, name=None):
            if g:
                out.append((k, n.lower().replace(" ", "_"), g.split("|")))
    return out


def assign(key, drug, tags):
    names = {drug.lower().replace(" ", "_")}
    if D == "osteo":
        names.add(drug.lower().replace("ic acid", "ate"))
    g = {t for k, n, symbols in tags if k == key or n in names for t in symbols if t}
    extra = ""
    if "IL33R" in g:
        extra = "IL33R alias"
        g.remove("IL33R")
        g.add("IL1RL1")
    if not g and drug in ADD:
        g.update(ADD[drug].split("|"))
        extra = (
            "intended pathway"
            if drug == "hydromethylthionine"
            else "family proxy"
            if D == "osteo"
            else "published target"
        )
    return sorted(g), extra


def group(frame):
    clusters = {k: {k} for k in frame.key}
    first = {}
    for r in frame.itertuples():
        names = {("gene", t) for t in r.targets.split("|") if t}
        names.update(("panel", i) for i, g in enumerate(GROUPS) if r.drug in g)
        names.update(
            (col, getattr(r, col)) for col in ("prior", "bone") if getattr(r, col)
        )
        for name in names:
            old = first.setdefault(name, r.key)
            merged = clusters[r.key] | clusters[old]
            for key in merged:
                clusters[key] = merged
    return frame.key.map({k: min(v) for k, v in clusters.items()})


def panel():
    trials = a.panel()
    prev = a.read(PREV)
    if not prev.trial.is_unique or set(prev.trial) - set(trials.trial):
        raise ValueError("Changed structure panel")
    pd.testing.assert_frame_equal(
        trials.set_index("trial").loc[prev.trial, ["key", "x"]],
        prev.set_index("trial")[["key", "x"]],
        check_exact=True,
    )
    prior = prev.set_index("key").family.to_dict()
    if prev.groupby("key").family.nunique().max() != 1:
        raise ValueError("Multiple structure families")
    t = tags()
    diff = a.read(DELTA).set_index("gene", verify_integrity=True)[INPUTS].astype(float)
    if not np.isfinite(diff).all().all():
        raise ValueError("Invalid tissue values")
    rows = []
    for r in trials.drop_duplicates("key").itertuples():
        genes, manual = assign(r.key, r.drug, t)
        seen = sorted(set(genes) & set(diff.index))
        val = diff.loc[seen].abs().mean()
        rows.append(
            dict(
                key=r.key,
                drug=r.drug,
                targets="|".join(genes),
                used="|".join(seen),
                manual=manual,
                prior=prior.get(r.key, ""),
                bone=getattr(r, "group", ""),
                covered=bool(seen),
                structure=r.key in prior,
                **val.to_dict(),
            )
        )
    keys = pd.DataFrame(rows)
    keys["family"] = group(keys)
    keys["fold"] = keys.family.map(m.folds(keys))
    x = trials[["trial", "key", "x", "y"]].merge(
        keys, on="key", validate="m:1", how="left"
    )
    if (len(x), len(keys), sum(x.structure), sum(x.covered & ~x.structure)) != N or set(
        x.loc[x.structure, "trial"]
    ) != set(prev.trial):
        raise ValueError("Coverage changed")
    return keys, x


def freeze(check=True, profile=True):
    if profile:
        u.frozen()
    keys, x = panel()
    a.publish(P / "drugs.csv", keys, check)
    a.publish(P / "queries.csv", x.drop(columns="y"), check)
    files = [*FILES, P / "drugs.csv", P / "queries.csv"]
    a.publish(
        LOCK,
        {
            "data": {str(p.relative_to(HERE.parent)): s.digest(p) for p in files},
            "release": a.release.WHEEL_SHA256,
        },
        check,
    )
    return x


def split(df, fold, half=False):
    train, held = m.split(df, fold, half)
    # Carry the availability flag without passing held outcomes into any encoder.
    held["covered"] = df.loc[held.index, "covered"]
    return train, held


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    x = freeze(cli.parse_args().check)
    print(
        D,
        len(x),
        x.key.nunique(),
        x.family.nunique(),
        x.covered.sum(),
        x[x.covered].key.nunique(),
        int((x.covered | x.structure).sum()),
    )
    print(
        [
            (len(t), t.key.nunique(), t[t.covered].key.nunique(), len(h))
            for half in [False, True]
            for t, h in [split(x, k, half) for k in range(K)]
        ]
    )
