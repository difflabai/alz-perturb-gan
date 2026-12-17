"""Freeze method choices using only the training counts and candidate features."""

import argparse
import json

import numpy as np
import pandas as pd

from image_common import (
    HERE,
    KEY,
    MODEL,
    MODS,
    SEEDS,
    SHIFT,
    SWAP,
    K,
    digest,
    read,
    save,
)

KEEP = 24
COLUMNS = [f"w{n + 1}" for n in range(16)]
BASIC = [
    "Example mean",
    "Unchanged examples",
    "Gaussian",
    "Uniform",
    "Random around examples",
]
META = KEY + ["prior", "rna_lines"]
WEIGHTS = ("draws_22.csv", "draws_251.csv", "spread_22.csv", "spread_251.csv")
SIZES = (25, 50, 75, 100)
LOCK = [
    "PLAN.md",
    "POSITIONS.md",
    "image_common.py",
    "extract_counts.py",
    "representations.py",
    "generator_study.py",
    "rank_images.py",
    "materials.csv",
    "plates.csv",
    "controls.csv.gz",
    "development.csv",
    "development_wells.csv.gz",
    "folds.csv",
    *[f"inputs_{n}.csv.gz" for n in SIZES],
    *WEIGHTS,
    "proposals.csv.gz",
    "search.csv",
    "weights.csv",
    "scores.csv.gz",
    "picks.csv",
    "curves.csv.gz",
    "../repurpose/search.py",
    "../repurpose/release.py",
    "../formulation.source.json",
    "../growth_transfer/model.py",
]


def frozen():
    return {f: digest(HERE / f) for f in LOCK}


def verify():
    if frozen() != json.loads((HERE / "frozen.json").read_text()):
        raise ValueError("Different lists or model inputs")


def transformed(q, swapped=False):
    cols = (
        MODS if not swapped else [*MODS[:-2], "CellGemma measured", "Combined measured"]
    )
    a = q[cols].to_numpy()
    base = q.loc[q.fold.ge(0), MODS].to_numpy()
    std = base.std(axis=0)
    if not np.isfinite(a).all() or not np.all(std > 0):
        raise ValueError("Invalid predictors")
    return np.tanh((a - base.mean(axis=0)) / std)


def fit_features(size):
    raw = read(HERE / f"inputs_{size}.csv.gz")
    if (
        not raw.key.is_monotonic_increasing
        or not raw.key.is_unique
        or not raw.fold.lt(0).equals(raw.target.isna())
        or not raw.low.isna().equals(raw.target.isna())
    ):
        raise ValueError("Hidden outcomes or tie order")
    return raw, transformed(raw)


def materialize(label, step, values):
    return pd.DataFrame(values, columns=COLUMNS).assign(search=label, step=step)


def picks(scores):
    if not np.isfinite(scores).all() or len(scores) < K:
        raise ValueError("Incomplete ranks")
    return np.argsort(-scores, axis=0, kind="stable")[:K]


def quality(raw, x, w, fold):
    mask = (raw.fold.between(0, 2) if fold == 2 else raw.fold.eq(fold)).to_numpy()
    if raw.target[mask].isna().any():
        raise ValueError("Held drug in scoring function")
    selected = picks(x[mask] @ w.T)
    value = raw.target[mask].to_numpy()[np.sort(selected, axis=0)].mean(axis=0)
    return np.argsort(-value, kind="stable"), value, selected


def examples_for(raw, x, seed):
    init = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    order, _, _ = quality(raw, x, init, 2)
    return init[order[:KEEP]]


def bank(seed, examples):
    g = read(HERE / f"draws_{seed}.csv")
    std = np.random.default_rng(seed + 13).standard_normal((KEEP, KEEP))
    avg = examples.mean(axis=0)
    normal = avg + std @ (examples - avg) / np.sqrt(KEEP - 1)
    out = {
        "Unchanged examples": examples,
        "Gaussian": normal.clip(-1, 1),
        "Uniform": np.random.default_rng(seed + 14).uniform(-1, 1, (KEEP, 16)),
    }
    for step in (300, 750, 1200):
        w = g.loc[g.step.eq(step), COLUMNS].to_numpy().copy(order="C")
        if w.shape != (KEEP, 16) or not np.isfinite(w).all() or (np.abs(w) > 1).any():
            raise ValueError("Incomplete draw")
        name = "" if step == 1200 else " " + str(step)
        centered = w - w.mean(axis=0)
        out[MODEL + name] = w
        out[SHIFT + name] = np.clip(examples + centered, -1, 1)
        if step == 1200:
            noise = np.random.default_rng(seed + 15).standard_normal((KEEP, 16))
            noise -= noise.mean(axis=0)
            noise *= np.linalg.norm(centered) / np.linalg.norm(noise)
            out["Random around examples"] = np.clip(examples + noise, -1, 1)
    return out


def stats(choices):
    sets = [set(s) for s in choices.T]
    overlap = [len(a & b) for j, a in enumerate(sets) for b in sets[:j]]
    return len({frozenset(s) for s in sets}), np.mean(overlap)


def search(seed, raw, x):
    e = examples_for(raw, x, seed)
    selected = {"Example mean": e.mean(axis=0)}
    banks = []
    rows = []
    actual = x[raw.fold.lt(0)]
    for name, w in bank(seed, e).items():
        banks.append(materialize(name, 0, w).assign(seed=seed))
        full = picks(actual @ w.T)
        total, overlap = stats(full)
        for fold, n in [(3, 4), (4, 1)]:
            order, y, choices = quality(raw, x, w, fold)
            count, share = stats(choices)
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "fold": fold,
                    "number": len(w),
                    "unique": len(np.unique(w, axis=0)),
                    "sd": w.std(axis=0).mean(),
                    "sets": count,
                    "intersection": share,
                    "best": y[order[0]],
                    "listed_sets": total,
                    "listed_shared": overlap,
                }
            )
            w = w[order[:n]]
        selected[name] = w[0]
    return selected, pd.concat(banks, ignore_index=True), pd.DataFrame(rows)


def simple(raw, x):
    a = raw.fold.ge(0)
    center = x[a].mean(axis=0)
    u = x[a] - center
    y = raw.loc[a, "target"].to_numpy()
    coef = np.linalg.solve(u.T @ u + np.eye(16), u.T @ (y - y.mean()))
    out = raw.loc[~a, [*META, *MODS, "Combined measured"]].copy()
    out["Average"] = x[~a].mean(axis=1)
    out["Ridge"] = (x[~a] - center) @ coef + y.mean()
    out["Ridge measured"] = (transformed(raw, True)[~a] - center) @ coef + y.mean()
    out["Constant"] = y.mean()
    return out


def choose(all_scores):
    rows = []
    for scope, table in [
        ("all", all_scores),
        ("no prior", all_scores[~all_scores.prior]),
    ]:
        for method in all_scores.columns[len(META) :]:
            t = table.iloc[picks(table[method].values)]
            rows.append(
                t[META].assign(
                    scope=scope,
                    method=method,
                    rank=np.arange(1, K + 1),
                    score=t[method],
                )
            )
    return pd.concat(rows, ignore_index=True)


def run(check):
    curves = []
    for size in SIZES:
        raw, x = fit_features(size)
        base = simple(raw, x)
        curves.append(base.assign(size=size))
    save("curves.csv.gz", pd.concat(curves, ignore_index=True), check)
    selections = []
    traces = []
    banks = []
    scores = base
    swap = transformed(raw, True)
    keep = raw.fold.lt(0)
    for seed in SEEDS:
        suffix = "" if seed == 22 else " repeat"
        selected, proposals, trace = search(seed, raw, x)
        banks.append(proposals)
        traces.append(trace)
        for method, w in selected.items():
            scores[method + suffix] = x[keep] @ w
            if method in (MODEL, SHIFT):
                scores[method + " " + SWAP + suffix] = swap[keep] @ w
            selections.append(
                dict(method=method, seed=seed, **dict(zip(MODS, w, strict=True)))
            )
    save("search.csv", pd.concat(traces, ignore_index=True), check)
    save("proposals.csv.gz", pd.concat(banks, ignore_index=True), check)
    save("weights.csv", pd.DataFrame(selections), check)
    save("scores.csv.gz", scores, check)
    save("picks.csv", choose(scores), check)
    if check:
        verify()
    else:
        (HERE / "frozen.json").write_text(
            json.dumps(frozen(), indent=2, sort_keys=True) + "\n"
        )
    print(
        len(scores),
        "ranked",
        len(scores.columns) - len(META),
        "methods",
        sum(~scores.prior),
        "without PRISM",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
