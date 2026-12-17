"""Fit weights from development drugs only. Evaluation requires a frozen ranking."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import (
    AXES,
    HERE,
    NAMES,
    OLD,
    PROJECTS,
    STUDY,
    calibration,
    decisions,
    read,
    roster,
    save,
)

K = 10
SEEDS = (22, 251)
STEPS = (300, 750, 1200)
KEEP = 24
FINAL = "Pattern ParticleGAN"
CONTROL = "Pattern measured substitute"
SIMPLE = [
    "Pattern ridge",
    "Other cells intended",
    "Other cells margin",
    "Other cells generated margin",
]
LOCKED = [
    "PLAN.md",
    "comparison.py",
    "project_patterns.py",
    "learn.py",
    "patterns.csv.gz",
    "other.csv.gz",
    "development.csv.gz",
    "calibration.csv",
    "train.csv",
    "proposals.csv.gz",
    "trace.csv",
    "weights.csv",
    "scores.csv.gz",
    "picks.csv",
    "../repurpose/rankings.csv",
    "../repurpose/development.csv",
    "../repurpose/search.py",
    "../repurpose/release.py",
    "../formulation.source.json",
    "../growth_transfer/families.csv",
    "../plate_order/high.csv.gz",
]
META = ["key", "name", "cluster", "plates", "all_three"]


def lock():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in LOCKED}


def check_lock():
    if lock() != json.loads((HERE / "frozen.json").read_text()):
        raise ValueError("Unfrozen model, inputs or picks")


def source_scores(dev, test):
    """Standardize the two other cells separately. No target measurement enters."""
    src = read(HERE / "other.csv.gz")
    if src.duplicated(["key", "line"]).any() or not set(src.key) <= set(dev.key) | set(
        test.key
    ):
        raise ValueError("Duplicate transfer input")
    pieces = []
    for line in ("PC3", "MCF7"):
        x = src[src.line.eq(line)].set_index("key")[AXES]
        train = x[x.index.isin(dev.key)]
        z = (x - train.mean()) / train.std(ddof=0)
        if not np.isfinite(z).all().all():
            raise ValueError("Bad transfer scores")
        rows = pd.DataFrame(index=x.index)
        rows[SIMPLE[1]] = z["direct_" + STUDY]
        for view, name in zip(["direct", "separate"], SIMPLE[2:], strict=True):
            wrong = [view + "_" + s for s in PROJECTS if s != STUDY]
            rows[name] = z[view + "_" + STUDY] - z[wrong].max(axis=1)
        pieces.append(rows)
    return pd.concat(pieces).groupby(level=0).mean().reindex(test.key, fill_value=0)


def dev_targets(dev, check):
    raw = read(HERE / "development.csv.gz")
    if set(dev.key) != set(raw.key) or not raw.pert_dose.eq(10).all():
        raise ValueError("Different development drugs")
    d = dev[["key", "cluster", "plates", "fold"]].merge(
        raw, on=["key", "plates"], how="left", validate="1:1"
    )
    full = calibration(d)
    save("calibration.csv", full.rename_axis("axis").reset_index(), check)
    chunks = []
    for fold in range(5):
        mask = d.fold.eq(fold)
        train = d[~mask]
        if set(train.cluster) & set(d.cluster[mask]):
            raise ValueError("Related family in calibration")
        chunks.append(decisions(d[mask], calibration(train)))
    y = d[["key", "cluster", "fold"]].join(pd.concat(chunks))
    save("train.csv", y, check)
    return y.direct_margin.to_numpy()


def top(scores):
    if len(scores) < K or not np.isfinite(scores).all():
        raise ValueError("Missing prediction")
    return np.argsort(-scores, axis=0, kind="stable")[:K]


def fit_one(seed, folds, x, y, propose):
    trace = []
    archive = []
    chosen = {}
    suffix = "" if seed == 22 else " repeat"

    def best(name, weights, fold, keep):
        mask = folds <= 2 if fold == 2 else folds == fold
        picks = top(x[mask] @ weights.T)
        means = y[mask][picks].mean(axis=0)
        order = np.argsort(-means, kind="stable")
        trace.append(
            {
                "seed": seed,
                "search": name,
                "fold_through": fold,
                "examples": len(weights),
                "drugs": int(mask.sum()),
                "sd": weights.std(axis=0).mean(),
                "best": means[order[0]],
                "lists": len({tuple(sorted(v)) for v in picks.T}),
            }
        )
        return weights[order[:keep]]

    start = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    examples = best("Initial", start, 2, KEEP)
    avg = examples.mean(axis=0)
    chosen["Pattern example mean" + suffix] = avg
    r = np.random.default_rng(seed + 13).standard_normal((KEEP, KEEP))
    options = {
        "Pattern Gaussian": np.clip(
            avg + r @ (examples - avg) / np.sqrt(KEEP - 1), -1, 1
        ),
        "Pattern random": np.random.default_rng(seed + 14).uniform(
            -1, 1, examples.shape
        ),
    }
    proposals = dict(propose(examples, seed))
    if tuple(proposals) != STEPS:
        raise ValueError("Missing ParticleGAN checkpoint")
    for step, weights in proposals.items():
        options[FINAL + (" " + str(step) if step != 1200 else "")] = weights
    for name, w in {"Examples": examples, **options}.items():
        if w.shape != (KEEP, 16) or np.abs(w).max() > 1 or not np.isfinite(w).all():
            raise ValueError("Invalid proposal")
        archive.append(pd.DataFrame(w, columns=NAMES).assign(seed=seed, method=name))
        if name != "Examples":
            chosen[name + suffix] = best(name, best(name, w, 3, 4), 4, 1)[0]
    return chosen, trace, archive


def saved_proposals(examples, seed):
    f = read(HERE / "proposals.csv.gz")
    t = f[f.seed.eq(seed)]
    np.testing.assert_array_equal(
        t.loc[t.method.eq("Examples"), list(NAMES)].values, examples
    )
    for step in STEPS:
        name = FINAL + (" " + str(step) if step != 1200 else "")
        yield step, t.loc[t.method.eq(name), list(NAMES)].values.copy(order="C")


def get_common():
    # Only identifiers from the three panels are needed for the overlap check.
    groups = []
    for env in ("LUNG", "BONE", "NEURON"):
        path = Path(os.environ[env]) / "research/treatment/plate_order/high.csv.gz"
        x = read(path, usecols=["key", "role"])
        groups.append(set(x.key[x.role.eq("listed")]))
    common = set.intersection(*groups)
    if len(common) != 46 or len(set.union(*groups)) != 498:
        raise ValueError("Changed common panel")
    return common


def fit(check, retrain):
    dev, test = roster()
    if retrain:
        sys.path.insert(0, str(OLD))
        from release import spec
        from search import propose

        cfg = spec()
        if cfg["release"] != "0.18.1" or cfg["recipe"] != "unified_v17":
            raise ValueError("ParticleGAN configuration")
    elif check:
        check_lock()
        propose = saved_proposals
    else:
        raise ValueError("Run the training step first")
    y = dev_targets(dev, check)
    x = np.tanh(10 * dev[list(NAMES)].to_numpy())
    if not dev.key.is_monotonic_increasing or not test.key.is_monotonic_increasing:
        raise ValueError("Tie order")
    chosen = {}
    archive = []
    log = []
    for seed in SEEDS:
        w, t, a = fit_one(seed, dev.fold.to_numpy(), x, y, propose)
        chosen.update(w)
        log.extend(t)
        archive.extend(a)
    save("trace.csv", pd.DataFrame(log), check)
    save("proposals.csv.gz", pd.concat(archive, ignore_index=True), check)
    centered = x - x.mean(axis=0)
    coef = np.linalg.solve(
        centered.T @ centered + np.eye(16), centered.T @ (y - y.mean())
    )
    intercept = y.mean() - x.mean(axis=0) @ coef
    chosen[SIMPLE[0]] = coef
    weights = pd.DataFrame.from_dict(chosen, orient="index", columns=NAMES)
    weights["intercept"] = 0.0
    weights.loc[SIMPLE[0], "intercept"] = intercept
    save("weights.csv", weights.rename_axis("method").reset_index(), check)
    if retrain:
        common = get_common()
    else:
        scores = read(HERE / "scores.csv.gz", usecols=["key", "all_three"])
        common = set(scores.key[scores.all_three])
    test["all_three"] = test.key.isin(common)
    if test.all_three.sum() != 46:
        raise ValueError("Missing common compound")
    old = read(OLD / "rankings.csv")
    old = old.loc[old.role.eq("listed")].set_index("key")
    cols = old.columns[3:]
    if len(cols) != 33 or not test.key.isin(old.index).all():
        raise ValueError("Missing historical ranks")
    ranks = (
        test[META]
        .join(old[cols], on="key", validate="1:1")
        .join(source_scores(dev, test), on="key", validate="1:1")
    )
    new = np.tanh(10 * ranks[list(NAMES)].to_numpy())
    for name, values in chosen.items():
        ranks[name] = new @ values + weights.loc[name, "intercept"]
    swap = new.copy()
    swap[:, [6, 8, 15]] = swap[:, [5, 7, 14]]
    for suffix in ("", " repeat"):
        ranks[CONTROL + suffix] = swap @ chosen[FINAL + suffix]
    save("scores.csv.gz", ranks, check)
    lists = []
    for name in ranks.columns[len(META) :]:
        block = ranks.iloc[top(ranks[name].to_numpy())]
        lists.append(
            block[META].assign(
                method=name, position=np.arange(1, K + 1), score=block[name]
            )
        )
    save("picks.csv", pd.concat(lists, ignore_index=True), check)
    if check:
        check_lock()
    else:
        (HERE / "frozen.json").write_text(
            json.dumps(lock(), indent=2, sort_keys=True) + "\n"
        )
    print(STUDY, len(dev), "training", len(test), "evaluation", len(lists), "lists")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    fit(args.check, args.retrain)
