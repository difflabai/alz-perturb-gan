"""Fit combination rules on development drugs only and lock the external ranks."""

import argparse
import sys

import numpy as np
import pandas as pd

from local_data import ROOT, STUDY, cuts, early, emit, later, read

SEEDS = (22, 251)
GENERATED = [6, 9, 11, 13, 15]
MEASURED = [5, 8, 10, 12, 14]
SLOTS = [
    "Fingerprint",
    "Three neighbors",
    "ChemBERTa",
    "Assay networks",
    "CellGemma drug",
    "CellGemma measured",
    "CellGemma generated",
    "Other cells",
    "Linked measured",
    "Linked generated",
    "Full measured",
    "Full generated",
    "early",
    "early_pg",
    "corrected",
    "corrected_pg",
]
PRIMARY = "Timing ParticleGAN"
SWAP = "Timing substitute"
SCORES = ["early", "early_pg", "corrected", "corrected_pg"]
RIDGE = "Timing regression"
AVG = "Timing mean"
START = "Timing initial"
GAUSS = "Timing Gaussian"
RANDOM = "Timing random"
K = 10


def build():
    # The only 24-hour gene measurements available here are development outcomes.
    l = early()
    early10 = l[l.pert_time.eq(6) & l.pert_dose.eq(10)].copy()
    dev = read("../repurpose/development.csv")
    saved = read("../repurpose/rankings.csv")
    external = saved[saved.role.eq("listed")].copy()
    if not external.key.is_unique or not dev.key.is_unique:
        raise ValueError("duplicate scores")
    family = read("../growth_transfer/families.csv")[["key", "family", "role"]]
    early10 = early10[
        ["key", "panel", "direct", "separate", "adjusted_direct", "adjusted_separate"]
    ].rename(
        columns=dict(
            zip(["direct", "separate", "adjusted_direct", "adjusted_separate"], SCORES)
        )
    )
    early10 = early10.merge(family, on="key", validate="1:1")
    tr = dev.merge(early10[early10.panel == "development"], on="key", validate="1:1")
    late = later(False)
    tr = tr.merge(
        late[late.pert_dose.eq(10)][["key", "direct"]].rename(
            columns={"direct": "target"}
        ),
        on="key",
        validate="1:1",
    ).sort_values("key", ignore_index=True)
    eligible = read(
        "../individual_wells/levels.csv.gz", usecols=["key", "role", "pert_dose"]
    )
    eligible = eligible[(eligible.role == "listed") & eligible.pert_dose.eq(10)]
    invalid = read("../available_peaks/material.csv")
    invalid = invalid[
        ~invalid.decision.isin(["consistent", "supported by earlier structure"])
    ][["key", "pert_id"]]
    w = read(
        "../individual_wells/well_scores.csv.gz",
        usecols=["key", "role", "pert_dose", "qc_pass", "pert_id"],
    )
    held = w[w.role.eq("listed") & w.qc_pass.eq(1) & w.pert_dose.eq(10)].merge(
        invalid, on=["key", "pert_id"]
    )
    mask = (
        early10.panel.eq("listed")
        & early10.key.isin(eligible.key)
        & ~early10.key.isin(held.key)
    )
    te = (
        external.drop(columns=["family", "role"])
        .merge(early10[mask], on="key", validate="1:1")
        .sort_values("key", ignore_index=True)
    )
    if (
        set(tr.family) & set(te.family)
        or not tr.role.eq("development").all()
        or not te.role.eq("listed").all()
        or tr.groupby("family").fold.nunique().gt(1).any()
    ):
        raise ValueError("training leakage")
    if not tr.target.notna().all() or "target" in te:
        raise ValueError("label access")
    methods = list(saved.columns[4:])
    if len(methods) != 33 or len(te) < 10:
        raise ValueError("comparison panel")
    return tr, te, methods


def transform(a, b):
    if not a.ndim == b.ndim == 2 or a.shape[1] != b.shape[1]:
        raise ValueError("feature dimensions")
    # Missing solvent-adjusted estimates remain missing in the assay tables.
    center = np.array(
        [c[np.isfinite(c)].mean() if np.isfinite(c).any() else 0.0 for c in a.T]
    )
    x = np.where(np.isnan(a), center, a) - center
    sd = x.std(axis=0)
    scale = np.where(sd > 1e-12, sd, 1.0)
    if not np.isfinite(scale).all() or np.isinf(b).any():
        raise ValueError("bad feature")
    return np.tanh((np.where(np.isnan(b), center, b) - center) / scale), center, scale


def ridge(x, y, z):
    m = x.mean(axis=0)
    dx = x - m
    b = np.linalg.solve(dx.T @ dx + np.eye(len(m)), dx.T @ (y - y.mean()))
    return y.mean() + (z - m) @ b


def names(seed):
    return "" if seed == SEEDS[0] else " repeat"


def proposals(x, y, fold, cutoff, seed, retry=False):
    sys.path.insert(0, str(ROOT / "repurpose"))
    from search import propose, spec

    info = spec()
    if info["recipe"] != "unified_v17" or info["release"] != "0.18.1":
        raise ValueError("recipe")
    logs = []

    def select(label, w, folds, n):
        use = np.isin(fold, folds)
        score = x[use] @ w.T
        order = np.argsort(-score, kind="stable", axis=0)[:K]
        target = y[use][order]
        means = target.mean(axis=0)
        hit = (target > cutoff).sum(axis=0)
        idx = np.lexsort((np.arange(len(w)), -hit, -means))
        logs.append(
            {
                "seed": seed,
                "method": label,
                "folds": "-".join(map(str, folds)),
                "drugs": int(use.sum()),
                "n": len(w),
                "distinct_rules": len(np.unique(w, axis=0)),
                "distinct_sets": len({tuple(sorted(s)) for s in order.T}),
                "mean_sd": w.std(axis=0).mean(),
                "best_mean": means[idx[0]],
                "best_hits": hit[idx[0]],
                "failure": "",
            }
        )
        return w[idx[:n]]

    initial = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    examples = select(START, initial, [0, 1, 2], 24)
    avg = examples.mean(axis=0)
    g = np.random.default_rng(seed + 13).standard_normal((24, 24))
    banks = {
        GAUSS: np.clip(avg + g @ (examples - avg) / np.sqrt(23), -1, 1),
        RANDOM: np.random.default_rng(seed + 14).uniform(-1, 1, (24, 16)),
    }
    try:
        for step, w in propose(examples[::-1].copy() if retry else examples, seed):
            banks[PRIMARY if step == 1200 else PRIMARY + " " + str(step)] = w
    except RuntimeError as e:
        if "Numerical failure at step" not in str(e):
            raise
        logs.append(
            {"seed": seed, "method": PRIMARY, "folds": "0-1-2", "failure": str(e)}
        )
    chosen = {AVG: avg}
    for method, w in banks.items():
        keep = select(method, w, [3], 4)
        chosen[method] = select(method, keep, [4], 1)[0]
    trajectory = []
    for method, weights in {
        START: initial,
        "selected examples": examples,
        **banks,
    }.items():
        for i, v in enumerate(weights):
            trajectory.append(
                dict(seed=seed, method=method, index=i, **dict(zip(SLOTS, v)))
            )
    if retry:
        chosen = {k + " retry": v for k, v in chosen.items() if k.startswith(PRIMARY)}
        logs = [
            dict(t, method=t["method"] + " retry")
            for t in logs
            if t["method"].startswith(PRIMARY)
        ]
        trajectory = [
            dict(t, method=t["method"] + " retry")
            for t in trajectory
            if t["method"].startswith(PRIMARY)
        ]
    return {k + names(seed): v for k, v in chosen.items()}, logs, trajectory


def available(tr):
    return (
        sum(tr.fold < 3) >= 24 and sum(tr.fold == 3) >= 10 and sum(tr.fold == 4) >= 10
    )


def frozen_training(tr, seed):
    # Transform using only the saved development forecasts for the old model.
    w = (
        read("../repurpose/weights.csv")
        .set_index("method")
        .loc["ParticleGAN" + names(seed)]
    )
    raw = tr[list(w.index)].to_numpy()
    return np.tanh(10 * (raw - tr["mean"].to_numpy()[:, None])) @ w.to_numpy()


def run(check):
    tr, te, methods = build()
    cutoff = cuts()["direct"]
    features = tr[SLOTS].to_numpy()
    test = te[SLOTS].to_numpy()
    y = tr.target.to_numpy()
    x, center, sd = transform(features, features)
    z = transform(features, test)[0]
    score = te[["key", "name", "family", *methods]].copy()
    score["Six hours"] = te.early
    score["Six hours PG"] = te.early_pg
    score["Six hours mean"] = (te.early + te.early_pg) / 2
    score["Constant"] = y.mean()
    for seed in SEEDS:
        old = frozen_training(tr, seed)
        train = np.column_stack([tr.early, old])
        desc = transform(
            train, np.column_stack([te.early, te["ParticleGAN" + names(seed)]])
        )[0]
        score["Early plus fixed PG" + names(seed)] = desc.mean(axis=1)
    if len(tr) >= 24:
        score[RIDGE] = ridge(x, y, z)
        score["Regression without early"] = ridge(x[:, :12], y, z[:, :12])
        score["Early regression"] = ridge(x[:, 12:], y, z[:, 12:])
    splits = tr.fold.value_counts().reindex(range(5), fill_value=0)
    counts = [
        dict(
            study=STUDY,
            development=len(tr),
            train_families=tr.family.nunique(),
            test=len(te),
            test_families=te.family.nunique(),
            training_missing_adjustment=tr.corrected.isna().sum(),
            test_missing_adjustment=te.corrected.isna().sum(),
            **{"fold_" + str(i): v for i, v in splits.items()},
            learned=available(tr),
            regression=len(tr) >= 24,
        )
    ]
    scalers = [
        {"fitting": "all development", "input": k, "center": a, "scale": b}
        for k, a, b in zip(SLOTS, center, sd)
    ]
    if available(tr):
        train = features[tr.fold.lt(3)]
        xp, center, sd = transform(train, features)
        zp = transform(train, test)[0]
        replaced = zp.copy()
        replaced[:, GENERATED] = replaced[:, MEASURED]
        scalers.extend(
            {"fitting": "folds 0-2", "input": k, "center": a, "scale": b}
            for k, a, b in zip(SLOTS, center, sd)
        )
        trajectory = []
        chosen = {}
        logs = []
        for seed in SEEDS:
            result, record, banks = proposals(xp, y, tr.fold.to_numpy(), cutoff, seed)
            chosen.update(result)
            logs.extend(record)
            trajectory.extend(banks)
        if STUDY == "copd":
            if not any(
                t["failure"] == "Numerical failure at step 757" and t["seed"] == 22
                for t in logs
            ):
                raise ValueError("First run changed. Check platform or environment.")
            result, record, banks = proposals(
                xp, y, tr.fold.to_numpy(), cutoff, 22, retry=True
            )
            chosen.update(result)
            logs.extend(record)
            trajectory.extend(banks)
        for method, v in chosen.items():
            score[method] = zp @ v
            if method in (PRIMARY, PRIMARY + " repeat", PRIMARY + " retry"):
                score[method.replace(PRIMARY, SWAP)] = replaced @ v
        emit("fit.csv", pd.DataFrame(logs), check)
        emit("proposals.csv.gz", pd.DataFrame(trajectory), check)
        emit(
            "weights.csv",
            pd.DataFrame.from_dict(chosen, orient="index", columns=SLOTS)
            .rename_axis("method")
            .reset_index(),
            check,
        )
    picks = []
    if not np.isfinite(score.iloc[:, 3:]).all().all():
        raise ValueError("incomplete forecasts")
    # Use the precision that will be available for the replay, including ties.
    for method in list(score.columns[3:]):
        ordered = (
            score[method]
            .map(lambda v: float(format(v, ".17g")))
            .sort_values(ascending=False, kind="stable")
            .index
        )
        if not np.array_equal(
            ordered[:K], np.argsort(-score[method].to_numpy(), kind="stable")[:K]
        ):
            raise ValueError("rounded order " + method)
        picks.append(
            {
                "method": method,
                "keys": "|".join(score.key.loc[ordered[:K]]),
                "medicines": "|".join(score.name.loc[ordered[:K]]),
            }
        )
    emit("scales.csv", pd.DataFrame(scalers), check)
    emit("cohort.csv", pd.DataFrame(counts), check)
    emit("predictions.csv.gz", score, check)
    emit("picks.csv", pd.DataFrame(picks), check)
    print(STUDY, len(tr), len(te), len(picks), available(tr), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
