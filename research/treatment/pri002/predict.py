"""Forecast day 56 change with complete-person, arm-balanced holdouts."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from clinical import CORE, HERE, read, save

MODELS = ("mean", "arm", "own", "own_arm", "ridge", "ridge_arm", "ridge_interactions")
OUTCOMES = CORE[:3]


def regress(design, y, train, test, penalty):
    """Minimize mean squared error plus squared norm of specified coefficients."""
    X = design[train]
    b = y[train]
    assert np.isfinite(X).all() and np.isfinite(b).all()
    weights = np.sqrt(len(train) * np.array(penalty, dtype=float))
    if np.any(weights):
        X = np.vstack([X, np.diag(weights)])
        b = np.r_[b, np.zeros(len(weights))]
    coef = np.linalg.lstsq(X, b, rcond=None)[0]
    return design[test] @ coef


def predict(before, index, y, arm, train, test):
    sd = before[train].std(axis=0)
    z = (before - before[train].mean(axis=0)) / np.where(sd > 1e-10, sd, 1.0)
    z[:, sd <= 1e-10] = 0.0
    a = arm.astype(float) - arm[train].mean()
    u = np.ones(len(y))
    baseline = z[:, index]
    penalties = [1] * z.shape[1]
    inputs = [
        (u[:, None], [0]),
        (np.c_[u, a], [0, 0]),
        (np.c_[u, baseline], [0, 0]),
        (np.c_[u, a, baseline], [0, 0, 0]),
        (np.c_[u, z], [0] + penalties),
        (np.c_[u, a, z], [0, 0] + penalties),
        (np.c_[u, a, z, z * a[:, None]], [0, 0] + penalties + penalties),
    ]
    return np.column_stack([regress(x, y, train, test, mask) for x, mask in inputs])


def partitions(arm, fraction, rng):
    groups = [np.flatnonzero(arm == k) for k in [1, 0]]
    for pair in itertools.product(*groups):
        train = []
        for group, held in zip(groups, pair, strict=True):
            rest = group[group != held]
            if fraction == 1.0:
                take = rest
            else:
                take = rng.permutation(rest)[: max(1, round(fraction * len(rest)))]
            train.extend(take)
        assert not set(pair).intersection(train)
        yield np.array(train), np.array(pair)


def evaluate(x, index, y, arm, fraction, repeats, seed=12511):
    total = np.zeros((len(y), len(MODELS), 2))
    appearances = np.zeros(len(y), int)
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        for train, test in partitions(arm, fraction, rng):
            est = predict(x, index, y, arm, train, test)
            err = est - y[test, None]
            total[test] += np.stack([err**2, np.abs(err)], axis=-1)
            appearances[test] += 1
    expected = np.where(arm, (~arm).sum(), arm.sum()) * repeats
    np.testing.assert_array_equal(appearances, expected)
    return total / appearances[:, None, None]


def arrays(data, name):
    baseline = data.loc[:, [(k, 1) for k in CORE]].to_numpy()
    idx = CORE.index(name)
    change = data[(name, 56)].to_numpy() - baseline[:, idx]
    valid = np.isfinite(baseline).all(axis=1) & np.isfinite(change)
    group = data.index.get_level_values("arm") == "PRI-002"
    return baseline[valid], idx, change[valid], group[valid]


def curves(data):
    records = []
    for name in OUTCOMES:
        x, idx, y, a = arrays(data, name)
        assert min(a.sum(), (~a).sum()) >= 4
        for fraction, repeats in [(0.5, 20), (0.75, 20), (1.0, 1)]:
            err = evaluate(x, idx, y, a, fraction, repeats)
            for cohort, keep in [
                ("pooled", np.ones(len(a), bool)),
                ("PRI-002", a),
                ("Placebo", ~a),
            ]:
                sub = err[keep]
                for model, (mse, mae) in zip(MODELS, sub.mean(axis=0), strict=True):
                    records.append(
                        {
                            "measure": name,
                            "fraction": fraction,
                            "draws": repeats,
                            "train_active": round(fraction * (a.sum() - 1)),
                            "train_placebo": round(fraction * ((~a).sum() - 1)),
                            "cohort": cohort,
                            "n": int(keep.sum()),
                            "model": model,
                            "mse": mse,
                            "mae": mae,
                            "rmse": np.sqrt(mse),
                        }
                    )
    return pd.DataFrame(records)


def decide(scores, results):
    full = scores.loc[(scores.fraction == 1.0) & (scores.cohort == "pooled")].pivot(
        index="measure", columns="model", values="mse"
    )
    final = results.loc[results.visit == 56].set_index("measure")
    learn = final.loc["WL learn"]
    flags = {
        "learn_beneficial_adjusted": learn.adjusted > 0,
        "learn_beneficial_change_holm": learn.change_difference > 0
        and learn.holm < 0.05,
        "learn_omissions_beneficial": learn.omit_change_min > 0,
        "recall_beneficial_change": final.loc["WL Recall", "change_difference"] > 0,
        "learn_arm_improves_mse": full.loc["WL learn", "ridge_arm"]
        < full.loc["WL learn", "ridge"],
        "recall_arm_improves_mse": full.loc["WL Recall", "ridge_arm"]
        < full.loc["WL Recall", "ridge"],
    }
    flags["early_flag"] = all(flags.values())
    return full, pd.DataFrame([flags])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data, checks = read(args.folder)
    save("checks", checks, False)
    scores = curves(data)
    summary, decision = decide(scores, pd.read_csv(HERE / "effects.csv"))
    save("predictions", scores, args.write)
    save("decision", decision, args.write)
    print(summary.round(3).to_string())
    print(decision.T.to_string())
