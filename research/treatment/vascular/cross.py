"""Predict the paired endothelial RNA measurement from microglia in other donors."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from signal_test import TARGET, covariates, programming, resample
from vascular_model import HERE, SEEDS, inputs, predictions, save, space

PRIMARY = "separate 3000"
SIMPLE = ("mean", "clinical", "target", "linear", "gaussian", "training points")


def residual_model(meta, train, outcome):
    z = covariates(meta, False)
    if len(outcome) != len(train):
        raise ValueError("Expected only training outcomes")
    pred = z @ np.linalg.lstsq(z[train], outcome, rcond=None)[0]
    return pred, outcome - pred[train]


def squared(x, y):
    return np.exp(-cdist(x, y, "sqeuclidean") / 16)


def features(x, points, train):
    z = squared(x, points)
    z -= z[train].mean(axis=0)
    m = np.linalg.norm(z, axis=1, keepdims=True)
    z = np.divide(z, m, out=np.zeros_like(z), where=m > 0)
    return z @ z.T


def kernels(s, target, states):
    train = s.train
    t = target - target[train].mean()
    scale = t[train].std()
    t = t / scale if scale > 0 else np.zeros_like(t)
    x = s.coord.astype(float)
    k = {
        "target": np.outer(t, t),
        "linear": x @ x.T,
        "gaussian": squared(x, x),
        "training points": features(x, x[train], train),
    }
    for method in ["separate", "conditional"]:
        for step in [750, 1500, 3000]:
            grams = [features(x, v[method][step].reshape(-1, 8), train) for v in states]
            k[method + " " + str(step)] = np.mean(grams, axis=0)
    return k


def estimate(meta, s, target, states, outcome):
    pred, y = residual_model(meta, s.train, outcome)
    items = {"mean": np.repeat(outcome.mean(), len(s.test)), "clinical": pred[s.test]}
    for name, k in kernels(s, target, states).items():
        coef = solve(
            k[np.ix_(s.train, s.train)] + np.eye(len(s.train)), y, assume_a="pos"
        )
        items[name] = pred[s.test] + k[np.ix_(s.test, s.train)] @ coef
    return items


def evaluate(meta, x):
    cells = x["microglia"]
    y = programming(x["endothelium"]).combined.to_numpy()
    target = cells[TARGET].to_numpy()
    audit = []
    values = {}
    for fold in range(3):
        s = space(cells, meta, fold)
        z = [predictions(s, HERE, seed) for seed in SEEDS]
        for name, p in estimate(meta, s, target, z, y[s.train]).items():
            out = values.setdefault(name, np.full(len(y), np.nan))
            if np.isfinite(out[s.test]).any():
                raise ValueError("Repeated prediction")
            out[s.test] = p
            audit.append(
                {
                    "fold": fold,
                    "train": len(s.train),
                    "test": len(s.test),
                    "method": name,
                    "target_in_pc": TARGET in s.genes,
                    "mse": np.mean((y[s.test] - p) ** 2),
                }
            )
    errors = pd.DataFrame({k: (v - y) ** 2 for k, v in values.items()})
    if not np.isfinite(errors.to_numpy()).all():
        raise ValueError("Incomplete predictions")
    return errors, pd.DataFrame(audit)


def compare(errors, boot):
    baseline = errors[PRIMARY].to_numpy()
    rows = []
    for key in errors:
        mse = errors[key].to_numpy()
        diff = mse - baseline
        lo, hi = np.quantile(diff[boot].mean(axis=1), [0.025, 0.975])
        gain = 1 - baseline.mean() / mse.mean()
        rows.append(
            {
                "method": key,
                "mse": mse.mean(),
                "rmse": np.sqrt(mse.mean()),
                "reduction": diff.mean(),
                "low": lo,
                "high": hi,
                "relative_reduction": gain,
                "passes": gain >= 0.05 and lo > 0,
            }
        )
    out = pd.DataFrame(rows)
    if not set(SIMPLE).issubset(set(out.method)):
        raise ValueError("Missing control")
    return out, bool(out[out.method.isin(SIMPLE)].passes.all())


def study(folder, write):
    meta, x = inputs(folder)
    errs, by_fold = evaluate(meta, x)
    report, ok = compare(errs, resample(meta.case.to_numpy()))
    save("folds.csv", by_fold, write)
    save("paired_error.csv", report, write)
    save("judgment.json", {"gain": ok}, write)
    print(report.to_string(index=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    options = p.parse_args()
    study(options.folder, options.write)
