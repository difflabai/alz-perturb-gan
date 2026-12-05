"""Compare patient-held-out forecasts with simple clinical and empirical benchmarks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from model import FORMULATION, fold_data, run, smooth

METHODS = ["mean", "one_variable", "ridge", "empirical", "primary", "challenger"]


def forecasts(data, benchmarks, refit=False):
    outputs = []
    for fold in range(5):
        x, y, xt, train, test = fold_data(data, fold)
        rows = test.copy()
        rows["mean"] = y.mean()
        rows["one_variable"] = LinearRegression().fit(x[:, :1], y).predict(xt[:, :1])
        rows["ridge"] = Ridge(alpha=1).fit(x, y).predict(xt)
        rows["empirical"] = smooth(x, y, xt)
        benchmarks(train, rows)
        for variant in FORMULATION["variants"]:
            rows[variant] = np.mean(
                [
                    run(data, fold, variant, seed, replay=not refit)
                    for seed in FORMULATION["seeds"]
                ],
                axis=0,
            )
        outputs.append(rows)
    return pd.concat(outputs).sort_index()


def comparisons(losses, methods, *, rmse):
    losses = np.asarray(losses)
    if not np.isfinite(losses).all():
        raise ValueError("non-finite held-out loss")
    transform = np.sqrt if rmse else np.asarray
    error = transform(losses.mean(axis=0))
    reference = min(
        [m for m in methods if m not in FORMULATION["variants"]],
        key=lambda m: error[methods.index(m)],
    )
    best = methods.index(reference)
    results = {}
    rng = np.random.default_rng(20261205)
    # Bound bootstrap memory even for cohorts containing thousands of participants.
    differences = {m: [] for m in FORMULATION["variants"]}
    for _ in range(50):
        indices = rng.integers(len(losses), size=(100, len(losses)))
        estimate = transform(losses[indices].mean(axis=1))
        for m in differences:
            differences[m].extend(estimate[:, methods.index(m)] - estimate[:, best])
    for m, samples in differences.items():
        idx = methods.index(m)
        ci = np.quantile(samples, [0.025, 0.975])
        results[m] = dict(
            error_difference=float(error[idx] - error[best]),
            bootstrap95=ci.tolist(),
            passes=bool(error[idx] <= 0.9 * error[best] and ci[1] < 0),
        )
    return dict(
        error=dict(zip(methods, error)), best_reference=reference, comparisons=results
    )


def write_results(result, name="scores.json"):
    (Path(__file__).parent / name).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
