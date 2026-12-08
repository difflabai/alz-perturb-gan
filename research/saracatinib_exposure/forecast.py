"""Use only the other dose cohorts to predict CSF at each held-out person's plasma level."""

import argparse

import numpy as np
import pandas as pd
from fit import FOLDS, data
from source import HERE, save

THRESHOLDS = (2, 5, 10)
STEPS = (750, 1500, 3000)
PRIMARY = "primary_both_3000"
BASE = ("training_mean", "one_third", "origin_slope", "linear", "three_nearest")


def nearest(x, y, query, k):
    dist = np.abs(x - query)
    edge = np.partition(dist, k - 1)[k - 1]
    close = dist < edge
    tie = dist == edge
    w = close.astype(float) + (k - close.sum()) / tie.sum() * tie
    return np.array([w @ y, *[w @ (y >= cut).astype(float) for cut in THRESHOLDS]]) / k


def record(rows, fold, point, q, x, method, stats):
    row = {
        "fold": fold,
        "point": point,
        "plasma": q,
        "method": method,
        "predicted_csf": stats[0],
        "outside_train": q < x.min() or q > x.max(),
    }
    row.update({f"p_ge_{cut}": v for cut, v in zip(THRESHOLDS, stats[1:])})
    rows.append(row)


def predict(residual=False):
    source = pd.read_csv(
        HERE / "participants.csv", usecols=["point", "dose_mg", "free_plasma_nM"]
    )
    rows = []
    for fold in FOLDS:
        train, raw, meta = data(fold, residual)
        x, y = train[["free_plasma_nM", "csf_nM"]].to_numpy().T
        if fold == "all":
            queries = [("trial_target", 30.0), ("trial_mean", 36.0)]
        else:
            target = source[source.dose_mg == int(fold)]
            assert not set(target.point) & set(train.point)
            queries = list(zip(target.point.map(str), target.free_plasma_nM))
        slope, intercept = np.polyfit(x, y, 1)
        beta = (x @ y) / (x @ x)
        for point, q in queries:

            def point_stats(v):
                return [max(0, v), *[float(v >= cut) for cut in THRESHOLDS]]

            record(
                rows,
                fold,
                point,
                q,
                x,
                "training_mean",
                [y.mean(), *[(y >= cut).mean() for cut in THRESHOLDS]],
            )
            record(rows, fold, point, q, x, "one_third", point_stats(q / 3))
            record(rows, fold, point, q, x, "origin_slope", point_stats(q * beta))
            record(
                rows, fold, point, q, x, "linear", point_stats(intercept + slope * q)
            )
            record(rows, fold, point, q, x, "three_nearest", nearest(x, y, q, 3))
            if residual:
                possible = np.maximum(raw[:, 1] + beta * q, 0.0)
                for label, k in [
                    ("empirical_residuals", len(x)),
                    ("local_residuals", 3),
                ]:
                    record(rows, fold, point, q, x, label, nearest(x, possible, q, k))

        for setting in ["primary", "challenger"]:
            stats = {}
            for seed in [22, 251]:
                with np.load(
                    HERE
                    / ("residual_weights" if residual else "weights")
                    / f"{fold}-{setting}-{seed}.npz"
                ) as w:
                    for key in meta:
                        np.testing.assert_array_equal(w[key], meta[key])
                    np.testing.assert_allclose(raw.mean(0), w["mean"])
                    np.testing.assert_allclose(raw.std(0), w["sd"])
                    for step in STEPS:
                        draws = w[f"draws_{step}"].astype(float) * w["sd"] + w["mean"]
                        for point, q in queries:
                            shift = beta * q if residual else 0.0
                            v = nearest(
                                draws[:, 0], np.maximum(draws[:, 1] + shift, 0), q, 128
                            )
                            stats[seed, step, point] = v
                            record(
                                rows, fold, point, q, x, f"{setting}_{seed}_{step}", v
                            )
            for step in STEPS:
                for point, q in queries:
                    record(
                        rows,
                        fold,
                        point,
                        q,
                        x,
                        f"{setting}_both_{step}",
                        (stats[22, step, point] + stats[251, step, point]) / 2,
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--residual", action="store_true")
    args = p.parse_args()
    save(
        predict(args.residual),
        "residual_forecasts.csv" if args.residual else "forecasts.csv",
        args.write,
    )
