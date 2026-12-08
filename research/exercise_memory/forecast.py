"""Freeze equal-capacity priorities using only source outcomes and target baselines."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from fit import ARMS, SPEC_FILE
from source import DR, HERE, baseline, features, table, training

TARGETS = ("training_diet", "training_diet_exercise")
PRIMARY = "training_primary_3000"


def closest(x, y, targets, k):
    predictions = []
    for target in targets:
        distances = np.square(x - target).sum(axis=1)
        edge = np.partition(distances, k - 1)[k - 1]
        inside = distances < edge
        value = (y[inside].sum() + (k - inside.sum()) * y[distances == edge].mean()) / k
        predictions.append(value)
    return np.clip(predictions, 0, 10)


def allocation(scores, capacity=15):
    scores = np.asarray(scores)
    edge = np.partition(scores, capacity - 1)[capacity - 1]
    inside = scores < edge
    tied = scores == edge
    result = inside.astype(float)
    result[tied] = (capacity - inside.sum()) / tied.sum()
    np.testing.assert_allclose(result.sum(), capacity)
    return result


def generated(a, draws, targets):
    x = (targets - a["mean"][:2]) / a["sd"][:2]
    y = draws[:, 2].astype(float) * a["sd"][2] + a["mean"][2]
    return closest(draws[:, :2].astype(float), y, x, 128)


def forecast(cache):
    spec = json.loads(SPEC_FILE.read_text())
    target = baseline(cache).loc[lambda d: d.arm.isin(TARGETS)]
    x = features(target)
    # A constant score implements both random selection and a source mean forecast.
    scores = {"baseline_recall": target[DR].to_numpy(float)}
    for arm in ARMS:
        src, raw, digest = training(cache, arm)
        mean, sd = raw[:, :2].mean(0), raw[:, :2].std(0)
        src_x, target_x = (raw[:, :2] - mean) / sd, (x - mean) / sd
        scores[f"{arm}_mean"] = np.full(len(x), raw[:, 2].mean())
        scores[f"{arm}_ridge"] = np.clip(
            Ridge(alpha=1).fit(src_x, raw[:, 2]).predict(target_x), 0, 10
        )
        scores[f"{arm}_nearest3"] = closest(src_x, raw[:, 2], target_x, 3)
        for variant in spec["variants"]:
            checks = {step: [] for step in (750, 1500, 3000)}
            for seed in spec["seeds"]:
                with np.load(HERE / "weights" / f"{arm}-{variant}-{seed}.npz") as a:
                    assert a["input_sha256"].item() == digest
                    np.testing.assert_array_equal(a["source_rows"], src.index)
                    for step, predictions in checks.items():
                        pred = generated(a, a[f"draws_{step}"], x)
                        scores[f"{arm}_{variant}_{seed}_{step}"] = pred
                        predictions.append(pred)
            for step, predictions in checks.items():
                scores[f"{arm}_{variant}_{step}"] = np.mean(predictions, axis=0)

    return pd.concat(
        [
            pd.DataFrame(
                {
                    "sheet_row": target.index,
                    "method": method,
                    "predicted": values,
                    "priority": allocation(values),
                }
            )
            for method, values in scores.items()
        ],
        ignore_index=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    table(forecast(args.cache), "forecasts.csv", args.write)
