"""Freeze day-56 forecasts without reading individual day-56 outcomes."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit_recall import SPEC_FILE, archive
from sklearn.linear_model import Ridge
from train import seeded_cpu_rng
from visits import ARMS, FEATURES, HERE, load_visits, output, training

sys.path.insert(0, str(HERE.parent / "exercise_memory"))
from verify import restore


def generated(draws, archive_data, x):
    mean, sd = archive_data["mean"], archive_data["sd"]
    draws = draws.astype(float)
    change = draws[:, 2] * sd[2] + mean[2]
    forecasts = []
    for target in (x - mean[:2]) / sd[:2]:
        distance = np.sum((draws[:, :2] - target) ** 2, axis=1)
        edge = np.partition(distance, 127)[127]
        near, ties = distance < edge, distance == edge
        weights = near + ties * ((128 - near.sum()) / ties.sum())
        forecasts.append(np.average(change, weights=weights))
    return np.array(forecasts)


def predict(cache, replay, write):
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_bytes())
    cpus = os.sched_getaffinity(0)
    d = load_visits(cache)
    rows = []
    for fold in range(3):
        held = d[d.fold == fold]
        x = held[FEATURES].to_numpy(dtype=float)
        for arm in ARMS:
            raw, metadata = training(d, fold, arm)
            assert not set(held[held.arm == arm].number) & set(metadata["participant"])
            train_x, y = raw[:, :2], raw[:, 2]
            mean, sd = train_x.mean(axis=0), train_x.std(axis=0)
            predictions = {}
            if not replay:
                ridge = Ridge(alpha=1).fit((train_x - mean) / sd, y)
                predictions.update(
                    zero=np.zeros(len(x)),
                    arm_mean=np.repeat(y.mean(), len(x)),
                    ridge=ridge.predict((x - mean) / sd),
                )
            for variant in spec["variants"]:
                pooled = {}
                for seed in spec["seeds"]:
                    with np.load(archive(fold, arm, variant, seed)) as a:
                        for key, expected in metadata.items():
                            np.testing.assert_array_equal(a[key], expected)
                        if replay:
                            with seeded_cpu_rng(seed):
                                model = restore(a, spec, variant, seed, cpus)
                                old, new = [
                                    model.sample(0, 4096, seed=seed + off).astype(
                                        np.float32
                                    )
                                    for off in (8003, 9003)
                                ]
                            np.testing.assert_array_equal(old, a["draws_3000"])
                            assert not np.array_equal(old, new)
                            samples = {"3000": old, "fresh": new}
                        else:
                            samples = {
                                str(step): a[f"draws_{step}"]
                                for step in (750, 1500, 3000)
                            }
                        for k, samples_at_step in samples.items():
                            pooled.setdefault(k, []).append(
                                generated(samples_at_step, a, x)
                            )
                for k, values in pooled.items():
                    predictions[f"{variant}_{k}"] = np.mean(values, axis=0)
            for method, predicted in predictions.items():
                gain = np.clip(predicted + x[:, 1], 0, 10) - x[:, 1]
                rows.append(
                    held[["arm", "number", "fold"]].assign(
                        method=method, condition=arm, gain=gain
                    )
                )
    long = pd.concat(rows)
    by = ["method", "arm", "number", "fold"]
    forecasts = long.pivot(index=by, columns="condition", values="gain").reset_index()
    forecasts["offer"] = (forecasts.active - forecasts.placebo >= 1).astype(int)
    if replay:
        saved = pd.read_csv(HERE / "forecasts.csv")
        replayed = forecasts[forecasts.method.str.endswith("_3000")]
        pd.testing.assert_frame_equal(
            replayed.reset_index(drop=True),
            saved[saved.method.isin(replayed.method)]
            .reset_index(drop=True)
            .rename_axis("condition", axis=1),
            rtol=1e-10,
            atol=1e-10,
        )
        forecasts = forecasts[forecasts.method.str.endswith("_fresh")]
    output(forecasts, "fresh.csv" if replay else "forecasts.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    predict(args.cache, args.replay, args.write)
