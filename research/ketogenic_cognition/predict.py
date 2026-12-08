"""Forecast on-diet cognitive change from the measured diary percentage."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diet import HERE, extract, table, training
from fit_diet import SPEC_FILE, archive
from sklearn.linear_model import Ridge
from train import seeded_cpu_rng

sys.path.insert(0, str(HERE.parent / "exercise_memory"))
from verify import restore


def readout(values, w):
    return [np.average(values, weights=w), np.average(values >= 4, weights=w)]


def local(samples, values, targets, k):
    rows = []
    for x in targets:
        distances = abs(samples - x)
        edge = np.partition(distances, k - 1)[k - 1]
        near, tied = distances < edge, distances == edge
        w = near + tied * ((k - near.sum()) / tied.sum())
        rows.append(readout(values, w))
    return np.array(rows)


def predict(cache, write, replay):
    torch.set_num_threads(1)
    d = extract(cache)
    spec = json.loads(SPEC_FILE.read_bytes())
    cpus = os.sched_getaffinity(0)
    rows = []
    for fold in range(5):
        held = d[d.fold == fold]
        target = held.diary_pct.to_numpy()
        raw, metadata = training(d, fold)
        x, g = raw.T
        assert set(held.index).isdisjoint(metadata["participant"])
        predictions = {}
        if not replay:
            weights = np.ones(len(g))
            predictions["training_mean"] = np.tile(readout(g, weights), (len(held), 1))
            predictions["nearest3"] = local(x, g, target, 3)
            z = (x - x.mean()) / x.std()
            reg = Ridge(alpha=1).fit(z[:, None], g)
            residual = g - reg.predict(z[:, None])
            fitted = reg.predict(((target - x.mean()) / x.std())[:, None])
            predictions["ridge"] = np.array(
                [readout(value + residual, weights) for value in fitted]
            )
        for variant in spec["variants"]:
            pooled = {}
            for seed in spec["seeds"]:
                with np.load(archive(fold, variant, seed)) as a:
                    for key, value in metadata.items():
                        np.testing.assert_array_equal(a[key], value)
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
                        samples = {str(s): a[f"draws_{s}"] for s in (750, 1500, 3000)}
                    for name, draw in samples.items():
                        gain = draw[:, 1].astype(float) * a["sd"][1] + a["mean"][1]
                        targets = (target - a["mean"][0]) / a["sd"][0]
                        pooled.setdefault(name, []).append(
                            local(draw[:, 0].astype(float), gain, targets, 128)
                        )
            for name, byseed in pooled.items():
                predictions[f"{variant}_{name}"] = np.mean(byseed, axis=0)
        for name, values in predictions.items():
            rows.append(
                pd.DataFrame(values, index=held.index, columns=["gain", "p_gain4"])
                .assign(method=name, fold=fold)
                .reset_index()
            )
    f = pd.concat(rows).sort_values(["method", "subject"]).reset_index(drop=True)
    if replay:
        tested = f[f.method.str.endswith("_3000")].reset_index(drop=True)
        orig = pd.read_csv(HERE / "forecasts.csv")
        pd.testing.assert_frame_equal(
            tested,
            orig[orig.method.isin(tested.method)].reset_index(drop=True),
            rtol=1e-10,
            atol=1e-10,
        )
        f = f[f.method.str.endswith("_fresh")]
    table(f, "fresh.csv" if replay else "forecasts.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    predict(a.cache, a.write, a.replay)
