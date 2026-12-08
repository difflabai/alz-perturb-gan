"""Freeze the probability of functional loss conditional on the available assessment."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import CLASSES, FEATURES, screening, table, training
from fit import SPEC_FILE, archive, restore, seeded_cpu_rng
from scipy.spatial.distance import cdist
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression


def density(points, queries, h):
    squared = cdist(queries, points, "sqeuclidean")
    # All classes share dimension and bandwidth, so the normalizing constant cancels.
    return logsumexp(-squared / (2 * h * h), axis=1) - np.log(len(points))


def posterior(logs, prior):
    return expit(np.log(prior / (1 - prior)) + logs[1] - logs[0])


def predict(cache, write):
    torch.set_num_threads(1)
    cpus = os.sched_getaffinity(0)
    spec = json.loads(SPEC_FILE.read_bytes())
    data = training(cache)
    held = screening(cache).query("mri==2")
    x = np.vstack([data[k][0] for k in CLASSES])
    y = np.concatenate([np.repeat(k, len(data[k][0])) for k in CLASSES])
    q = held[FEATURES].to_numpy(float)
    mean, sd = x.mean(0), x.std(0)
    z = (x - mean) / sd
    query = (q - mean) / sd
    prior = y.mean()
    h = len(x) ** (-1 / (4 + x.shape[1]))
    real = [density(z[y == k], query, h) for k in CLASSES]
    prob = {
        "incidence": np.repeat(prior, len(q)),
        "observed_density": posterior(real, prior),
    }
    rank = {}
    for name, design, test in [
        ("logistic", x, q),
        ("mmse_loss", -x[:, 3:4], -q[:, 3:4]),
        ("endpoint_mmse", -(x[:, 2:3] + x[:, 3:4]), -(q[:, 2:3] + q[:, 3:4])),
    ]:
        center, scale = design.mean(0), design.std(0)
        model = LogisticRegression(C=1, max_iter=1000).fit((design - center) / scale, y)
        prob[name] = model.predict_proba((test - center) / scale)[:, 1]
        if name != "logistic":
            rank[name] = test.ravel()
    audit = []
    for variant in spec["variants"]:
        predictions = {}
        for seed in spec["seeds"]:
            logs = {}
            for k in CLASSES:
                raw, meta = data[k]
                assert not set(held.index) & set(meta["train_rows"])
                with np.load(archive(k, variant, seed)) as a:
                    for key, value in meta.items():
                        np.testing.assert_array_equal(a[key], value)
                    np.testing.assert_array_equal(a["mean"], raw.mean(0))
                    with seeded_cpu_rng(seed):
                        gen = restore(a, spec, variant, seed, cpus)
                        old, fresh = [
                            gen.sample(0, 4096, seed=seed + s).astype(np.float32)
                            for s in (8003, 9003)
                        ]
                    np.testing.assert_array_equal(old, a["draws_3000"])
                    assert not np.array_equal(old, fresh)
                    for step, draw in [
                        ("750", a["draws_750"]),
                        ("1500", a["draws_1500"]),
                        ("3000", old),
                        ("fresh", fresh),
                    ]:
                        generated = draw.astype(float) * a["sd"] + a["mean"]
                        logs.setdefault(step, {})[k] = density(
                            (generated - mean) / sd, query, h
                        )
                        if step == "3000":
                            inside = (
                                (q >= generated.min(0)) & (q <= generated.max(0))
                            ).all(1)
                            audit.append(
                                {
                                    "variant": variant,
                                    "seed": seed,
                                    "class": CLASSES[k],
                                    "n_train": len(raw),
                                    "n_held": len(q),
                                    "held_in_generated_range": int(inside.sum()),
                                }
                            )
            for step, values in logs.items():
                mixture = [
                    np.logaddexp(real[k], values[k]) - np.log(2) for k in CLASSES
                ]
                for mode, result in [
                    ("mixed", posterior(mixture, prior)),
                    ("generated", posterior(values, prior)),
                ]:
                    predictions.setdefault(f"{variant}_{mode}_{step}", []).append(
                        result
                    )
        prob.update(
            {name: np.mean(values, axis=0) for name, values in predictions.items()}
        )
    rows = []
    for method, p in prob.items():
        rows.append(
            pd.DataFrame(
                {
                    "workbook_row": held.index,
                    "method": method,
                    "risk": p,
                    "priority": rank.get(method, p),
                }
            )
        )
    table("forecasts.csv", pd.concat(rows, ignore_index=True), write)
    table("coverage.csv", audit, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    predict(a.cache, a.write)
