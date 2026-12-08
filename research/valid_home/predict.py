"""Freeze 26-week functional forecasts and equal-capacity home therapy offers."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from data import FEATURES, design, inputs, key, table, training
from fit import SPEC_FILE, archive, restore, seeded_cpu_rng
from sklearn.linear_model import LogisticRegression


def select(frame, score):
    ranks = frame[["id"]].assign(
        score=np.asarray(score), tie=frame.id.map(lambda i: key("tie", i))
    )
    order = ranks.sort_values(["score", "tie"], ascending=[False, True])
    return frame.index.isin(order.index[: len(frame) // 2]).astype(int)


def risk(rows, weights, center, scale, target):
    model = LogisticRegression(C=1).fit(
        (rows[:, :-1] - center) / scale, rows[:, -1], sample_weight=weights
    )
    return model.predict_proba(target)[:, 1]


def probabilities(cache, held):
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_bytes())
    dev = training(cache)
    assert set(held.id).isdisjoint(dev.id)
    out = held[["id"]].copy()
    cpus = os.sched_getaffinity(0)
    for arm in (0, 1):
        raw, meta = inputs(dev, arm)
        n = len(raw)
        center, scale = raw[:, :-1].mean(0), raw[:, :-1].std(0)
        target = (held[FEATURES].to_numpy(float) - center) / scale

        out[f"mean_{arm}"] = raw[:, -1].mean()
        out[f"logistic_{arm}"] = risk(raw, np.ones(n), center, scale, target)
        for variant in spec["variants"]:
            estimates = {}
            for seed in spec["seeds"]:
                with np.load(archive(arm, variant, seed)) as a:
                    for key, value in meta.items():
                        np.testing.assert_array_equal(a[key], value)
                    np.testing.assert_array_equal(a["mean"], raw.mean(0))
                    np.testing.assert_array_equal(a["sd"], raw.std(0))
                    with seeded_cpu_rng(seed):
                        model = restore(a, spec, variant, seed, cpus)
                        old, fresh = (
                            model.sample(0, 4096, seed=s + seed).astype(np.float32)
                            for s in (8003, 9003)
                        )
                    np.testing.assert_array_equal(old, a["draws_3000"])
                    assert not np.array_equal(old, fresh)
                    for step, draw in [
                        (750, a["draws_750"]),
                        (1500, a["draws_1500"]),
                        (3000, old),
                        ("fresh", fresh),
                    ]:
                        gen = np.clip(
                            draw.astype(float) * a["sd"] + a["mean"],
                            raw.min(0),
                            raw.max(0),
                        )
                        gen[:, -1] = gen[:, -1] >= 0.5
                        pred = risk(
                            np.vstack([raw, gen]),
                            np.r_[np.ones(n), np.full(len(gen), n / len(gen))] / 2,
                            center,
                            scale,
                            target,
                        )
                        estimates.setdefault(step, []).append(pred)
            for step, values in estimates.items():
                out[f"{variant}_{step}_{arm}"] = np.mean(values, axis=0)
    return out


def allocate(held, predictions):
    out = predictions.loc[held.index].copy()
    for col in list(out):
        if col.endswith("_1") and col != "mean_1":
            name = col[:-2]
            out["offer_" + name] = select(held, out[col] - out[name + "_0"])
    out["offer_more_help"] = select(held, held.badls)
    out["offer_less_help"] = select(held, -held.badls)
    out["offer_lottery"] = (len(held) // 2) / len(held)
    return out


def predict(cache, write):
    d = design(cache)
    held = d[d.held].sort_values("id")
    out = allocate(held, probabilities(cache, held))
    table(out, "forecasts.csv", write)
    print("Reserved families", len(held), "places", out.offer_primary_3000.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    predict(args.cache, args.write)
