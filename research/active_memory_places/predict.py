"""Freeze year-one memory forecasts and equal-capacity offers from baseline."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from data import FEATURES, inputs, reserved, table, training
from fit import SPEC_FILE, archive, restore, seeded_cpu_rng
from sklearn.linear_model import LogisticRegression


def select(frame, score):
    ranks = frame[["id", "site"]].copy()
    ranks["score"] = np.asarray(score)
    ranks["tie"] = [
        hashlib.sha256(f"active-memory-{i}".encode()).hexdigest() for i in ranks.id
    ]
    order = ranks.sort_values(["site", "score", "tie"], ascending=[True, False, True])
    selected = (
        order.groupby("site").cumcount()
        < order.groupby("site").id.transform("size") // 2
    )
    return selected.reindex(frame.index).astype(int)


def risk(rows, weights, center, scale, target):
    model = LogisticRegression(C=1).fit(
        (rows[:, :-1] - center) / scale, rows[:, -1], sample_weight=weights
    )
    return model.predict_proba(target)[:, 1]


def probabilities(cache, held):
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_bytes())
    dev = training(cache)
    assert set(held.site).isdisjoint(dev.site)
    out = held[["id", "site"]].copy()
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
    out["offer_low"] = select(held, -held.hvltt)
    out["offer_high"] = select(held, held.hvltt)
    size = held.groupby("site").id.transform("size")
    out["offer_lottery"] = (size // 2) / size
    return out


def predict(cache, write):
    held = reserved(cache).sort_values("id")
    out = allocate(held, probabilities(cache, held))
    table(out, "forecasts.csv", write)
    print("Reserved people by center", out.groupby("site").size().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    predict(args.cache, args.write)
