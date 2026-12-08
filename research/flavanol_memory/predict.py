"""Freeze randomized-arm recall forecasts and enrollment rules in assay participants."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import FEATURES, baseline, inputs, table, training
from fit import SPEC_FILE, archive, restore, seeded_cpu_rng
from sklearn.linear_model import Ridge


def design(raw, mean, sd):
    # The fixed hinge allows a distinct diet slope below the published low tertile.
    return np.column_stack([(raw - mean) / sd, np.maximum(37.5 - raw[:, 1], 0) / sd[1]])


def fitted(raw, weights, target, mean, sd):
    model = Ridge(alpha=10).fit(
        design(raw[:, :3], mean, sd), raw[:, 3], sample_weight=weights
    )
    return np.clip(model.predict(design(target, mean, sd)), 0, 20)


def highest(frame, score, capacity):
    order = pd.DataFrame({"id": frame.id, "score": score}).sort_values(
        ["score", "id"], ascending=[False, True]
    )
    return frame.id.isin(order.head(capacity).id).astype(int)


def predict(cache, write):
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_bytes())
    dev = training(cache)
    held = baseline(cache).dropna(subset=[*FEATURES, "urine"]).copy()
    assert len(held) == 1296 and not set(held.id) & set(dev.id)
    target = held[FEATURES].to_numpy(float)
    real = dev[[*FEATURES, "mr_ir"]].to_numpy(float)
    mean, sd = real[:, :3].mean(0), real[:, :3].std(0)
    out = held[
        ["id", "age", "diet", "baseline", "urine", "urine_tertile", "diet_tertile"]
    ].copy()
    out["pooled"] = fitted(real, np.ones(len(real)), target, mean, sd)
    cpus = os.sched_getaffinity(0)
    support = []
    for arm in (0, 1):
        train, meta = inputs(dev, arm)
        n = len(train)
        out[f"mean_arm{arm}"] = train[:, 3].mean()
        out[f"ridge_arm{arm}"] = fitted(train, np.ones(n), target, mean, sd)
        for variant in spec["variants"]:
            by_method = {}
            for seed in spec["seeds"]:
                with np.load(archive(arm, variant, seed)) as a:
                    for key, value in meta.items():
                        np.testing.assert_array_equal(a[key], value)
                    np.testing.assert_array_equal(a["mean"], train.mean(0))
                    np.testing.assert_array_equal(a["sd"], train.std(0))
                    with seeded_cpu_rng(seed):
                        model = restore(a, spec, variant, seed, cpus)
                        old, fresh = (
                            model.sample(0, 4096, seed=seed + offset).astype(np.float32)
                            for offset in (8003, 9003)
                        )
                    np.testing.assert_array_equal(old, a["draws_3000"])
                    assert not np.array_equal(old, fresh)
                    for step, draw in [
                        (750, a["draws_750"]),
                        (1500, a["draws_1500"]),
                        (3000, old),
                        ("fresh", fresh),
                    ]:
                        generated = draw.astype(float) * a["sd"] + a["mean"]
                        synthetic_weight = np.full(len(draw), n / len(draw))
                        mixed = np.vstack([train, generated])
                        weight = np.r_[np.ones(n), synthetic_weight] / 2
                        pred = fitted(mixed, weight, target, mean, sd)
                        by_method.setdefault(f"{variant}_{step}", []).append(pred)
                        if step == 3000:
                            only = fitted(generated, synthetic_weight, target, mean, sd)
                            by_method.setdefault(f"{variant}_generated", []).append(
                                only
                            )
                            for i, name in enumerate([*FEATURES, "year1"]):
                                support.append(
                                    [
                                        arm,
                                        variant,
                                        seed,
                                        name,
                                        generated[:, i].std() / train[:, i].std(),
                                    ]
                                )
            for method, values in by_method.items():
                out[f"{method}_arm{arm}"] = np.mean(values, axis=0)
    out["select_urine"] = out.urine_tertile.eq(0).astype(int)
    capacity = int(out.select_urine.sum())
    out["select_diet"] = highest(out, -out.diet, capacity)
    out["select_published_diet"] = out.diet_tertile.eq(0).astype(int)
    for col in list(out):
        if col.endswith("_arm1") and not col.startswith("mean_"):
            method = col.removesuffix("_arm1")
            out["select_" + method] = highest(
                out, out[col] - out[method + "_arm0"], capacity
            )
    table(out, "forecasts.csv", write)
    table(
        pd.DataFrame(
            support,
            columns=["arm", "variant", "seed", "feature", "generated_sd_over_real"],
        ),
        "spread.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    predict(args.cache, args.write)
