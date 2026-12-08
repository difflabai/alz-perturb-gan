"""Freeze six-month forecasts in early and late homes from baseline information."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from data import FEATURES, baseline, inputs, table, training, visits
from fit import SPEC_FILE, archive, restore, seeded_cpu_rng
from sklearn.linear_model import Ridge


def forecast(cache, write):
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_bytes())
    dev = training(cache)
    real, meta = inputs(dev)
    held = baseline(visits(cache, "baseline"))
    held = held.loc[held.sequence.ne(2)].dropna(subset=FEATURES).sort_values("id")
    assert set(held.home).isdisjoint(dev.home) and set(held.id).isdisjoint(dev.id)
    lo, hi = real.min(0), real.max(0)
    center, scale = real[:, :-1].mean(0), real[:, :-1].std(0)
    target = np.clip(held[FEATURES].to_numpy(float), lo[:-1], hi[:-1])
    n = len(real)

    def predict(rows, weights):
        model = Ridge(alpha=10).fit(
            (rows[:, :-1] - center) / scale, rows[:, -1], sample_weight=weights
        )
        return np.clip(model.predict((target - center) / scale), 0, 100)

    out = held[["id", "sequence", "home"]].copy()
    out["development_mean"] = real[:, -1].mean()
    out["baseline_score"] = held.baseline
    out["ridge"] = predict(real, np.ones(n))
    cpus = os.sched_getaffinity(0)
    for variant in spec["variants"]:
        by_step = {}
        for seed in spec["seeds"]:
            with np.load(archive(variant, seed)) as a:
                for name, value in meta.items():
                    np.testing.assert_array_equal(a[name], value)
                np.testing.assert_array_equal(a["mean"], real.mean(0))
                np.testing.assert_array_equal(a["sd"], real.std(0))
                with seeded_cpu_rng(seed):
                    model = restore(a, spec, variant, seed, cpus)
                    old, fresh = (
                        model.sample(0, 4096, seed=offset + seed).astype(np.float32)
                        for offset in (8003, 9003)
                    )
                np.testing.assert_array_equal(old, a["draws_3000"])
                assert not np.array_equal(old, fresh)
                for step, draws in [
                    (750, a["draws_750"]),
                    (1500, a["draws_1500"]),
                    (3000, old),
                    ("fresh", fresh),
                ]:
                    generated = np.clip(
                        draws.astype(float) * a["sd"] + a["mean"], lo, hi
                    )
                    weights = np.r_[np.ones(n), np.full(len(draws), n / len(draws))] / 2
                    pred = predict(np.vstack([real, generated]), weights)
                    by_step.setdefault(step, []).append(pred)
        for step, estimates in by_step.items():
            out[f"{variant}_{step}"] = np.mean(estimates, axis=0)
    table(out, "forecasts.csv", write)
    print(f"{len(out)} baseline forecasts, {out.home.nunique()} reserved homes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    forecast(a.cache, a.write)
