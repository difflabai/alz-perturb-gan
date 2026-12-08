"""Marginalize archived class distributions to measurements available at enrollment."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cohort import FEATURES, HERE, allocate, irish, table
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(HERE.parent / "rivastigmine_review"))
from data import CLASSES, screening, training
from data import FEATURES as KOREAN_FEATURES
from fit import SPEC_FILE, archive, check_pypi, restore, seeded_cpu_rng
from predict import density, posterior


def forecast(cache, write):
    torch.set_num_threads(1)
    spec = json.loads(SPEC_FILE.read_bytes())
    check_pypi(spec)
    data = training(cache / "korea")
    korea = (
        screening(cache / "korea")
        .query("mri==2")
        .rename(columns={"baseline_mmse": "screen"})
        .rename_axis("id")
        .reset_index()
    )
    for _, meta in data.values():
        assert set(korea.id).isdisjoint(meta["train_rows"])
    held = pd.concat(
        [korea.assign(cohort="Korea"), irish(cache).assign(cohort="Ireland")],
        ignore_index=True,
    )
    assert not held.duplicated(["cohort", "id"]).any()
    js = [KOREAN_FEATURES.index(c) for c in FEATURES]
    x = np.vstack([data[k][0][:, js] for k in CLASSES])
    y = np.concatenate([np.repeat(k, len(data[k][0])) for k in CLASSES])
    mean, sd = x.mean(0), x.std(0)
    q = held[FEATURES].to_numpy(float)
    z, target = (x - mean) / sd, (q - mean) / sd
    prior = y.mean()
    h = len(x) ** (-1 / (4 + len(js)))
    real = [density(z[y == k], target, h) for k in CLASSES]
    model = LogisticRegression(C=1, max_iter=1000).fit(z, y)
    risks = {
        "incidence": np.full(len(q), prior),
        "logistic": model.predict_proba(target)[:, 1],
        "observed_density": posterior(real, prior),
    }
    cpus = os.sched_getaffinity(0)
    for variant in spec["variants"]:
        estimates = {}
        for seed in spec["seeds"]:
            logs = {}
            for cls in CLASSES:
                raw, meta = data[cls]
                with np.load(archive(cls, variant, seed)) as a:
                    for key, val in meta.items():
                        np.testing.assert_array_equal(a[key], val)
                    np.testing.assert_array_equal(raw.mean(0), a["mean"])
                    np.testing.assert_array_equal(raw.std(0), a["sd"])
                    with seeded_cpu_rng(seed):
                        model = restore(a, spec, variant, seed, cpus)
                        old, fresh = (
                            model.sample(0, 4096, seed=s + seed).astype(np.float32)
                            for s in [8003, 9003]
                        )
                    np.testing.assert_array_equal(old, a["draws_3000"])
                    assert not np.array_equal(old, fresh)
                    for step, draw in [
                        (750, a["draws_750"]),
                        (1500, a["draws_1500"]),
                        (3000, old),
                        ("fresh", fresh),
                    ]:
                        gen = draw[:, js].astype(float) * a["sd"][js] + a["mean"][js]
                        logs.setdefault(step, {})[cls] = density(
                            (gen - mean) / sd, target, h
                        )
            for step, by_class in logs.items():
                mix = [np.logaddexp(real[k], by_class[k]) - np.log(2) for k in CLASSES]
                estimates.setdefault(step, []).append(posterior(mix, prior))
        for step, values in estimates.items():
            risks[f"{variant}_{step}"] = np.mean(values, axis=0)
    rows = []
    ranks = {
        **risks,
        "lower_function": -held.baseline_adl.to_numpy(),
        "lower_screen": -held.screen.to_numpy(),
    }
    for name, v in ranks.items():
        frame = held[["cohort", "id"]].assign(
            method=name, score=v, risk=risks.get(name, np.nan)
        )
        for cohort, g in frame.groupby("cohort"):
            k = 4 if cohort == "Ireland" else 15
            review = allocate(g.score, k)
            assert np.isclose(review.sum(), k)
            rows.append(g.assign(review=review))
    table("forecasts.csv", pd.concat(rows, ignore_index=True), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    forecast(a.cache, a.write)
