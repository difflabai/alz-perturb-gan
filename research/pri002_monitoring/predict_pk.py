"""Freeze person-held-out week-four forecasts and flags using only the one-hour sample."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

# isort: split
from cohort import HERE, TARGETS, profiles, table, training
from fit_pk import SPEC_FILE, archive

# fit_pk adds the shared ALZ trainer to the import path.
# isort: split
from train import seeded_cpu_rng

sys.path.insert(0, str(HERE.parent / "exercise_memory"))
from verify import restore


def read_draws(a, variant, seed, spec, cpus):
    with seeded_cpu_rng(seed):
        model = restore(a, spec, variant, seed, cpus)
        original, fresh = [
            model.sample(0, 4096, seed=seed + off).astype(np.float32)
            for off in (8003, 9003)
        ]
    np.testing.assert_array_equal(original, a["draws_3000"])
    assert not np.array_equal(original, fresh)
    return {
        "750": a["draws_750"],
        "1500": a["draws_1500"],
        "3000": original,
        "fresh": fresh,
    }


def estimate(sample, q, scaled):
    values = sample[:, 1:] - sample[:, :1] if scaled else sample[:, 1:]
    values_by_person = []
    for x in q:
        distances = np.abs(sample[:, 0] - x)
        edge = np.partition(distances, 127)[127]
        near, tie = distances < edge, distances == edge
        weights = near + tie * ((128 - near.sum()) / tie.sum())
        values_by_person.append(
            np.average(values, axis=0, weights=weights) + (x if scaled else 0)
        )
    return np.asarray(values_by_person)


def forecast(cache, write):
    torch.set_num_threads(1)
    cpus = os.sched_getaffinity(0)
    spec = json.loads(SPEC_FILE.read_bytes())
    first = profiles(cache, 1)
    early = profiles(cache, 28, early=True).dropna(subset=["c1"])
    assert (early.c1 > 0).all()
    rows, cover = [], []
    for fold in range(3):
        held = early[early.fold == fold]
        raw, meta = training(first, fold)
        assert not set(held.index) & set(meta["participant"])
        c = np.exp(raw[:, 0])
        areas = np.exp(raw[:, 1:])
        h = held.c1.to_numpy()[:, None]
        q = np.log(h[:, 0])
        mx, sx = raw[:, 0].mean(), raw[:, 0].std()
        ridge = Ridge(alpha=1).fit(((raw[:, :1] - mx) / sx), raw[:, 1:])
        ratio = np.median(areas / c[:, None], axis=0)
        simple = {
            "training_median": np.tile(np.median(areas, axis=0), (len(h), 1)),
            "proportional": h * ((c @ areas) / (c @ c)),
            "median_ratio": h * ratio,
            "log_ridge": np.exp(ridge.predict((np.log(h) - mx) / sx)),
            "day1_area": first.loc[held.index, TARGETS].to_numpy(),
        }
        forecasts = dict(simple)
        for variant in spec["variants"]:
            ensemble, usable = {}, []
            for seed in spec["seeds"]:
                with np.load(archive(fold, variant, seed)) as a:
                    for key, expected in meta.items():
                        np.testing.assert_array_equal(a[key], expected)
                    for step, draws in read_draws(a, variant, seed, spec, cpus).items():
                        sample = draws.astype(float) * a["sd"] + a["mean"]
                        lower, upper = sample[:, 0].min(), sample[:, 0].max()
                        inside_training = (q >= raw[:, 0].min()) & (
                            q <= raw[:, 0].max()
                        )
                        inside_generated = (q >= lower) & (q <= upper)
                        cover.extend(
                            {
                                "person": i,
                                "fold": fold,
                                "method": variant,
                                "seed": seed,
                                "step": step,
                                "c1": v,
                                "generated_min": np.exp(lower),
                                "generated_max": np.exp(upper),
                                "observed_min": c.min(),
                                "observed_max": c.max(),
                                "inside_observed": o,
                                "inside_generated": g,
                            }
                            for i, v, o, g in zip(
                                held.index, held.c1, inside_training, inside_generated
                            )
                        )
                        if step == "3000":
                            usable.append(inside_training & inside_generated)
                        for kind in ("direct", "scaled"):
                            ensemble.setdefault(f"{variant}_{step}_{kind}", []).append(
                                estimate(sample, q, kind == "scaled")
                            )
            forecasts.update(
                {k: np.exp(np.mean(v, axis=0)) for k, v in ensemble.items()}
            )
            supported = np.logical_and.reduce(usable)
            forecasts[f"{variant}_guarded"] = np.where(
                supported[:, None],
                forecasts[f"{variant}_3000_direct"],
                forecasts["median_ratio"],
            )
        for method, values in forecasts.items():
            for i, participant in enumerate(held.index):
                rows.append(
                    {
                        "person": participant,
                        "fold": fold,
                        "c1": h[i, 0],
                        "method": method,
                        **dict(zip(TARGETS, values[i])),
                    }
                )
    forecasts = pd.DataFrame(rows).sort_values(["method", "person"])
    table("forecasts.csv", forecasts, write)
    table("coverage.csv", pd.DataFrame(cover), write)
    ranks = forecasts[["person", "method", "late"]].copy()
    ranks = pd.concat(
        [
            ranks,
            early.reset_index()
            .rename(columns={"c1": "late"})
            .assign(method="measured_hour1")[ranks.columns],
        ]
    )
    ranks = ranks.sort_values(["method", "late", "person"])
    ranks["rank_lowest_first"] = ranks.groupby("method").cumcount() + 1
    table("early_ranks.csv", ranks, write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    forecast(a.cache, a.write)
