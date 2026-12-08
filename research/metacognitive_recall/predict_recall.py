"""Freeze both treatment forecasts and equal-capacity priorities for each excluded person."""

import argparse
import itertools
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fit_recall import SPEC_FILE, archive
from recall_data import FEATURES, HERE, fit_data, frame, table
from train import seeded_cpu_rng

sys.path.insert(0, str(HERE.parent / "exercise_memory"))
from forecast import allocation
from verify import restore


def readout(draws, model, target):
    base = (target - model["mean"][:2]) / model["sd"][:2]
    net = draws[:, 2].astype(float) * model["sd"][2] + model["mean"][2]
    count = math.ceil(len(net) / 10)
    scores = []
    for row in base:
        distance = ((draws[:, :2] - row) ** 2).sum(axis=1)
        nearest = np.argsort(distance, kind="stable")[:count]
        scores.append(np.clip(net[nearest].mean(), -8, 8))
    return np.asarray(scores)


def forecast(cache, write):
    torch.set_num_threads(1)
    cpus = os.sched_getaffinity(0)
    df = frame(cache, ["pre", "three"])
    spec = json.loads(SPEC_FILE.read_bytes())
    predictions, individual_runs = [], []
    for fold, arm in itertools.product(range(3), range(2)):
        held = df[df.fold == fold]
        raw, meta = fit_data(df, fold, arm)
        assert set(held.index).isdisjoint(meta["participant"])
        target = held[FEATURES].to_numpy()
        rows = held[["fold", "arm", "pre_net", *FEATURES]].copy()
        rows["candidate"] = arm
        rows["persistence"] = held.pre_net
        rows["arm_mean"] = raw[:, 2].mean()
        coef = np.linalg.lstsq(
            np.c_[np.ones(len(raw)), raw[:, :2]], raw[:, 2], rcond=None
        )[0]
        rows["regression"] = np.clip(np.c_[np.ones(len(held)), target] @ coef, -8, 8)
        combined = defaultdict(list)
        for variant, seed in itertools.product(spec["variants"], spec["seeds"]):
            with np.load(archive(fold, arm, variant, seed)) as a, seeded_cpu_rng(seed):
                np.testing.assert_array_equal(a["participant"], meta["participant"])
                assert a["input_sha256"] == meta["input_sha256"]
                model = restore(a, spec, variant, seed, cpus)
                orig, fresh = [
                    model.sample(0, 4096, seed=offset + seed).astype(np.float32)
                    for offset in (8003, 9003)
                ]
                np.testing.assert_array_equal(orig, a["draws_3000"])
                assert not np.array_equal(orig, fresh)
                for step, draws in [
                    ("750", a["draws_750"]),
                    ("1500", a["draws_1500"]),
                    ("3000", orig),
                    ("fresh", fresh),
                ]:
                    scores = readout(draws, a, target)
                    combined[step].append(scores)
                    individual_runs.extend(
                        (person, fold, arm, variant, seed, step, y)
                        for person, y in zip(held.index, scores, strict=True)
                    )
        for key, runs in combined.items():
            rows["gan_" + key] = np.mean(runs, axis=0)
        predictions.append(rows.reset_index())
    pred = pd.concat(predictions).sort_values(["participant", "candidate"])
    table("forecasts", pred, write)
    table(
        "seed_readouts",
        pd.DataFrame(
            individual_runs,
            columns=[
                "participant",
                "fold",
                "candidate",
                "variant",
                "seed",
                "checkpoint",
                "prediction",
            ],
        ),
        write,
    )
    choices = df[["arm", "fold", "pre_wrong"]].copy()
    choices["random"] = 1 / 3
    choices["mistakes"] = allocation(-choices.pre_wrong.to_numpy())
    for method in [
        "arm_mean",
        "regression",
        "gan_750",
        "gan_1500",
        "gan_3000",
        "gan_fresh",
    ]:
        wide = pred.pivot(index="participant", columns="candidate", values=method)
        delta = wide[1] - wide[0]
        choices[method + "_gain"] = delta
        choices[method] = allocation(-delta.to_numpy())
    table("priorities", choices.reset_index(), write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    forecast(args.cache, args.write)
