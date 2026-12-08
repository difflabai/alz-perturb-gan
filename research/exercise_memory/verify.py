"""Replay archived forecasts from restored ParticleGAN weights and redraw final priorities."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fit import ARMS, SPEC_FILE
from forecast import TARGETS, allocation, generated
from source import HERE, baseline, features, table

# fit imports the shared trainer from the frozen formulation directory.
# isort: split
from train import (
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    seeded_cpu_rng,
)


def restore(archive, spec, variant, seed, cpus):
    settings = spec["variants"][variant].copy()
    lr = settings.pop("lr")
    model = ConditionalPGAN(
        len(archive["mean"]),
        1,
        seed,
        recipe_name=spec["recipe"],
        learning_rate=lr,
        settings=TrainingSettings(**spec["settings"], **settings),
    )
    os.sched_setaffinity(0, cpus)
    for name, module in [
        ("generator", model.G),
        ("critic", model.D),
        ("prior", model.prior),
    ]:
        state = {}
        for key, default in module.state_dict().items():
            value = archive[f"{name}.{key}"]
            state[key] = (
                torch.from_numpy(value.copy())
                if torch.is_tensor(default)
                else json.loads(value.item())
            )
        module.load_state_dict(state)
    (noise,) = (
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    )
    noise.sigma = spec["draw_jitter"]
    return model


def verify(cache, write, capped=False):
    spec = json.loads(SPEC_FILE.read_text())
    d = baseline(cache)
    target = d[d.arm.isin(TARGETS)]
    x = features(target)
    forecasts = pd.read_csv(
        HERE / ("capped_forecasts.csv" if capped else "forecasts.csv")
    ).set_index("sheet_row")
    cpus = os.sched_getaffinity(0)
    rows = []
    for arm in ("training",) if capped else ARMS:
        for variant in ("primary",) if capped else spec["variants"]:
            original, new = [], []
            for seed in spec["seeds"]:
                path = (
                    HERE
                    / ("capped_weights" if capped else "weights")
                    / f"{arm}-{variant}-{seed}.npz"
                )
                with np.load(path) as a, seeded_cpu_rng(seed):
                    model = restore(a, spec, variant, seed, cpus)
                    draw = model.sample(0, 4096, seed=8003 + seed).astype(np.float32)
                    np.testing.assert_array_equal(draw, a["draws_3000"])
                    original.append(generated(a, draw, x))
                    fresh = model.sample(0, 4096, seed=9003 + seed).astype(np.float32)
                    assert not np.array_equal(draw, fresh)
                    new.append(generated(a, fresh, x))
            prior = np.mean(original, axis=0)
            redraw = np.mean(new, axis=0)
            method = f"{arm}_{variant}_3000"
            rows_ = (
                forecasts if capped else forecasts[forecasts.method == method]
            ).loc[target.index]
            np.testing.assert_allclose(prior, rows_.predicted, rtol=1e-9)
            np.testing.assert_allclose(allocation(prior), rows_.priority, atol=1e-9)
            w, wn = allocation(prior), allocation(redraw)
            rows.append(
                {
                    "method": method,
                    "mean_absolute_score_shift": abs(redraw - prior).mean(),
                    "maximum_score_shift": abs(redraw - prior).max(),
                    "slots_reassigned": abs(w - wn).sum() / 2,
                }
            )
    table(pd.DataFrame(rows), "capped_replay.csv" if capped else "redraw.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--write", action="store_true")
    p.add_argument("--capped", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    verify(args.cache, args.write, args.capped)
