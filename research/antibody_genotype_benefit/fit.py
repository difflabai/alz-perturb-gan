"""Forecast relative clinical effects by APOE copy number using the shared ALZ formulation."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent

sys.path.insert(0, str(HERE.parent / "replication_priorities/risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    check_pypi,
    seeded_cpu_rng,
)

STEPS = (750, 1500, 3000)


def table(frame, filename, write):
    path = HERE / filename
    content = frame.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    if write:
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Result differs for {filename}")


def development():
    d = pd.read_csv(HERE / "development.csv")
    assert not d.duplicated(["endpoint", "copies"]).any()
    assert d.groupby("copies").size().tolist() == [3, 3, 3]
    return d.assign(
        ratio=d.difference_active_minus_placebo / d.overall_active_minus_placebo
    )


def train(variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    assert (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
        and version("particlegan") == spec["release"]
    )
    check_pypi(spec)
    source = HERE / "development.csv"
    d = development()
    obs = d[["ratio"]].to_numpy()
    labels = d.copies.to_numpy()
    mean, sd = obs.mean(), obs.std()
    features = (obs - mean) / sd
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**spec["settings"], **config)
    saved = {
        "development_sha256": np.array(hashlib.sha256(source.read_bytes()).hexdigest()),
        "mean": mean,
        "sd": sd,
    }
    affinity = os.sched_getaffinity(0)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            3,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        os.sched_setaffinity(0, affinity)

        def capture(step):
            if step not in STEPS:
                return
            (noise,) = [
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            ]
            old = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                draws = np.stack(
                    [model.sample(k, 4096, seed=8003 + seed) for k in range(3)]
                )
                assert np.isfinite(draws).all()
                unscaled = draws.astype(float) * sd + mean
                saved[f"forecast_{step}"] = unscaled.mean(axis=(1, 2))
                if step == spec["updates"]:
                    saved["draws"] = draws
            finally:
                noise.sigma = old

        model.fit(
            features, labels, spec["updates"], min_condition_rows=2, after_step=capture
        )
        assert model.trainer.completed_steps == spec["updates"]
        for net, module in (
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ):
            for k, v in module.state_dict().items():
                saved[f"{net}.{k}"] = (
                    v.detach().cpu().numpy().copy()
                    if torch.is_tensor(v)
                    else np.array(json.dumps(v, sort_keys=True))
                )
    path = HERE / "weights" / f"{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **saved)
    else:
        with np.load(path) as prev:
            assert set(prev.files) == set(saved)
            for k, v in saved.items():
                np.testing.assert_array_equal(prev[k], v)
    print(path.name, "saved" if write else "verified", flush=True)


def freeze(write):
    source = development()
    mean = source.groupby("copies").ratio.mean()
    pred = pd.DataFrame(
        {
            "common": 1.0,
            "source_cdr": source[source.endpoint == "CDR-SB"].set_index("copies").ratio,
            "source_average": mean,
            "half_shrinkage": (mean + 1) / 2,
        }
    )
    checks = []
    for variant in ("primary", "challenger"):
        per_seed = []
        for seed in (22, 251):
            with np.load(HERE / "weights" / f"{variant}-{seed}.npz") as archive:
                for step in STEPS:
                    ratios = archive[f"forecast_{step}"]
                    checks.extend(
                        (variant, seed, step, g, ratio)
                        for g, ratio in enumerate(ratios)
                    )
                per_seed.append(archive["forecast_3000"])
        pred[variant] = np.mean(per_seed, axis=0)
    table(pred.reset_index(), "forecasts.csv", write)
    table(
        pd.DataFrame(checks, columns=["variant", "seed", "updates", "copies", "ratio"]),
        "checkpoints.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", choices=["primary", "challenger", "freeze"])
    p.add_argument("seed", type=int, nargs="?", choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.job == "freeze":
        freeze(a.write)
    else:
        train(a.job, a.seed, a.write)
