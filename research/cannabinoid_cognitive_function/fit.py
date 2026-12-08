"""Train an arm-conditional ALZ model on the other participants' early and later outcomes."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from sources import HERE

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


def fit(fold, variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"] and seed in spec["seeds"]
    check_pypi(spec)
    source = HERE / f"train_{fold}.csv"
    df = pd.read_csv(source).dropna()
    labels = df.arm.to_numpy()
    raw = df[["early_mmse", "late_adas", "late_dsrs"]].to_numpy()
    mean = raw.mean(axis=0)
    sd = raw.std(axis=0)
    assert min(sd) > 0 and min(np.bincount(labels, minlength=2)) >= 2
    cfg = spec["variants"][variant].copy()
    lr = cfg.pop("lr")
    stored = {
        "source_sha256": np.array(hashlib.sha256(source.read_bytes()).hexdigest()),
        "mean": mean,
        "sd": sd,
    }
    affinity = os.sched_getaffinity(0)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            3,
            2,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **cfg),
        )
        os.sched_setaffinity(0, affinity)

        def capture(step):
            if step not in STEPS:
                return
            (noise,) = (
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            )
            old = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                draws = np.stack(
                    [model.sample(k, 4096, seed=8003 + seed) for k in range(2)]
                )
                assert draws.shape == (2, 4096, 3) and np.isfinite(draws).all()
                stored[f"standard_draws_{step}"] = draws
            finally:
                noise.sigma = old

        model.fit(
            (raw - mean) / sd,
            labels,
            spec["updates"],
            min_condition_rows=2,
            after_step=capture,
        )
        assert model.trainer.completed_steps == spec["updates"]
        for net, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for k, v in module.state_dict().items():
                stored[f"{net}.{k}"] = (
                    v.detach().cpu().numpy().copy()
                    if torch.is_tensor(v)
                    else np.array(json.dumps(v, sort_keys=True))
                )
    path = HERE / "weights" / f"fold{fold}-{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **stored)
    else:
        with np.load(path) as orig:
            assert set(stored) == set(orig.files)
            for k, v in stored.items():
                np.testing.assert_array_equal(orig[k], v)
    print(path.name, "saved" if write else "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=range(3), type=int)
    p.add_argument("variant", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit(a.fold, a.variant, a.seed, a.write)
