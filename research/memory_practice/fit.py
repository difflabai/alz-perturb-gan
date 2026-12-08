"""Fit a joint predictor and memory score distribution within each training fold."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from source import HERE, STUDIES

sys.path.insert(0, str(HERE.parent / "replication_priorities/risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    seeded_cpu_rng,
)

STEPS = (750, 1500, 3000)


def fit(study, fold, setting, seed, write):
    data = pd.read_csv(HERE / f"{study}.csv")
    held_out = (data.person - 1) % 5 == fold
    training = data.loc[~held_out, ["person", "predictor", "outcome"]]
    train = training[["predictor", "outcome"]].to_numpy()
    assert len(train) == {"event": 12, "app": 16}[study]
    mean, sd = train.mean(axis=0), train.std(axis=0)
    assert (sd > 0).all()
    x = (train - mean) / sd
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    spec = json.loads(SPEC_FILE.read_bytes())
    assert version("particlegan") == spec["release"]
    cfg = spec["variants"][setting].copy()
    lr = cfg.pop("lr")
    out = {
        "mean": np.array(mean),
        "sd": np.array(sd),
        "input_sha256": np.array(
            hashlib.sha256(training.to_csv(index=False).encode()).hexdigest()
        ),
        "train_ids": training.person.to_numpy(),
    }
    affinity = os.sched_getaffinity(0)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            x.shape[1],
            1,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **cfg),
        )
        os.sched_setaffinity(0, affinity)
        (noise,) = (
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        )

        def capture(step):
            if step in STEPS:
                old = noise.sigma
                try:
                    noise.sigma = spec["draw_jitter"]
                    draws = model.sample(0, 4096, seed=8003 + seed)
                    assert (
                        draws.shape == (4096, x.shape[1]) and np.isfinite(draws).all()
                    )
                    out[f"draws_{step}"] = draws.astype(np.float32)
                finally:
                    noise.sigma = old

        model.fit(
            x,
            np.zeros(len(x), dtype=int),
            spec["updates"],
            min_condition_rows=2,
            after_step=capture,
        )
        assert model.trainer.completed_steps == 3000
        for prefix, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for key, value in module.state_dict().items():
                out[f"{prefix}.{key}"] = (
                    value.detach().cpu().numpy().copy()
                    if torch.is_tensor(value)
                    else np.array(json.dumps(value, sort_keys=True))
                )
    path = HERE / "weights" / f"{study}-{fold}-{setting}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.npz")
        try:
            np.savez_compressed(temporary, **out)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        with np.load(path) as saved:
            assert set(saved.files) == set(out)
            for key, value in out.items():
                np.testing.assert_array_equal(value, saved[key])
    print(path.name, "saved" if write else "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("fold", type=int, choices=range(5))
    p.add_argument("setting", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit(a.study, a.fold, a.setting, a.seed, a.write)
