"""Train matched controls and separate treatment-arm models with the ALZ implementation."""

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
TRIAL = HERE.parent / "cannabinoid_cognitive_function"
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

COLUMNS = ["early_mmse", "late_adas", "late_dsrs"]
STEPS = (0, 750, 1500, 3000)


def dataset(case, fold):
    path = TRIAL / f"train_{fold}.csv"
    frame = pd.read_csv(path).dropna(subset=COLUMNS)
    raw = frame[COLUMNS].to_numpy()
    template_sd = raw.std(axis=0)
    if case == "clinical":
        return raw, frame.arm.to_numpy(), template_sd
    if fold != 0:
        raise ValueError("The control template uses training fold zero")
    offset = template_sd * [0, 1, 1] if case == "positive" else np.zeros(3)
    return (
        np.vstack((raw - offset, raw + offset)),
        np.repeat([0, 1], len(raw)),
        template_sd,
    )


def filename(case, fold, arm, variant, seed):
    return HERE / "fits" / f"{case}-{fold}-{arm}-{variant}-{seed}.npz"


def fit(case, fold, arm, variant, seed, write):
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    spec = json.loads(SPEC_FILE.read_bytes())
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    if arm == "shared" and case == "clinical":
        raise ValueError("The original study already provides the shared clinical fits")
    raw, labels, template_sd = dataset(case, fold)
    mean, sd = raw.mean(axis=0), raw.std(axis=0)
    x = (raw - mean) / sd
    n_conditions = 2 if arm == "shared" else 1
    if n_conditions == 1:
        x = x[labels == int(arm)]
        labels = np.zeros(len(x), dtype=int)
    assert np.bincount(labels, minlength=n_conditions).min() >= 2
    cfg = spec["variants"][variant].copy()
    lr = cfg.pop("lr")
    stored = {
        "mean": mean,
        "sd": sd,
        "template_sd": template_sd,
        "train_sha256": np.array(
            hashlib.sha256((TRIAL / f"train_{fold}.csv").read_bytes()).hexdigest()
        ),
    }
    affinity = os.sched_getaffinity(0)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            3,
            n_conditions,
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
            if step not in STEPS:
                return
            old = noise.sigma
            try:
                noise.sigma = spec["draw_jitter"]
                draws = np.stack(
                    [
                        model.sample(k, 4096, seed=8003 + seed)
                        for k in range(n_conditions)
                    ]
                )
                assert np.isfinite(draws).all()
                stored[f"draws_{step}"] = draws.astype(np.float32)
            finally:
                noise.sigma = old

        capture(0)
        model.fit(x, labels, spec["updates"], min_condition_rows=2, after_step=capture)
        assert model.trainer.completed_steps == 3000
        for prefix, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for key, value in module.state_dict().items():
                stored[f"{prefix}.{key}"] = (
                    value.detach().cpu().numpy().copy()
                    if torch.is_tensor(value)
                    else np.array(json.dumps(value, sort_keys=True))
                )
    path = filename(case, fold, arm, variant, seed)
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **stored)
    else:
        with np.load(path) as saved:
            assert set(stored) == set(saved.files)
            for key, value in stored.items():
                np.testing.assert_array_equal(value, saved[key])
    print(path.name, "saved" if write else "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["positive", "sham", "clinical"])
    p.add_argument("fold", type=int, choices=range(3))
    p.add_argument("arm", choices=["shared", "0", "1"])
    p.add_argument("variant", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit(a.case, a.fold, a.arm, a.variant, a.seed, a.write)
