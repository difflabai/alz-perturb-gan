"""Fit and verify one joint distribution using the frozen ALZ Unified v17 settings."""

import hashlib
import json
import os
from importlib.metadata import version

import numpy as np
import torch
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    seeded_cpu_rng,
)

STEPS = (750, 1500, 3000)


def fit_distribution(train, metadata, setting, seed, path, write):
    torch.set_num_threads(1)
    mean, sd = train.mean(axis=0), train.std(axis=0)
    assert (sd > 0).all()
    x = (train - mean) / sd
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    spec = json.loads(SPEC_FILE.read_bytes())
    assert version("particlegan") == spec["release"]
    cfg = spec["variants"][setting].copy()
    lr = cfg.pop("lr")
    out = {"mean": np.array(mean), "sd": np.array(sd), **metadata}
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
