"""Fit joint source-response models on whole training compounds."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from source import HERE, FEATURES, KEYS, training, digest

sys.path.insert(0, str(HERE.parent / "replication_priorities/risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    check_pypi,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    seeded_cpu_rng,
)

STEPS = (750, 1500, 3000)


def fit(fold, setting, seed, write):
    torch.set_num_threads(1)
    frame = training(fold)
    cols = FEATURES + ["target_score"]
    train = frame[cols].to_numpy()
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
        "input_sha256": np.array(digest(frame[KEYS + cols])),
        "chemicals": np.array(frame.chemical.tolist()),
        "dose_uM": frame.dose_uM.to_numpy(),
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
    path = HERE / "weights" / f"{fold}-{setting}-{seed}.npz"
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
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product
    from multiprocessing import get_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--fold", type=int, choices=range(4))
    parser.add_argument("--setting", choices=("primary", "challenger"))
    parser.add_argument("--seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_bytes())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    print(
        f"Verified ParticleGAN {spec['release']} and ALZ {spec['recipe']}", flush=True
    )
    jobs = product(
        range(4) if opts.fold is None else [opts.fold],
        [opts.setting] if opts.setting else spec["variants"],
        [opts.seed] if opts.seed else spec["seeds"],
    )
    with ProcessPoolExecutor(
        max_workers=opts.jobs, mp_context=get_context("spawn")
    ) as pool:
        futures = [pool.submit(fit, *job, opts.write) for job in jobs]
        for future in futures:
            future.result()
