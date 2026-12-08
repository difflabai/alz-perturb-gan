"""Fit the ALZ formulation separately to the measured development conditions."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from source import HERE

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


def fit(block, arm, setting, seed, write):
    datafile = HERE / "Br1_markers.csv"
    data = pd.read_csv(datafile, dtype={"arm": str})
    source = data[(data.antibody == block) & (data.arm == arm)]
    assert len(source) >= 2
    mean, sd = data.fepsp.mean(), data.fepsp.std(ddof=0)
    x = ((source.fepsp.to_numpy() - mean) / sd).reshape(-1, 1)
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    spec = json.loads(SPEC_FILE.read_bytes())
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    cfg = spec["variants"][setting].copy()
    lr = cfg.pop("lr")
    out = {
        "mean": np.array(mean),
        "sd": np.array(sd),
        "input_sha256": np.array(hashlib.sha256(datafile.read_bytes()).hexdigest()),
        "antibody": np.array(block),
        "arm": np.array(arm),
    }
    affinity = os.sched_getaffinity(0)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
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
                    assert draws.shape == (4096, 1) and np.isfinite(draws).all()
                    out[f"draws_{step}"] = draws[:, 0].astype(np.float32)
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
    path = HERE / "weights" / f"{block}-{arm}-{setting}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **out)
    else:
        with np.load(path) as saved:
            assert set(saved.files) == set(out)
            for key, value in out.items():
                np.testing.assert_array_equal(value, saved[key])
    print(path.name, "saved" if write else "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("antibody")
    p.add_argument("arm")
    p.add_argument("setting", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit(a.antibody, a.arm, a.setting, a.seed, a.write)
