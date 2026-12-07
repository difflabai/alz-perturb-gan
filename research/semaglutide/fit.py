"""Fit EVOKE stage progression time on a quantile grid, conditional on treatment."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    check_pypi,
    seeded_cpu_rng,
)


def fit(variant, seed, write):
    spec = json.loads(SPEC_FILE.read_bytes())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Reference ALZ settings or installed release differ")
    check_pypi(spec)
    risks = json.loads((ROOT / "evoke.json").read_text())["risk"]
    quantiles = (np.arange(10000) + 0.5) / 10000
    states = np.linspace(-1.0, 1.0, 6)
    groups = [
        states[np.searchsorted(risks[arm], quantiles)]
        for arm in ("semaglutide", "placebo")
    ]
    values = np.concatenate(groups)[:, None]
    labels = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(groups),
            seed,
            learning_rate=lr,
            recipe_name=spec["recipe"],
            settings=TrainingSettings(**spec["settings"], **config),
        )
        model.fit(values, labels, spec["updates"], min_condition_rows=2)
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete fit")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        if noise.sigma != config["prior_sigma"]:
            raise ValueError("Training jitter differs")
        noise.sigma = spec["draw_jitter"]
        try:
            draws = np.stack(
                [model.sample(i, 4096, seed=8003 + seed) for i in range(len(groups))]
            )
        finally:
            noise.sigma = config["prior_sigma"]
        if draws.shape != (2, 4096, 1) or not np.isfinite(draws).all():
            raise ValueError("Invalid draws")
        arrays = {
            "draws": draws,
            "training_input_sha256": np.array(
                hashlib.sha256((ROOT / "evoke.json").read_bytes()).hexdigest()
            ),
        }
        for part, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for key, v in module.state_dict().items():
                arrays[f"{part}.{key}"] = (
                    v.detach().cpu().numpy()
                    if torch.is_tensor(v)
                    else np.asarray(json.dumps(v, sort_keys=True))
                )
    path = ROOT / "weights" / f"{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **arrays)
    else:
        with np.load(path, allow_pickle=False) as file:
            if set(file.files) != set(arrays) or any(
                not np.array_equal(file[k], v) for k, v in arrays.items()
            ):
                raise ValueError("Retrained state differs")
    print(variant, seed, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["primary", "challenger"])
    parser.add_argument("seed", type=int, choices=[22, 251])
    parser.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    fit(**vars(parser.parse_args()))
