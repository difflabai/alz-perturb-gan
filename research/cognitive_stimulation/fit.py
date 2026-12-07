"""Fit ALZ Unified v17 on numerical quadrature of the group trial's published moments."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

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


def nodes(means, sds):
    quantiles = np.array([NormalDist().inv_cdf((i + 0.5) / 128) for i in range(128)])
    z = (quantiles - quantiles.mean()) / quantiles.std(ddof=1)
    return np.asarray(means)[:, None] + np.asarray(sds)[:, None] * z


def fit(outcome, design, variant, seed, write):
    source = (ROOT / "source.json").read_bytes()
    item = json.loads(source)["outcomes"][outcome]
    spec = json.loads(SPEC_FILE.read_bytes())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Install the exact ALZ reference release and formulation")
    check_pypi(spec)
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    rows = nodes(item["change_mean"], item["change_sd"])
    arms = {"conditional": [0, 1], "usual": [0], "group": [1]}[design]
    stage = (rows[arms] / item["scale"]).reshape(-1, 1)
    labels = np.repeat(np.arange(len(arms)), rows.shape[1])
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(arms),
            seed,
            learning_rate=lr,
            recipe_name=spec["recipe"],
            settings=TrainingSettings(**spec["settings"], **config),
        )
        model.fit(stage, labels, spec["updates"])
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete training")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        if noise.sigma != config["prior_sigma"]:
            raise ValueError("Training sigma changed")
        noise.sigma = spec["draw_jitter"]
        try:
            draws = (
                np.stack(
                    [
                        model.sample(i, 4096, seed=8003 + seed).ravel()
                        for i in range(len(arms))
                    ]
                )
                * item["scale"]
            )
        finally:
            noise.sigma = config["prior_sigma"]
        if draws.shape != (len(arms), 4096) or not np.isfinite(draws).all():
            raise ValueError("Invalid draws")
        arrays = {"draws": draws}
        for prefix, module in (
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ):
            for key, value in module.state_dict().items():
                arrays[f"{prefix}.{key}"] = (
                    value.detach().cpu().numpy()
                    if torch.is_tensor(value)
                    else np.asarray(json.dumps(value, sort_keys=True))
                )
    name = f"{outcome}-{design}-{variant}-{seed}"
    path = ROOT / "weights" / f"{name}.npz"
    result = {
        "outcome": outcome,
        "design": design,
        "arms": arms,
        "variant": variant,
        "seed": seed,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "formulation_sha256": ALZ_SPEC_SHA256,
        "release": spec["release"],
        "updates": spec["updates"],
        "draws_per_arm": draws.shape[1],
        "mean": draws.mean(axis=1).tolist(),
        "sd": draws.std(axis=1, ddof=1).tolist(),
    }
    if outcome == "adas":
        result["at_least_zero"] = (draws >= 0).mean(axis=1).tolist()
        result["at_least_four"] = (draws >= 4).mean(axis=1).tolist()
    expected = json.dumps(result, indent=2, allow_nan=False) + "\n"
    record = ROOT / "fits" / f"{name}.json"
    if write:
        path.parent.mkdir(exist_ok=True)
        record.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **arrays)
        record.write_text(expected)
    else:
        with np.load(path, allow_pickle=False) as saved:
            if (
                set(saved.files) != set(arrays)
                or any(not np.array_equal(saved[k], v) for k, v in arrays.items())
                or record.read_text() != expected
            ):
                raise ValueError(f"Replay differs at {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcome", choices=["adas", "qol"])
    parser.add_argument("design", choices=["conditional", "usual", "group"])
    parser.add_argument("variant", choices=["primary", "challenger"])
    parser.add_argument("seed", choices=[22, 251], type=int)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(**vars(args))
