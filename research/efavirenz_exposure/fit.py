"""Fit paired log concentrations with training-fold centering and scaling."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from study import panel_rows, training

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


def fit(panel, fold, variant, seed, write):
    ids, values = training(panel_rows(panel), fold)
    labels = np.zeros(len(ids), dtype=int)
    source = json.dumps([ids, values.tolist()]).encode()
    spec = json.loads(SPEC_FILE.read_bytes())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Install the exact ALZ reference release and formulation")
    check_pypi(spec)
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    center = values.mean(axis=0)
    scale = np.maximum(values.std(axis=0), 0.1)
    stage = (values - center) / scale
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            2,
            1,
            seed,
            learning_rate=lr,
            recipe_name=spec["recipe"],
            settings=TrainingSettings(**spec["settings"], **config),
        )
        model.fit(stage, labels, spec["updates"], min_condition_rows=2)
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete training")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        if noise.sigma != config["prior_sigma"]:
            raise ValueError("Training sigma changed")
        noise.sigma = spec["draw_jitter"]
        try:
            draws = model.sample(0, 4096, seed=8003 + seed) * scale + center
        finally:
            noise.sigma = config["prior_sigma"]
        if draws.shape != (4096, 2) or not np.isfinite(draws).all():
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
    name = f"{panel}-{fold}-{variant}-{seed}"
    path = ROOT / "weights" / f"{name}.npz"
    result = {
        "panel": panel,
        "fold": fold,
        "variant": variant,
        "seed": seed,
        "training_rows": ids,
        "training_sha256": hashlib.sha256(source).hexdigest(),
        "formulation_sha256": ALZ_SPEC_SHA256,
        "release": spec["release"],
        "updates": spec["updates"],
        "draw_count": len(draws),
        "training_center": center.tolist(),
        "training_scale": scale.tolist(),
    }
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
    parser.add_argument("panel", choices=["c", "d"])
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("variant", choices=["primary", "challenger"])
    parser.add_argument("seed", choices=[22, 251], type=int)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(**vars(args))
