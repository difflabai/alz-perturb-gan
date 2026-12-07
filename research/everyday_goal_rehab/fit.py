"""Fit identical ALZ settings to the two orders of goal recorded by one study."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import torch
from source import LEVELS, ROOT, STUDIES, record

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


def fit_study(study, variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Installed release or ALZ formulation changed")
    check_pypi(spec)
    raw = (ROOT / "sources" / f"{study}.json").read_bytes()
    data = json.loads(raw)
    counts = np.asarray(data["counts_by_goal"])
    if (
        data["study"] != study
        or data["levels"] != LEVELS
        or counts.shape != (2, 5)
        or np.any(counts < 0)
        or np.any(counts.sum(axis=1) < 2)
    ):
        raise ValueError("Invalid training histograms")
    values = np.asarray(LEVELS) / 50 - 1
    obs = np.repeat(np.tile(values, 2), counts.ravel())[:, None]
    labels = np.repeat(np.arange(2), counts.sum(axis=1))
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **config),
        )
        model.fit(obs, labels, spec["updates"], min_condition_rows=2)
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete training")
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        if noise.sigma != config["prior_sigma"]:
            raise ValueError("Unexpected training jitter")
        noise.sigma = spec["draw_jitter"]
        try:
            draws = np.array(
                [model.sample(i, 4096, seed=8003 + seed).ravel() for i in range(2)]
            )
        finally:
            noise.sigma = config["prior_sigma"]
        if draws.shape != (2, 4096) or not np.isfinite(draws).all():
            raise ValueError("Invalid samples")
        histograms = [
            np.bincount(
                np.digitize(row, (values[:-1] + values[1:]) / 2), minlength=5
            ).tolist()
            for row in draws
        ]
        weights = {}
        for part, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for name, tensor in module.state_dict().items():
                weights[f"{part}.{name}"] = (
                    tensor.detach().cpu().numpy()
                    if torch.is_tensor(tensor)
                    else np.asarray(json.dumps(tensor, sort_keys=True))
                )
    key = f"{study}-{variant}-{seed}"
    path = ROOT / "weights" / f"{key}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **weights)
    else:
        with np.load(path, allow_pickle=False) as stored:
            if set(stored.files) != set(weights) or any(
                not np.array_equal(v, stored[k]) for k, v in weights.items()
            ):
                raise ValueError("Refitted network state differs")
    record(
        ROOT / "fits" / f"{key}.json",
        {
            "study": study,
            "variant": variant,
            "seed": seed,
            "release": spec["release"],
            "formulation_sha256": ALZ_SPEC_SHA256,
            "training_sha256": hashlib.sha256(raw).hexdigest(),
            "draws_per_goal": 4096,
            "draw_counts": histograms,
        },
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=STUDIES)
    p.add_argument("variant", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit_study(a.study, a.variant, a.seed, a.write)
