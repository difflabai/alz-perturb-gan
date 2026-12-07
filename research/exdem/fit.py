"""Fit arm-by-baseline ADL change distributions using development participants only."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import torch
from source import ARMS, ROOT, STRATA, archive

sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    TrainingSettings,
    check_pypi,
    readouts,
    seeded_cpu_rng,
)


def fit(variant, seed):
    spec_bytes = SPEC_FILE.read_bytes()
    spec = json.loads(spec_bytes)
    if (
        hashlib.sha256(spec_bytes).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("ALZ formulation or installed ParticleGAN release changed")
    check_pypi(spec)
    train_bytes = (ROOT / "development.json").read_bytes()
    cells = json.loads(train_bytes)
    names = [f"{a}/{s}" for a in ARMS for s in STRATA]
    values = []
    for name in names:
        hist = cells[name]["changes"]
        values.append(
            np.repeat(np.arange(-20, 21), [hist.get(str(i), 0) for i in range(-20, 21)])
        )
    sizes = [len(v) for v in values]
    if min(sizes) < 2:
        raise ValueError(
            "Not enough paired observations in one or more development cells"
        )
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(names),
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **config),
        )
        model.fit(
            (np.concatenate(values)[:, None] + 0.5) / 20.5,
            np.repeat(np.arange(len(names)), sizes),
            spec["updates"],
            min_condition_rows=2,
        )
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete fit")
        hard, _ = readouts(model, len(names), seed, spec)
    return {
        "release": spec["release"],
        "formulation_sha256": ALZ_SPEC_SHA256,
        "development_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "seed": seed,
        "variant": variant,
        "draws": 4096,
        "preserved_draws": dict(
            zip(names, (hard * 4096).astype(int).tolist(), strict=True)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["primary", "challenger"])
    parser.add_argument("seed", type=int, choices=[22, 251])
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    record = fit(args.variant, args.seed)
    archive(ROOT / "fits" / f"{args.variant}-{args.seed}.json", record, args.write)
