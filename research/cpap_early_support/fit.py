"""Fit two ALZ settings on published class-conditional probabilities of CPAP underuse."""

import argparse
import hashlib
import json
import os
import sys
from importlib.metadata import version

import numpy as np
import torch
from source import CLASSES, ROOT, read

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


def run(variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    # A 100-unit discrete probability grid implements the published percent mass.
    # Classes come from posterior draws. These units are not participant counts.
    rates = np.array([int(r["month3"]) for r in read("development.csv")])
    labels = np.repeat(np.arange(len(CLASSES)), 100)
    x = np.concatenate([np.repeat([-1.0, 1.0], [100 - p, p]) for p in rates])[:, None]
    args = spec["variants"][variant].copy()
    lr = args.pop("lr")
    settings = TrainingSettings(**spec["settings"], **args)
    saved = {
        "rates": rates,
        "classes": np.array(CLASSES),
        "training_sha256": np.array(
            hashlib.sha256((ROOT / "development.csv").read_bytes()).hexdigest()
        ),
    }
    affinity = os.sched_getaffinity(0)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(CLASSES),
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        os.sched_setaffinity(0, affinity)

        def capture(step):
            if step not in (750, 1500, spec["updates"]):
                return
            (noise,) = [
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            ]
            old = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                for repeat in (0, 1):
                    draws = np.stack(
                        [
                            model.sample(i, 4096, seed=8003 + seed + repeat * 10000)[
                                :, 0
                            ]
                            for i in range(len(CLASSES))
                        ]
                    )
                    assert np.isfinite(draws).all()
                    saved[f"risk_{step}_{repeat}"] = (draws > 0).mean(axis=1)
                    saved[f"soft_{step}_{repeat}"] = np.clip(
                        (draws + 1) / 2, 0, 1
                    ).mean(axis=1)
                    if step == spec["updates"] and repeat == 0:
                        saved["draws"] = draws
            finally:
                noise.sigma = old

        model.fit(x, labels, spec["updates"], min_condition_rows=2, after_step=capture)
        assert model.trainer.completed_steps == spec["updates"]
        for name, net in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for k, v in net.state_dict().items():
                saved[f"{name}.{k}"] = (
                    v.detach().cpu().numpy().copy()
                    if torch.is_tensor(v)
                    else np.array(json.dumps(v, sort_keys=True))
                )
    path = ROOT / "weights" / f"{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **saved)
    else:
        with np.load(path) as stored:
            assert set(stored.files) == set(saved)
            for k, v in saved.items():
                np.testing.assert_array_equal(stored[k], v)
    print(path.name, "saved" if write else "verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("primary", "challenger"))
    p.add_argument("seed", type=int, choices=(22, 251))
    p.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
