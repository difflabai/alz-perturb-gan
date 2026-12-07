"""Fit nonstatin reporter potencies with training-only screen bins and scaling."""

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

N_GROUPS = 2


def run(fold, variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    panel = np.genfromtxt(
        ROOT / "development.csv",
        delimiter=",",
        names=True,
        usecols=("z_a", "ec50", "id", "fold"),
    )
    train = panel[panel["fold"] != fold]
    cutoff = np.median(train["z_a"])
    labels = (train["z_a"] > cutoff).astype(int)
    assert np.all(np.bincount(labels, minlength=N_GROUPS) >= 2)
    change = np.log10(train["ec50"])
    mean, sd = change.mean(), change.std()
    x = ((change - mean) / sd)[:, None]
    args = spec["variants"][variant].copy()
    lr = args.pop("lr")
    settings = TrainingSettings(**spec["settings"], **args)
    saved = {
        "mean": mean,
        "cutoff": cutoff,
        "sd": sd,
        "training_markers": train["id"].astype(int),
        "train_sha256": np.array(hashlib.sha256(train.tobytes()).hexdigest()),
    }
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            N_GROUPS,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=settings,
        )

        def capture(step):
            if step not in (750, 1500, spec["updates"]):
                return
            (noise,) = [
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            ]
            previous = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                draws = np.stack(
                    [
                        model.sample(i, 4096, seed=8003 + seed)[:, 0]
                        for i in range(N_GROUPS)
                    ]
                )
            finally:
                noise.sigma = previous
            assert np.isfinite(draws).all()
            saved[f"quantiles_{step}"] = np.quantile(
                draws, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1
            )
            log_potency = draws.astype(float) * sd + mean
            saved[f"mean_{step}"] = log_potency.mean(axis=1)
            saved[f"median_{step}"] = np.median(log_potency, axis=1)
            saved[f"submicromolar_{step}"] = (log_potency <= 0).mean(axis=1)
            if step == spec["updates"]:
                saved["draws"] = draws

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
    path = ROOT / "weights" / f"fold{fold}-{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **saved)
    else:
        with np.load(path) as stored:
            assert set(saved) == set(stored.files)
            for key, value in saved.items():
                np.testing.assert_array_equal(value, stored[key])
    print(fold, variant, seed, "verified" if not write else "saved", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", type=int, choices=[-1, 0, 1, 2])
    p.add_argument("variant", choices=("primary", "challenger"))
    p.add_argument("seed", type=int, choices=(22, 251))
    p.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
