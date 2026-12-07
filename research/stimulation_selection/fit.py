"""Fit or exactly replay a whole-person fold using the shared ALZ trainer."""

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


def measurements():
    return np.genfromtxt(
        ROOT / "pairs.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
    )


def features(rows):
    return (rows["UT1"] + rows["UUT1"]) / 2


def outcome(rows):
    return (rows["MMSE3"] - rows["MMSEB1"]) - (rows["MMSES3"] - rows["MMSES1"])


def train(variant, seed, fold, write):
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("ALZ formulation or installed ParticleGAN release differs")
    check_pypi(spec)
    rows = measurements()
    source = rows[(rows["id"] - 1) % 4 != fold]
    y = outcome(source)
    center, scale = y.mean(), y.std()
    labels = (features(source) > 988.15).astype(int)
    if scale <= 0 or min(np.bincount(labels, minlength=2)) < 2:
        raise ValueError("Insufficient source support")
    archive = {
        "train_ids": source["id"],
        "center": center,
        "scale": scale,
        "test_ids": rows[(rows["id"] - 1) % 4 == fold]["id"],
    }
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    torch.set_num_threads(1)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            learning_rate=lr,
            recipe_name=spec["recipe"],
            settings=TrainingSettings(**spec["settings"], **config),
        )

        def capture(step):
            if step not in (750, 1500, spec["updates"]):
                return
            (noise,) = [
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            ]
            sigma = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                draws = np.stack(
                    [model.sample(i, 4096, seed=8003 + seed) for i in (0, 1)]
                )
            finally:
                noise.sigma = sigma
            if not np.isfinite(draws).all():
                raise ValueError("Nonfinite readout")
            archive[f"means_{step}"] = (
                draws.mean(axis=(1, 2), dtype=np.float64) * scale + center
            )
            if step == spec["updates"]:
                archive["draws"] = draws

        model.fit(
            ((y - center) / scale)[:, None],
            labels,
            spec["updates"],
            min_condition_rows=2,
            after_step=capture,
        )
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete fit")
        for name, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for k, v in module.state_dict().items():
                archive[f"{name}.{k}"] = (
                    v.detach().cpu().numpy()
                    if torch.is_tensor(v)
                    else np.asarray(json.dumps(v, sort_keys=True))
                )
    target = ROOT / "weights" / f"{variant}-{seed}-fold{fold}.npz"
    if write:
        target.parent.mkdir(exist_ok=True)
        np.savez_compressed(target, **archive)
    else:
        with np.load(target, allow_pickle=False) as saved:
            if set(saved) != set(archive) or any(
                not np.array_equal(saved[k], v) for k, v in archive.items()
            ):
                raise ValueError(f"Refit differs at {target.name}")
    print(target.name, "saved" if write else "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["primary", "challenger"])
    parser.add_argument("seed", type=int, choices=[22, 251])
    parser.add_argument("fold", type=int, choices=range(4))
    parser.add_argument("--write", action="store_true")
    train(**vars(parser.parse_args()))
