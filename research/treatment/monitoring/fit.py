"""Train on the current release or verify a signed participant forecast archive."""

import argparse
import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from particlegan.priors import NormalNoiseManipulator

from participants import HERE, cache, digest, studies

HARNESS = "1e531bdc62a6403d91597da1e9edc0fb6d41fdcc81fcf2f421927f5561544789"
sys.path.insert(0, str(HERE.parent))
from current_v17.v17 import SPEC_HASH, VERSION, configuration

sys.path.pop(0)
STEPS = (300, 1000, 3000)
ARCHIVE_RELEASE = "0.18.0"
RATES = {"generator": 0.014, "critic": 0.021, "particles": 0.0406}
ARCHIVE = {
    22: "373e4f4b63c6e1b3ff1946e0c96897e35cc81df37c20b623f5aeda70b643fc8f",
    251: "7d4721431804146b5c7e5f6be6ef6c0f69c9e84f9a9bc63ba29fec6a5f528b36",
}
ROOT = HERE.parents[2]
if (
    sha256((ROOT / "paper_watch/alztest/harness.py").read_bytes()).hexdigest()
    != HARNESS
):
    raise RuntimeError("ALZ harness changed")
sys.path.insert(0, str(ROOT))
from paper_watch.alztest.harness import (
    ConditionalPGAN,
    TrainingSettings,
    seeded_cpu_rng,
)

sys.path.pop(0)


def config():
    settings = configuration(HERE.parent)
    if settings["release"] != VERSION:
        raise RuntimeError("Require ParticleGAN " + VERSION)
    for k in ["AD", "LUNG", "BONE"]:
        if configuration(Path(os.environ[k]) / "research/treatment") != settings:
            raise ValueError("Formulations differ")
    return settings


def smooth(x, y, query):
    logs = -np.square(query[:, None, :] - x[None, :, :]).sum(axis=2) / (2 * 0.6**2)
    w = np.exp(logs - logs.max(axis=1, keepdims=True))
    return (w @ y) / w.sum(axis=1)


def generate(model, seed, cfg):
    (noise,) = [
        s for s in model.prior.modules() if isinstance(s, NormalNoiseManipulator)
    ]
    before = noise.sigma
    if before != cfg["variants"]["primary"]["prior_sigma"]:
        raise ValueError("Incorrect input jitter")
    try:
        noise.sigma = cfg["draw_jitter"]
        return model.sample(0, 4096, seed=8003 + seed)
    finally:
        noise.sigma = before


def validate_rates(model):
    trainer = model.trainer
    for name, module, opt in [
        ("generator", model.G, trainer.opt_g),
        ("critic", model.D, trainer.opt_d),
        ("particles", model.prior, trainer.opt_g),
    ]:
        params = {id(p) for p in module.parameters() if p.requires_grad}
        values = {
            g["lr"]
            for g in opt.param_groups
            if any(id(p) in params for p in g["params"])
        }
        if len(values) != 1 or not np.isclose(values.pop(), RATES[name], rtol=1e-9):
            raise ValueError("Unexpected optimizer rate for " + name)


def checkpoint(model, folder, step, identity, train):
    # Save replay tensors only. No pickled objects or optimizer state.
    path = folder / f"{step}.npz"
    modules = {"G": model.G, "D": model.D, "prior": model.prior}
    if train:
        weights = {
            f"{name}.{k}": (
                np.asarray(json.dumps(v, sort_keys=True, allow_nan=False))
                if isinstance(v, dict)
                else v.detach().cpu().numpy()
            )
            for name, mod in modules.items()
            for k, v in mod.state_dict().items()
        }
        if any(x.dtype.hasobject for x in weights.values()):
            raise TypeError("Unsafe checkpoint")
        np.savez_compressed(path, signature=np.array(identity), **weights)
    else:
        with np.load(path, allow_pickle=False) as saved:
            if saved["signature"].item() != identity:
                raise ValueError("Input or settings changed")
            for name, mod in modules.items():
                mod.load_state_dict(
                    {
                        k: (
                            json.loads(saved[f"{name}.{k}"].item())
                            if isinstance(v, dict)
                            else torch.from_numpy(saved[f"{name}.{k}"])
                        )
                        for k, v in mod.state_dict().items()
                    },
                    strict=True,
                )


def training_release(folder, train):
    # Verify a fitted state against its original release and exact inputs. New training
    # always uses the pin from current_v17. Do not relabel historical receipts.
    if train:
        return VERSION
    lines = json.loads((folder / "forecasts.json").read_text())
    versions = {row["release"] for row in lines}
    if len(versions) != 1 or not versions <= {VERSION, ARCHIVE_RELEASE, "0.18.1"}:
        raise ValueError("Unsupported training release")
    return versions.pop()


def fit(data, fold, size, variant, seed, train=False):
    cfg = config()
    split = data.inputs(fold, size)
    joint, q = split.joint()
    tag = f"{data.disease}-{fold}-{size}-{variant}-{seed}"
    folder = cache() / tag
    if train:
        if (folder / "forecasts.json").exists() and training_release(
            folder, False
        ) != VERSION:
            raise ValueError("Use a new REVIEW directory for the current release")
        folder.mkdir(exist_ok=True, mode=0o700)
    opts = cfg["variants"][variant].copy()
    lr = opts.pop("lr")
    settings = TrainingSettings(**cfg["settings"], **opts)
    info = {
        "study": data.disease,
        "fold": fold,
        "size": size,
        "variant": variant,
        "seed": seed,
        "train": len(joint),
        "test": len(q),
        "recipe": cfg["recipe"],
        "release": training_release(folder, train),
        "training_hash": digest(joint),
    }
    signature = sha256(
        (
            json.dumps(info, sort_keys=True)
            + split.training_keys
            + digest(q)
            + SPEC_HASH
            + HARNESS
        ).encode()
    ).hexdigest()
    out = {}
    rows = []
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            joint.shape[1],
            1,
            seed,
            recipe_name=cfg["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        validate_rates(model)

        def measure(step):
            if step not in STEPS:
                return
            checkpoint(model, folder, step, signature + f":{step}", train)
            raw = generate(model, seed, cfg)
            if raw.shape != (4096, joint.shape[1]) or not np.isfinite(raw).all():
                raise ValueError("Invalid draws")
            p = smooth(raw[:, :-1], raw[:, -1], q) * split.y.std() + split.y.mean()
            if not np.isfinite(p).all():
                raise ValueError("Invalid forecast")
            old = (
                data.disease == "alz"
                and fold == "1"
                and size == "full"
                and step == 3000
            )
            pred_hash = digest(np.round(p, 10))
            out[step] = p
            rows.append(
                {
                    **info,
                    "step": step,
                    "draw_hash": digest(raw),
                    "forecast_hash": pred_hash,
                    "match_0_16_2": int(pred_hash == ARCHIVE[seed]) if old else "",
                    "mean_distance": float(np.linalg.norm(raw.mean(0) - joint.mean(0))),
                    "fraction_outside": np.mean((p < 0) | (p > 1)),
                }
            )

        if train:
            model.fit(
                joint,
                np.zeros(len(joint), int),
                cfg["updates"],
                min_condition_rows=2,
                after_step=measure,
            )
            if model.trainer.completed_steps != cfg["updates"]:
                raise ValueError("Incomplete fit")
            validate_rates(model)
        else:
            for step in STEPS:
                measure(step)
    if tuple(out) != STEPS:
        raise ValueError("Missing checkpoint")
    check = folder / "forecasts.json"
    if train:
        check.write_text(json.dumps(rows, allow_nan=False) + "\n")
    elif json.loads(check.read_text()) != rows:
        raise ValueError("Checkpoint does not reproduce forecasts for " + tag)
    return out, rows


def tasks(d):
    cfg = config()
    for size in ("full", "half"):
        for disease, data in d.items():
            for fold in sorted(set(data.fold), reverse=True):
                for variant in cfg["variants"] if size == "full" else ("primary",):
                    for seed in cfg["seeds"]:
                        yield disease, fold, size, variant, seed


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    os.umask(0o077)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--train", action="store_true")
    args.add_argument("--workers", type=int, default=1)
    args.add_argument("--index", type=int, default=0)
    args.add_argument("--resume", action="store_true")
    args.add_argument("--one", action="store_true")
    a = args.parse_args()
    if not 0 <= a.index < a.workers:
        args.error("worker out of range")
    setup()
    data = studies()
    for i, t in enumerate(tasks(data)):
        if i % a.workers != a.index:
            continue
        name, fold, size, variant, seed = t
        complete = cache() / f"{name}-{fold}-{size}-{variant}-{seed}" / "forecasts.json"
        train = a.train and not (a.resume and complete.exists())
        print("Fit" if train else "Replay", i, *t, flush=True)
        _, receipt = fit(data[name], fold, size, variant, seed, train)
        print(
            "Verified", i, receipt[-1]["step"], receipt[-1]["match_0_16_2"], flush=True
        )
        if a.one:
            break
