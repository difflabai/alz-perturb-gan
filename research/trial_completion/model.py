"""Fit the ALZ Unified v17 generator to individual outcomes or group proportions."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import (
    FORMULATION,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    rates,
    seeded_cpu_rng,
)

ARMS = ("simpler", "reference")
CATEGORIES = ("completed", "adverse_exit", "other_exit")
SIZES = {"individual": 1, "group16": 16}


def counts(frame):
    if len(frame) != 2 or set(frame.arm) != set(ARMS):
        raise ValueError("Expected a row for each trial arm")
    rows = frame.set_index("arm").loc[list(ARMS)]
    x = rows[["total", "completed", "adverse_exit"]].to_numpy()
    if x.dtype.kind not in "iu" or (x < 0).any() or (x[:, 0] == 0).any():
        raise ValueError("Expected nonnegative integer counts and nonempty arms")
    total, completed, adverse = x.T
    other = total - completed - adverse
    if (other < 0).any():
        raise ValueError("Completed and adverse exits must be disjoint")
    return np.stack((completed, adverse, other), axis=1)


def training_rows(observed, size):
    rows = []
    labels = []
    for arm, ns in enumerate(observed):
        original = np.repeat(np.arange(3), ns)
        n = len(original)
        if n < size:
            raise ValueError("Group size exceeds observed arm")
        for repeat in range(4):
            rng = np.random.default_rng([2718, arm, repeat])
            onehot = np.eye(3, dtype=np.int64)[rng.permutation(original)]
            cyclic = np.concatenate((onehot, onehot[: size - 1]))
            cumulative = np.vstack(
                [np.zeros((1, 3), dtype=int), np.cumsum(cyclic, axis=0)]
            )
            windows = cumulative[size:] - cumulative[:-size]
            if not np.array_equal(windows.sum(axis=0), size * ns):
                raise ValueError("Unequal participant weight in window construction")
            rows.append(2 * windows / size - 1)
            labels.append(np.full(n, arm))
    return np.vstack(rows), np.concatenate(labels)


def simplex(values):
    # Subtract a shared offset from the active coordinates (Euclidean projection).
    ordered = np.sort(values, axis=-1)[..., ::-1]
    offsets = (np.cumsum(ordered, axis=-1) - 1) / np.arange(1, values.shape[-1] + 1)
    last = (ordered > offsets).sum(axis=-1, keepdims=True) - 1
    return np.maximum(values - np.take_along_axis(offsets, last, axis=-1), 0)


def draw(net, seed, setting):
    (noise,) = [v for v in net.prior.modules() if isinstance(v, NormalNoiseManipulator)]
    sigma = noise.sigma
    if sigma != FORMULATION["variants"][setting]["prior_sigma"]:
        raise ValueError("Unexpected training jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        raw = np.stack([net.sample(i, 4096, seed=8003 + seed) for i in range(2)])
    finally:
        noise.sigma = sigma
    if raw.shape != (2, 4096, 3) or not np.isfinite(raw).all():
        raise ValueError("Invalid generated proportions")
    fractions = (raw + 1) / 2
    projected = simplex(fractions)
    labels = projected.argmax(axis=2)
    return {
        "soft": projected.mean(axis=1).tolist(),
        "hard": np.stack(
            [(labels == i).mean(axis=1) for i in range(3)], axis=1
        ).tolist(),
        "outside": np.any((fractions < 0) | (fractions > 1), axis=2)
        .sum(axis=1)
        .tolist(),
        "mean_projection_l1": np.abs(projected - fractions)
        .sum(axis=2)
        .mean(axis=1)
        .tolist(),
        "paired_class_changes": int(np.count_nonzero(labels[0] != labels[1])),
        "mean_paired_soft_l1": float(
            np.abs(projected[0] - projected[1]).sum(axis=1).mean()
        ),
    }


def run(mode, setting, seed, replay=False):
    if version("particlegan") != FORMULATION["release"]:
        raise RuntimeError("Unexpected ParticleGAN release")
    torch.set_num_threads(1)
    source = ROOT / "source.csv"
    ns = counts(pd.read_csv(source))
    observed = ns / ns.sum(axis=1, keepdims=True)
    data, labels = training_rows(ns, SIZES[mode])
    config = FORMULATION["variants"][setting].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **config)
    stem = ROOT / "fits" / mode / f"{setting}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            3,
            2,
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        context = {
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "formulation_sha256": hashlib.sha256(
                (ROOT.parent / "patient_outcomes/formulation.json").read_bytes()
            ).hexdigest(),
            "input_sha256": hashlib.sha256(
                data.astype("<f8").tobytes() + labels.astype("<i8").tobytes()
            ).hexdigest(),
            "variant": setting,
            "seed": seed,
            "recipe": FORMULATION["recipe"],
            "release": version("particlegan"),
            "group_size": SIZES[mode],
            "categories": list(CATEGORIES),
            "arms": list(ARMS),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "initial_rates": rates(model),
        }
        if replay:
            receipt = json.loads(stem.with_suffix(".json").read_text())
            if (
                receipt["context"] != context
                or receipt["updates"] != FORMULATION["updates"]
                or receipt["final_rates"] != rates(model)
            ):
                raise ValueError(
                    "Source, representation or training specification changed"
                )
            saved = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            for name, module in modules.items():
                module.load_state_dict(saved[name])
            stats = draw(model, seed, setting)
            if stats != receipt["forecast"]:
                raise ValueError("Forecast differs from training receipt")
            return stats
        curve = {}

        def measure(step):
            if step in (300, 1000, FORMULATION["updates"]):
                pred = draw(model, seed, setting)
                curve[step] = {
                    name: float(np.abs(np.array(pred[name]) - observed).mean())
                    for name in ["soft", "hard"]
                }

        model.fit(
            data,
            labels,
            FORMULATION["updates"],
            min_condition_rows=2,
            after_step=measure,
        )
        if model.trainer.completed_steps != FORMULATION["updates"]:
            raise ValueError("Incomplete fit")
        stats = draw(model, seed, setting)
        stem.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {key: module.state_dict() for key, module in modules.items()},
            stem.with_suffix(".pt"),
        )
        stem.with_suffix(".json").write_text(
            json.dumps(
                {
                    "context": context,
                    "updates": model.trainer.completed_steps,
                    "final_rates": rates(model),
                    "learning_curve": curve,
                    "forecast": stats,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
        return stats


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=SIZES)
    cli.add_argument("setting", choices=FORMULATION["variants"])
    cli.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    run(args.mode, args.setting, args.seed, args.replay)
