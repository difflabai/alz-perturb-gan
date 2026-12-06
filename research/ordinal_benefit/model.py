"""Fit the ALZ Unified v17 generator to one ordered outcome in one randomized arm."""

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

ARMS = ("active", "control")


def observed_rows(frame):
    if len(frame) != 2 or set(frame.arm) != set(ARMS):
        raise ValueError("Expected one row per arm")
    frame = frame.set_index("arm").loc[list(ARMS)]
    ns = frame.drop(columns="population")
    if (
        ns.to_numpy().dtype.kind not in "iu"
        or (ns < 0).any().any()
        or (ns.sum(axis=1) < 2).any()
        or frame.population.dtype.kind not in "iu"
        or (ns.sum(axis=1) > frame.population).any()
        or ns.shape[1] < 2
    ):
        raise ValueError(
            "Expected ordered, nonnegative category counts within the population"
        )
    return ns


def draw(net, seed, setting, levels):
    (noise,) = [v for v in net.prior.modules() if isinstance(v, NormalNoiseManipulator)]
    sigma = noise.sigma
    if sigma != FORMULATION["variants"][setting]["prior_sigma"]:
        raise ValueError("Unexpected training jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        raw = net.sample(0, 4096, seed=8003 + seed).ravel()
    finally:
        noise.sigma = sigma
    if raw.shape != (4096,) or not np.isfinite(raw).all():
        raise ValueError("Invalid ordinal draws")
    ranks = (np.clip(raw, -1, 1) + 1) * (levels - 1) / 2
    lower = np.floor(ranks).astype(int)
    frac = ranks - lower
    soft = np.bincount(lower, weights=1 - frac, minlength=levels)
    soft += np.bincount(
        np.minimum(lower + 1, levels - 1), weights=frac, minlength=levels
    )
    hard = np.floor(ranks + 0.5).astype(int)
    return {
        "soft": (soft / len(ranks)).tolist(),
        "hard": (np.bincount(hard, minlength=levels) / len(ranks)).tolist(),
        "outside": int(np.count_nonzero(abs(raw) > 1)),
    }, hard


def run(arm, setting, seed, replay=False):
    if version("particlegan") != FORMULATION["release"]:
        raise RuntimeError("Unexpected ParticleGAN release")
    torch.set_num_threads(1)
    source = ROOT / "source.csv"
    frame = observed_rows(pd.read_csv(source))
    ns = frame.loc[arm].to_numpy()
    levels = len(ns)
    observed = ns / ns.sum()
    data = np.repeat(np.linspace(-1, 1, levels), ns)[:, None]
    labels = np.zeros(len(data), dtype=int)
    config = FORMULATION["variants"][setting].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **config)
    stem = ROOT / "fits" / arm / f"{setting}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            1,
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
            "arm": arm,
            "categories": frame.columns.tolist(),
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
            stats, hard = draw(model, seed, setting, levels)
            if stats != receipt["forecast"]:
                raise ValueError("Forecast differs from training receipt")
            return stats, hard
        curve = {}

        def measure(step):
            if step in (300, 1000, FORMULATION["updates"]):
                pred, _ = draw(model, seed, setting, levels)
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
        stats, hard = draw(model, seed, setting, levels)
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
        return stats, hard


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=ARMS)
    cli.add_argument("setting", choices=FORMULATION["variants"])
    cli.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    run(args.arm, args.setting, args.seed, args.replay)
