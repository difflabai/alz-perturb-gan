"""Fit or replay a conditional binary outcome model from a randomized trial's counts."""

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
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


def forecast(model, n_conditions, seed, *, observe_draws=None):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    original = noise.sigma
    if original != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("Unexpected training jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        draws = [model.sample(i, 4096, seed=8003 + seed) for i in range(n_conditions)]
    finally:
        noise.sigma = original
    if not all(np.isfinite(d).all() for d in draws):
        raise ValueError("Nonfinite generated outcome")
    fractions = [float((d > 0).mean()) for d in draws]
    if observe_draws is not None:
        observe_draws(draws)
    return fractions


def run(
    variant,
    seed,
    replay,
    *,
    source=None,
    folder=None,
    observe_replay_draws=None,
    on_replay=None,
):
    if version("particlegan") != FORMULATION["release"]:
        raise RuntimeError("ParticleGAN differs from the shared release")
    torch.set_num_threads(1)
    source = ROOT / "development.csv" if source is None else source
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    totals = np.array([int(row["total"]) for row in rows])
    events = np.array([int(row["events"]) for row in rows])
    keys = [(row["subgroup"], row["arm"]) for row in rows]
    if (
        len(set(keys)) != len(keys)
        or (events < 0).any()
        or (events > totals).any()
        or (totals < 2).any()
    ):
        raise ValueError("Invalid source counts or duplicate condition")
    config = FORMULATION["variants"][variant].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **config)
    folder = ROOT / "fits" if folder is None else folder
    stem = folder / f"{variant}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(keys),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        context = {
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "formulation_sha256": hashlib.sha256(
                (ROOT.parent / "patient_outcomes" / "formulation.json").read_bytes()
            ).hexdigest(),
            "variant": variant,
            "seed": seed,
            "conditions": [list(k) for k in keys],
            "release": version("particlegan"),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "initial_rates": rates(model),
        }
        if replay:
            metadata = json.loads(stem.with_suffix(".json").read_text())
            if (
                metadata["context"] != context
                or metadata["updates"] != FORMULATION["updates"]
            ):
                raise ValueError("Saved model differs from the training specification")
            state = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            for name, module in modules.items():
                module.load_state_dict(state[name])
            predictions = forecast(
                model, len(keys), seed, observe_draws=observe_replay_draws
            )
            if predictions != metadata["forecast"]:
                raise ValueError("Forecast differs from the saved model")
            if on_replay is not None:
                on_replay(model)
        else:
            counts = np.column_stack((totals - events, events)).ravel()
            observed = np.repeat(np.tile([-1.0, 1.0], len(keys)), counts)[:, None]
            labels = np.repeat(np.arange(len(keys)), totals)
            curve = {}

            def measure(step):
                if step in (300, 1000, FORMULATION["updates"]):
                    result = forecast(model, len(keys), seed)
                    curve[step] = float(
                        np.abs(np.array(result) - events / totals).mean()
                    )

            model.fit(
                observed,
                labels,
                FORMULATION["updates"],
                min_condition_rows=2,
                after_step=measure,
            )
            predictions = forecast(model, len(keys), seed)
            if model.trainer.completed_steps != FORMULATION["updates"]:
                raise ValueError("Incomplete fit")
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(
                {k: m.state_dict() for k, m in modules.items()}, stem.with_suffix(".pt")
            )
            metadata = {
                "context": context,
                "updates": model.trainer.completed_steps,
                "final_rates": rates(model),
                "training_probability_mae": curve,
                "forecast": predictions,
            }
            stem.with_suffix(".json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n"
            )
    return dict(zip(keys, predictions, strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    run(args.variant, args.seed, args.mode == "replay")
