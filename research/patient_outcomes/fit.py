"""Fit or replay one frozen ALZ Unified v17 model using development trials only."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from particlegan.priors import NormalNoiseManipulator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_watch.alztest.harness import (
    ConditionalPGAN,
    TrainingSettings,
    seeded_cpu_rng,
)

ROOT = Path(__file__).resolve().parent
FORMULATION = json.loads((ROOT / "formulation.json").read_text())
RATES = {"generator": 0.014, "critic": 0.021, "particles": 0.0406}


def rates(model):
    result = {}
    for name, module, optimizer in [
        ("generator", model.G, model.trainer.opt_g),
        ("critic", model.D, model.trainer.opt_d),
        ("particles", model.prior, model.trainer.opt_g),
    ]:
        params = {id(p) for p in module.parameters() if p.requires_grad}
        found = {
            g["lr"]
            for g in optimizer.param_groups
            if any(id(p) in params for p in g["params"])
        }
        if len(found) != 1 or not np.isclose(next(iter(found)), RATES[name], rtol=1e-9):
            raise ValueError(f"unexpected optimizer rate for {name}: {found}")
        result[name] = found.pop()
    return result


def forecasts(model, classes, center, scale, seed, observe_draws=None):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    training_jitter = noise.sigma
    if training_jitter != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("unexpected training jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        draws = {
            name: (model.sample(k, 512, seed=8003 + seed).ravel() * scale + center)
            for k, name in enumerate(classes)
        }
    finally:
        noise.sigma = training_jitter
    if not all(np.isfinite(v).all() for v in draws.values()):
        raise ValueError("non-finite forecast")
    if observe_draws is not None:
        observe_draws(draws)
    return {k: float(np.median(v)) for k, v in draws.items()}


def run(
    variant,
    seed,
    replay,
    study_dir=ROOT,
    *,
    fit_directory=None,
    observe_replay_draws=None,
):
    if version("particlegan") != FORMULATION["release"]:
        raise RuntimeError("requires pinned ParticleGAN 0.16.2")
    torch.set_num_threads(1)
    training_file = study_dir / "development.csv"
    data = pd.read_csv(training_file)
    grouped = data.groupby(["study", "condition"], as_index=False).effect.mean()
    studies = grouped.groupby("study").effect.mean()
    center, scale = float(studies.median()), float(studies.std(ddof=0))
    counts = grouped.groupby("condition").size()
    classes = sorted(counts[counts >= 2].index)
    grouped = grouped[grouped.condition.isin(classes)]
    inputs = ((grouped.effect.to_numpy() - center) / scale).reshape(-1, 1)
    labels = np.array([classes.index(c) for c in grouped.condition])
    config = FORMULATION["variants"][variant].copy()
    learning_rate = config.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **config)
    directory = study_dir / "fits" if fit_directory is None else fit_directory
    directory.mkdir(exist_ok=True, parents=True)
    stem = directory / f"{variant}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(classes),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=learning_rate,
            settings=settings,
        )
        metadata = {
            "recipe": FORMULATION["recipe"],
            "release": version("particlegan"),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "seed": seed,
            "epsilon": settings.rhbi_eps,
            "rho": settings.rhbi_rho,
            "center": center,
            "scale": scale,
            "conditions": classes,
            "fit_studies_by_condition": counts.to_dict(),
            "development_sha256": hashlib.sha256(
                training_file.read_bytes()
            ).hexdigest(),
            "initial_rates": rates(model),
            "training_curve": {},
        }
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        if replay:
            state = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            for name, module in modules.items():
                module.load_state_dict(state[name])
            prior_run = json.loads(stem.with_suffix(".json").read_text())
            for key in (
                "recipe",
                "release",
                "seed",
                "epsilon",
                "rho",
                "center",
                "scale",
                "conditions",
                "development_sha256",
                "initial_rates",
            ):
                if prior_run[key] != metadata[key]:
                    raise ValueError(f"checkpoint metadata differs for {key}")
            if (
                forecasts(model, classes, center, scale, seed, observe_replay_draws)
                != prior_run["forecast"]
            ):
                raise ValueError("checkpoint forecasts changed")
            return

        def record(step):
            if step in (300, 1000, 3000):
                predictions = forecasts(model, classes, center, scale, seed)
                errors = (grouped.condition.map(predictions) - grouped.effect).abs()
                metadata["training_curve"][step] = float(
                    errors.groupby(grouped.study).mean().mean()
                )

        model.fit(
            inputs,
            labels,
            FORMULATION["updates"],
            min_condition_rows=2,
            after_step=record,
        )
        metadata["updates"] = model.trainer.completed_steps
        if metadata["updates"] != FORMULATION["updates"]:
            raise ValueError("incomplete training run")
        metadata["final_rates"] = rates(model)
        metadata["forecast"] = forecasts(model, classes, center, scale, seed)
        torch.save(
            {name: module.state_dict() for name, module in modules.items()},
            stem.with_suffix(".pt"),
        )
        stem.with_suffix(".json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.variant, args.seed, args.replay)
