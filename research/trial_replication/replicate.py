"""Fit or replay cross-program priors and forecast independent trial replication."""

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
original_path = sys.path.copy()
sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import (
    ConditionalPGAN,
    FORMULATION,
    NormalNoiseManipulator,
    TrainingSettings,
    rates,
    seeded_cpu_rng,
)

sys.path[:] = original_path


def update(distribution, observed, se):
    log_weight = -0.5 * ((distribution - observed) / se) ** 2
    weights = np.exp(log_weight - log_weight.max())
    return float(np.average(distribution, weights=weights))


def load_design():
    data = pd.read_csv(ROOT / "anchors.csv").sort_values("drug").set_index("drug")
    if (
        len(data) != 4
        or not data.index.is_unique
        or not data.trial.is_unique
        or not np.isfinite(data[["effect", "se"]]).all().all()
        or (data.se <= 0).any()
    ):
        raise ValueError(
            "requires four independent programs with finite effects and positive standard errors"
        )
    return data


def sample_prior(model, n_conditions, seed, center, scale):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    sigma = noise.sigma
    if sigma != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("unexpected training jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        draws = (
            np.concatenate(
                [
                    model.sample(i, 512, seed=8003 + seed + i).ravel()
                    for i in range(n_conditions)
                ]
            )
            * scale
            + center
        )
    finally:
        noise.sigma = sigma
    if not np.isfinite(draws).all():
        raise ValueError("nonfinite prior draws")
    return draws


def run(drug, arm, seed, replay):
    if version("particlegan") != FORMULATION["release"]:
        raise ValueError("ParticleGAN release mismatch")
    torch.set_num_threads(1)
    data = load_design()
    anchor = data.loc[drug]
    others = data.drop(drug)
    raw = others.effect.to_numpy()
    center, scale = raw.mean(), raw.std()
    if scale == 0:
        raise ValueError("zero variation among the other anchors")
    params = FORMULATION["variants"][arm].copy()
    lr = params.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **params)
    folder = ROOT / "fits" / drug.lower()
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{arm}-{seed}"
    meta = dict(
        drug=drug,
        training_programs=list(others.index),
        training_trials=others.trial.tolist(),
        recipe=FORMULATION["recipe"],
        variant=arm,
        seed=seed,
        release=version("particlegan"),
        torch=str(torch.__version__),
        numpy=np.__version__,
        epsilon=settings.rhbi_eps,
        rho=settings.rhbi_rho,
        center=center,
        scale=scale,
        anchor=float(anchor.effect),
        anchor_se=float(anchor.se),
        anchor_file_sha256=hashlib.sha256(
            (ROOT / "anchors.csv").read_bytes()
        ).hexdigest(),
    )
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(raw),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        meta["initial_rates"] = rates(model)
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        if replay:
            state = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            prior = json.loads(stem.with_suffix(".json").read_text())
            for key in meta:
                if meta[key] != prior[key]:
                    raise ValueError(f"metadata mismatch: {key}")
            for key, mod in modules.items():
                mod.load_state_dict(state[key])
        else:

            def record(step):
                if step in (300, 1000, FORMULATION["updates"]):
                    samples = sample_prior(
                        model, len(raw), seed, center, scale
                    ).reshape(len(raw), 512)
                    meta.setdefault("development_mae", {})[step] = np.abs(
                        np.median(samples, axis=1) - raw
                    ).mean()

            model.fit(
                ((raw - center) / scale).reshape(-1, 1),
                np.arange(len(raw)),
                FORMULATION["updates"],
                min_condition_rows=1,
                after_step=record,
            )
            meta["updates"] = model.trainer.completed_steps
            if meta["updates"] != FORMULATION["updates"]:
                raise ValueError("incomplete training")
            meta["final_rates"] = rates(model)
        draws = sample_prior(model, len(raw), seed, center, scale)
        meta["forecast"] = update(draws, anchor.effect, anchor.se)
        if replay:
            if meta["forecast"] != prior["forecast"]:
                raise ValueError("checkpoint prediction changed")
            return draws
        else:
            torch.save(
                {key: mod.state_dict() for key, mod in modules.items()},
                stem.with_suffix(".pt"),
            )
            stem.with_suffix(".json").write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n"
            )


def combine():
    data = load_design()
    rows = []
    for drug, anchor in data.iterrows():
        prior = data.drop(drug).effect.to_numpy()
        variance = prior.var(ddof=1)
        likelihood_fraction = variance / (variance + anchor.se**2)
        row = dict(
            drug=drug,
            anchor=anchor.effect,
            no_effect=0.0,
            gaussian=likelihood_fraction * anchor.effect
            + (1 - likelihood_fraction) * prior.mean(),
            empirical=update(prior, anchor.effect, anchor.se),
        )
        for arm in FORMULATION["variants"]:
            estimates = [
                json.loads(
                    (ROOT / "fits" / drug.lower() / f"{arm}-{seed}.json").read_text()
                )["forecast"]
                for seed in FORMULATION["seeds"]
            ]
            row[arm] = float(np.mean(estimates))
        rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT / "forecasts.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "replay", "combine"))
    parser.add_argument("drug", nargs="?", choices=load_design().index.tolist())
    parser.add_argument("arm", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", nargs="?", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if args.action == "combine":
        combine()
    elif None in (args.drug, args.arm, args.seed):
        parser.error("fit and replay require drug, arm and seed")
    else:
        run(args.drug, args.arm, args.seed, args.action == "replay")
