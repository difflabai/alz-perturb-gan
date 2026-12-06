"""Fit the ALZ joint-distribution model on training patients and replay held-out forecasts."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from cohort import FEATURES, SHA256, training_outcome
from data import participants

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
BANDWIDTH = 0.6


def standardize(train, test):
    medians = np.nanmedian(train, axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("feature missing for the entire training fold")
    train = np.where(np.isnan(train), medians, train)
    test = np.where(np.isnan(test), medians, test)
    center, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    return (train - center) / scale, (test - center) / scale


def fold_data(data, fold, *, features=FEATURES, outcome_fn=training_outcome):
    train, test = data[data.fold != fold], data[data.fold == fold]
    y = outcome_fn(train)
    observed = np.isfinite(y)
    train, y = train.loc[observed], y[observed]
    x, xt = standardize(train[features].to_numpy(), test[features].to_numpy())
    return x, y, xt, train, test


def smooth(x, y, query):
    log_weights = -((query[:, None, :] - x[None, :, :]) ** 2).sum(axis=2) / (
        2 * BANDWIDTH**2
    )
    w = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    return (w @ y) / w.sum(axis=1)


def generated(model, seed, n):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    original = noise.sigma
    if original != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("training jitter differs from the ALZ formulation")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        return model.sample(0, n, seed=8003 + seed)
    finally:
        noise.sigma = original


def run(
    data,
    fold,
    variant,
    seed,
    replay,
    *,
    features=FEATURES,
    outcome_fn=training_outcome,
    study_root=ROOT,
    source_sha256=SHA256,
    observe_draws=None,
):
    if version("particlegan") != FORMULATION["release"]:
        raise ValueError("installed ParticleGAN differs from the pinned formulation")
    torch.set_num_threads(1)
    x, y, xt, train, _ = fold_data(data, fold, features=features, outcome_fn=outcome_fn)
    if y.std() <= 0:
        raise ValueError("constant training outcome")
    joint = np.column_stack((x, (y - y.mean()) / y.std()))
    params = FORMULATION["variants"][variant].copy()
    lr = params.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **params)
    folder = study_root / "fits" / f"fold-{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / f"{variant}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            joint.shape[1],
            1,
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        meta = dict(
            source_sha256=source_sha256,
            fold=fold,
            variant=variant,
            seed=seed,
            release=version("particlegan"),
            recipe=FORMULATION["recipe"],
            torch=str(torch.__version__),
            numpy=np.__version__,
            training_patients=len(y),
            rates=rates(model),
            training_ids_sha256=hashlib.sha256("".join(train.key).encode()).hexdigest(),
            training_joint_sha256=hashlib.sha256(
                joint.astype("<f8").tobytes()
            ).hexdigest(),
            epsilon=settings.rhbi_eps,
            rho=settings.rhbi_rho,
        )
        if replay:
            saved = json.loads(stem.with_suffix(".json").read_text())
            if any(saved.get(k) != v for k, v in meta.items()):
                raise ValueError("checkpoint and analysis inputs differ")
            weights = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            for key, module in modules.items():
                module.load_state_dict(weights[key])
        else:

            def measure(step):
                if step in (300, 1000, FORMULATION["updates"]):
                    draws = generated(model, seed, 512)
                    meta.setdefault("training_mean_distance", {})[step] = float(
                        np.linalg.norm(draws.mean(axis=0) - joint.mean(axis=0))
                    )

            model.fit(
                joint,
                np.zeros(len(y), dtype=int),
                FORMULATION["updates"],
                min_condition_rows=2,
                after_step=measure,
            )
            meta["updates"] = model.trainer.completed_steps
            if meta["updates"] != FORMULATION["updates"]:
                raise ValueError("incomplete fit")
            meta["final_rates"] = rates(model)
        draws = generated(model, seed, 4096)
        if observe_draws is not None:
            observe_draws(draws.copy())
        pred = smooth(draws[:, :-1], draws[:, -1], xt) * y.std() + y.mean()
        if not np.isfinite(pred).all():
            raise ValueError("non-finite held-out forecast")
        digest = hashlib.sha256(np.round(pred, 10).astype("<f8").tobytes()).hexdigest()
        if replay:
            if saved["forecast_sha256"] != digest:
                raise ValueError("held-out forecast differs from committed checkpoint")
        else:
            meta["forecast_sha256"] = digest
            torch.save(
                {k: m.state_dict() for k, m in modules.items()}, stem.with_suffix(".pt")
            )
            stem.with_suffix(".json").write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n"
            )
    return pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    run(participants(), args.fold, args.variant, args.seed, args.mode == "replay")
