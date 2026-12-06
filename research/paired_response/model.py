"""Learn or replay two linked, documented outcomes conditional on randomized arm."""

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

ARMS = ("comparator", "active")


def joint_readout(net, seed, variant, n_arms):
    (noise,) = [
        layer
        for layer in net.prior.modules()
        if isinstance(layer, NormalNoiseManipulator)
    ]
    training_sigma = noise.sigma
    if training_sigma != FORMULATION["variants"][variant]["prior_sigma"]:
        raise ValueError("Unexpected prior jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        draws = np.stack([net.sample(i, 4096, seed=8003 + seed) for i in range(n_arms)])
    finally:
        noise.sigma = training_sigma
    if draws.shape != (n_arms, 4096, 2) or not np.isfinite(draws).all():
        raise ValueError("Invalid generated pair")
    classified = (draws > 0).all(axis=2)
    probabilities = classified.mean(axis=1)
    if n_arms == 1:
        # Order matches the binary training table: neither, second, first, both.
        labels = 2 * (draws[0, :, 0] > 0).astype(int) + (draws[0, :, 1] > 0)
        return probabilities, {
            "pattern_counts": np.bincount(labels, minlength=4).tolist()
        }
    return probabilities, {
        "draw_pairs": draws.shape[1],
        "joint_class_changed": int(np.count_nonzero(classified[0] != classified[1])),
        "max_absolute_component_change": float(np.abs(draws[0] - draws[1]).max()),
    }


def run(half, variant, seed, *, replay=False, arms=ARMS, source=None, directory=None):
    if version("particlegan") != FORMULATION["release"]:
        raise ValueError(
            "Install the ParticleGAN release specified by the ALZ formulation"
        )
    torch.set_num_threads(1)
    source = ROOT / f"development{half}.csv" if source is None else source
    rows = pd.read_csv(source)
    index = pd.MultiIndex.from_product(
        [arms, ["no", "yes"], ["no", "yes"]], names=["arm", "first", "second"]
    )
    counts = rows.set_index(index.names).people.reindex(index)
    if (
        len(rows) != len(index)
        or counts.isna().any()
        or counts.lt(0).any()
        or (counts % 1).any()
        or counts.groupby("arm").sum().lt(2).any()
    ):
        raise ValueError("Incomplete or invalid development counts")
    values = np.array([(a, b) for a in (-1.0, 1.0) for b in (-1.0, 1.0)] * len(arms))
    data = np.repeat(values, counts.to_numpy(dtype=int), axis=0)
    labels = np.repeat(np.repeat(np.arange(len(arms)), 4), counts.to_numpy(dtype=int))
    observed = np.array(
        [(data[labels == i] > 0).all(axis=1).mean() for i in range(len(arms))]
    )
    config = FORMULATION["variants"][variant].copy()
    lr = config.pop("lr")
    directory = ROOT / "fits" / f"half{half}" if directory is None else directory
    stem = directory / f"{variant}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            2,
            len(arms),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**FORMULATION["settings"], **config),
        )
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        context = {
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "formulation_sha256": hashlib.sha256(
                (ROOT.parent / "patient_outcomes/formulation.json").read_bytes()
            ).hexdigest(),
            "recipe": FORMULATION["recipe"],
            "release": version("particlegan"),
            "variant": variant,
            "seed": seed,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "initial_rates": rates(model),
        }

        def predict():
            return joint_readout(model, seed, variant, len(arms))

        if replay:
            receipt = json.loads(stem.with_suffix(".json").read_text())
            if (
                receipt["context"] != context
                or receipt["updates"] != FORMULATION["updates"]
                or receipt["final_rates"] != rates(model)
            ):
                raise ValueError("Checkpoint training record differs")
            state = torch.load(
                stem.with_suffix(".pt"), weights_only=True, map_location="cpu"
            )
            for name, module in modules.items():
                module.load_state_dict(state[name])
            forecast, diagnostic = predict()
            if forecast.tolist() != receipt["forecast"]:
                raise ValueError("Joint forecast changed")
            return forecast, diagnostic

        curve = {}

        def measure(step):
            if step in (300, 1000, FORMULATION["updates"]):
                curve[step] = float(np.abs(predict()[0] - observed).mean())

        model.fit(
            data,
            labels,
            FORMULATION["updates"],
            min_condition_rows=2,
            after_step=measure,
        )
        if model.trainer.completed_steps != FORMULATION["updates"]:
            raise ValueError("Incomplete training")
        forecast, _ = predict()
        stem.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {key: module.state_dict() for key, module in modules.items()},
            stem.with_suffix(".pt"),
        )
        receipt = {
            "context": context,
            "updates": model.trainer.completed_steps,
            "final_rates": rates(model),
            "learning_curve": curve,
            "forecast": forecast.tolist(),
        }
        stem.with_suffix(".json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        )
        return forecast


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("half", type=int, choices=[0, 1])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.half, args.variant, args.seed, replay=args.replay)
