"""Fit or replay continuous outcome margins in the comparator arm."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from records import development, participants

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


def probabilities(model, seed, center, scale):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    original = noise.sigma
    if original != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("Unexpected training jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        draws = [
            model.sample(i, 4096, seed=8003 + seed) * scale + center for i in range(2)
        ]
    finally:
        noise.sigma = original
    if not all(np.isfinite(v).all() for v in draws):
        raise ValueError("Nonfinite model output")
    return np.array([np.mean(v >= 0) for v in draws])


def run(data, variant, seed, replay):
    if version("particlegan") != FORMULATION["release"]:
        raise RuntimeError("Install the shared ParticleGAN release")
    torch.set_num_threads(1)
    source, y, groups, cut = development(data)
    center, scale = float(y.mean()), float(y.std())
    config = FORMULATION["variants"][variant].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **config)
    stem = ROOT / "fits" / f"{variant}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        meta = {
            "source_table_sha256": hashlib.sha256(source.to_csv().encode()).hexdigest(),
            "formulation_sha256": hashlib.sha256(
                (ROOT.parent / "patient_outcomes/formulation.json").read_bytes()
            ).hexdigest(),
            "variant": variant,
            "seed": seed,
            "release": version("particlegan"),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "initial_rates": rates(model),
            "cut": cut,
            "center": center,
            "scale": scale,
            "group_sizes": np.bincount(groups).tolist(),
            "updates": FORMULATION["updates"],
        }
        if replay:
            saved = json.loads(stem.with_suffix(".json").read_text())
            if saved["training"] != meta:
                raise ValueError("Saved weights and comparator inputs differ")
            state = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            for key, module in modules.items():
                module.load_state_dict(state[key])
        else:
            curve = {}
            observed = [np.mean(y[groups == i] >= 0) for i in range(2)]

            def measure(step):
                if step in (300, 1000, FORMULATION["updates"]):
                    pred = probabilities(model, seed, center, scale)
                    curve[step] = float(np.abs(pred - observed).mean())

            model.fit(
                ((y - center) / scale)[:, None],
                groups,
                FORMULATION["updates"],
                min_condition_rows=2,
                after_step=measure,
            )
            if model.trainer.completed_steps != FORMULATION["updates"]:
                raise ValueError("Incomplete training")
        pred = probabilities(model, seed, center, scale)
        if replay:
            if saved["response_probabilities"] != pred.tolist():
                raise ValueError("Replayed probabilities differ")
        else:
            stem.parent.mkdir(exist_ok=True)
            torch.save(
                {k: m.state_dict() for k, m in modules.items()}, stem.with_suffix(".pt")
            )
            stem.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "training": meta,
                        "learning_curve": curve,
                        "response_probabilities": pred.tolist(),
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
    return pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    run(participants(), args.variant, args.seed, args.mode == "replay")
