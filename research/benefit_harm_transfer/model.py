"""Learn the joint distribution of two independent trial effects for the same drug."""

import argparse
import hashlib
import json
import math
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
    FORMULATION,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    rates,
    seeded_cpu_rng,
)

sys.path[:] = original_path


def balanced_pairs(df=None):
    if df is None:
        df = pd.read_csv(ROOT / "history.csv")
    sizes = df.groupby("drug").size()
    repeats = math.lcm(*(int(n) for n in sizes)) // df.drug.map(sizes).to_numpy()
    return np.repeat(df[["x", "y"]].to_numpy(), repeats, axis=0)


def smooth(pairs, query, bandwidth):
    logw = -0.5 * ((pairs[:, 0] - query) / bandwidth) ** 2
    w = np.exp(logw - logw.max())
    return float(w @ pairs[:, 1] / w.sum())


def run(variant, seed, replay):
    if version("particlegan") != FORMULATION["release"]:
        raise ValueError("Install the ParticleGAN release in the shared formulation")
    torch.set_num_threads(1)
    pairs = balanced_pairs()
    center, scale = pairs.mean(axis=0), pairs.std(axis=0)
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError("Historical effects have insufficient variation")
    inputs = (pairs - center) / scale
    config = FORMULATION["variants"][variant].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **config)
    stem = ROOT / "fits" / f"{variant}-{seed}"
    with seeded_cpu_rng(seed):
        net = ConditionalPGAN(
            2,
            1,
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        modules = {"generator": net.G, "critic": net.D, "prior": net.prior}

        def draws():
            (noise,) = [
                m for m in net.prior.modules() if isinstance(m, NormalNoiseManipulator)
            ]
            sigma = noise.sigma
            if sigma != FORMULATION["variants"][variant]["prior_sigma"]:
                raise ValueError("Unexpected training jitter")
            noise.sigma = FORMULATION["draw_jitter"]
            try:
                raw = net.sample(0, 4096, seed=8003 + seed)
            finally:
                noise.sigma = sigma
            out = raw * scale + center
            if not np.isfinite(out).all():
                raise ValueError("Nonfinite sampled pairs")
            return out

        meta = dict(
            history_sha256=hashlib.sha256(
                (ROOT / "history.csv").read_bytes()
            ).hexdigest(),
            formulation_sha256=hashlib.sha256(
                (ROOT.parent / "patient_outcomes/formulation.json").read_bytes()
            ).hexdigest(),
            recipe=FORMULATION["recipe"],
            release=version("particlegan"),
            torch=str(torch.__version__),
            numpy=np.__version__,
            seed=seed,
            variant=variant,
            updates=FORMULATION["updates"],
            initial_rates=rates(net),
        )
        if replay:
            record = json.loads(stem.with_suffix(".json").read_text())
            if record["training"] != meta:
                raise ValueError("Checkpoint and history differ")
            state = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            for name, module in modules.items():
                module.load_state_dict(state[name])
        else:
            curve = {}

            def evaluate(step):
                if step in (300, 1000, FORMULATION["updates"]):
                    sampled = (draws() - center) / scale
                    curve[step] = float(
                        np.mean(
                            np.abs(
                                np.quantile(sampled, [0.1, 0.5, 0.9], axis=0)
                                - np.quantile(inputs, [0.1, 0.5, 0.9], axis=0)
                            )
                        )
                    )

            net.fit(
                inputs,
                np.zeros(len(inputs), dtype=int),
                FORMULATION["updates"],
                min_condition_rows=2,
                after_step=evaluate,
            )
            if net.trainer.completed_steps != FORMULATION["updates"]:
                raise ValueError("Incomplete fit")
        sample = draws()
        digest = hashlib.sha256(sample.astype("<f8").tobytes()).hexdigest()
        if replay:
            if digest != record["draws_sha256"]:
                raise ValueError("Replayed draws differ")
        else:
            stem.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {k: m.state_dict() for k, m in modules.items()}, stem.with_suffix(".pt")
            )
            stem.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        training=meta,
                        training_quantile_error=curve,
                        draws_sha256=digest,
                    ),
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "replay"])
    parser.add_argument("variant", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, choices=FORMULATION["seeds"])
    args = parser.parse_args()
    run(args.variant, args.seed, args.mode == "replay")
