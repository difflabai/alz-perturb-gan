"""Predict the functional readout from a held-out compound's proxy measurement."""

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


def pooled_forecast(model, classes, seed, queries):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    original = noise.sigma
    if original != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("training jitter differs from ALZ reference")
    noise.sigma = FORMULATION["draw_jitter"]
    try:
        whole, extra = divmod(512, len(classes))
        values = np.vstack(
            [
                model.sample(i, whole + (i < extra), seed=8003 + seed + i)
                for i in range(len(classes))
            ]
        )
    finally:
        noise.sigma = original
    if values.shape != (512, 2) or not np.isfinite(values).all():
        raise ValueError("invalid generated panel")
    return np.array(
        [
            np.median(values[np.argsort(abs(values[:, 0] - q), kind="stable")[:64], 1])
            for q in queries
        ]
    )


def fit(arm, seed, replay, *, study_dir=ROOT):
    if version("particlegan") != FORMULATION["release"]:
        raise ValueError("install the ParticleGAN release pinned by the ALZ reference")
    torch.set_num_threads(1)
    train = pd.read_csv(study_dir / "development.csv")
    inputs = pd.read_csv(study_dir / "reserved_inputs.csv")
    if set(inputs.columns) != {"compound", "point", "proxy"} or set(
        inputs.compound
    ) & set(train.compound):
        raise ValueError("reserved identity overlap or unexpected reserved data")
    classes = sorted(train.compound.unique())
    label = np.array([classes.index(name) for name in train.compound])
    weights = 1.0 / np.bincount(label)[label]
    raw = train[["proxy", "target"]].to_numpy()
    center = np.average(raw, axis=0, weights=weights)
    scale = np.sqrt(np.average((raw - center) ** 2, axis=0, weights=weights))
    z = (raw - center) / scale
    queries = (inputs.proxy.to_numpy() - center[0]) / scale[0]
    params = FORMULATION["variants"][arm].copy()
    lr = params.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **params)
    meta = dict(
        variant=arm,
        seed=seed,
        release=version("particlegan"),
        torch=str(torch.__version__),
        numpy=np.__version__,
        classes=classes,
        center=center.tolist(),
        scale=scale.tolist(),
        sha256={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                study_dir / "development.csv",
                study_dir / "reserved_inputs.csv",
                ROOT.parent / "patient_outcomes" / "formulation.json",
            )
        },
    )
    destination = study_dir / "fits"
    destination.mkdir(exist_ok=True)
    stem = destination / f"{arm}-{seed}"
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            2,
            len(classes),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        meta["initial_rates"] = rates(model)
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        if replay:
            saved = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            prior = json.loads(stem.with_suffix(".json").read_text())
            for name, module in modules.items():
                module.load_state_dict(saved[name])
            for key in meta:
                if meta[key] != prior[key]:
                    raise ValueError(f"checkpoint metadata mismatch for {key}")
        else:

            def record(step):
                if step in (300, 1000, FORMULATION["updates"]):
                    pred = pooled_forecast(model, classes, seed, z[:, 0])
                    meta.setdefault("development_mae", {})[step] = float(
                        np.average(np.abs(pred - z[:, 1]) * scale[1], weights=weights)
                    )

            model.fit(
                z,
                label,
                FORMULATION["updates"],
                min_condition_rows=1,
                after_step=record,
            )
            meta["updates"] = model.trainer.completed_steps
            if meta["updates"] != FORMULATION["updates"]:
                raise ValueError("incomplete training")
            meta["final_rates"] = rates(model)
            torch.save(
                {key: mod.state_dict() for key, mod in modules.items()},
                stem.with_suffix(".pt"),
            )
        pred = pooled_forecast(model, classes, seed, queries) * scale[1] + center[1]
        meta["predictions"] = dict(zip(inputs.point, pred.tolist(), strict=True))
        if replay:
            if meta["predictions"] != prior["predictions"]:
                raise ValueError("predictions changed in checkpoint replay")
        else:
            stem.with_suffix(".json").write_text(
                json.dumps(meta, indent=2, allow_nan=False) + "\n"
            )


def combine():
    train = pd.read_csv(ROOT / "development.csv")
    out = pd.read_csv(ROOT / "reserved_inputs.csv")
    weight = 1 / train.groupby("compound").compound.transform("size")
    mean = np.average(train.proxy, weights=weight)
    std = np.sqrt(np.average((train.proxy - mean) ** 2, weights=weight))
    x = (train.proxy - mean) / std
    intercept = np.average(train.target, weights=weight)
    slope = sum(weight * x * (train.target - intercept)) / (1 + sum(weight * x * x))
    out["identity"] = out.proxy
    out["median"] = train.groupby("compound").target.median().median()
    out["ridge"] = intercept + slope * (out.proxy - mean) / std
    for arm in FORMULATION["variants"]:
        predictions = []
        for seed in FORMULATION["seeds"]:
            meta = json.loads((ROOT / "fits" / f"{arm}-{seed}.json").read_text())
            if set(meta["predictions"]) != set(out.point):
                raise ValueError("forecast keys differ from reserved inputs")
            predictions.append(out.point.map(meta["predictions"]).to_numpy())
        out[arm] = np.mean(predictions, axis=0)
    out.to_csv(ROOT / "forecasts.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "replay", "combine"])
    parser.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    parser.add_argument("seed", type=int, nargs="?", choices=FORMULATION["seeds"])
    args = parser.parse_args()
    if args.action == "combine":
        combine()
    else:
        if args.variant is None or args.seed is None:
            parser.error("fit and replay require variant and seed")
        fit(args.variant, args.seed, args.action == "replay")
