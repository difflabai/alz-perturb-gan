"""Predict the three withheld concentrations from four measured curve anchors."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from prepare import ANCHORS, DOSES, MISSING, ROOT, write
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(ROOT.parent / "patient_outcomes"))
from fit import (
    FORMULATION,
    ConditionalPGAN,
    NormalNoiseManipulator,
    TrainingSettings,
    rates,
    seeded_cpu_rng,
)


def records(frame):
    inputs = []
    conditions = []
    for j, i in enumerate(MISSING):
        left, right = frame[f"r{i - 1}"].to_numpy(), frame[f"r{i + 1}"].to_numpy()
        inputs.append(np.column_stack((left, right)))
        conditions.extend([j] * len(left))
    return np.vstack(inputs), np.array(conditions)


def datasets():
    dev = pd.read_csv(ROOT / "development.csv")
    test = pd.read_csv(ROOT / "reserved_inputs.csv")
    if set(test.columns) != {"point", "scaffold", *[f"r{i}" for i in ANCHORS]}:
        raise ValueError("unexpected reserved input columns")
    if (
        not dev.point.is_unique
        or not test.point.is_unique
        or set(dev.scaffold) & set(test.scaffold)
        or set(dev.point) & set(test.point)
    ):
        raise ValueError("training and reserved chemical groups must be separate")
    return dev, test


def predict(model, queries, classes, seed):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    initial = noise.sigma
    if initial != FORMULATION["variants"]["primary"]["prior_sigma"]:
        raise ValueError("unexpected training prior jitter")
    noise.sigma = FORMULATION["draw_jitter"]
    out = np.empty(len(classes))
    try:
        for c in range(len(MISSING)):
            draws = model.sample(c, 512, seed=8003 + seed + c)
            if draws.shape != (512, 3) or not np.isfinite(draws).all():
                raise ValueError("invalid generated concentration triplets")
            selected = np.flatnonzero(classes == c)
            for row in selected:
                distance = np.square(draws[:, :2] - queries[row]).sum(axis=1)
                ix = np.argsort(distance, kind="stable")[:64]
                out[row] = np.median(draws[ix, 2])
    finally:
        noise.sigma = initial
    return out


def run(variant, seed, replay, external=None):
    train, test = datasets()
    x, labels = records(train)
    q, qc = records(test)
    y = np.concatenate([train[f"r{i}"] for i in MISSING])
    observed = np.column_stack((x, y))
    center = observed.mean(axis=0)
    scale = observed.std(axis=0)
    if (
        not np.isfinite(observed).all()
        or not np.isfinite(q).all()
        or (scale <= 0).any()
    ):
        raise ValueError("invalid finite-scale development or reserved data")
    z = (observed - center) / scale
    q = (q - center[:2]) / scale[:2]
    if version("particlegan") != FORMULATION["release"]:
        raise ValueError("install the pinned ALZ release")
    opts = FORMULATION["variants"][variant].copy()
    lr = opts.pop("lr")
    settings = TrainingSettings(**FORMULATION["settings"], **opts)
    files = [
        ROOT / "development.csv",
        ROOT / "reserved_inputs.csv",
        ROOT / "design.json",
        ROOT.parent / "patient_outcomes/formulation.json",
    ]
    receipt = {
        "seed": seed,
        "variant": variant,
        "release": version("particlegan"),
        "recipe": FORMULATION["recipe"],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "center": center.tolist(),
        "scale": scale.tolist(),
        "dose_conditions_uM": DOSES[MISSING].tolist(),
    }
    folder = ROOT / "fits"
    folder.mkdir(exist_ok=True)
    stem = folder / f"{variant}-{seed}"
    torch.set_num_threads(1)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            3,
            len(MISSING),
            seed,
            recipe_name=FORMULATION["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        receipt["initial_rates"] = rates(model)
        modules = {"generator": model.G, "critic": model.D, "prior": model.prior}
        if replay:
            saved = torch.load(
                stem.with_suffix(".pt"), map_location="cpu", weights_only=True
            )
            ref = json.loads(stem.with_suffix(".json").read_text())
            for k, v in receipt.items():
                if v != ref[k]:
                    raise ValueError(f"checkpoint metadata changed: {k}")
            for key, mod in modules.items():
                mod.load_state_dict(saved[key])
        else:

            def record(step):
                if step in [300, 1000, FORMULATION["updates"]]:
                    prediction = (
                        predict(model, z[:, :2], labels, seed) * scale[2] + center[2]
                    )
                    receipt.setdefault("development_mae", {})[step] = float(
                        np.abs(prediction - y).mean()
                    )

            model.fit(
                z,
                labels,
                FORMULATION["updates"],
                min_condition_rows=1,
                after_step=record,
            )
            receipt["updates"] = model.trainer.completed_steps
            if receipt["updates"] != FORMULATION["updates"]:
                raise ValueError("incomplete fit")
            receipt["final_rates"] = rates(model)
            tmp = stem.with_suffix(".part")
            torch.save({key: mod.state_dict() for key, mod in modules.items()}, tmp)
            tmp.replace(stem.with_suffix(".pt"))
        preds = predict(model, q, qc, seed) * scale[2] + center[2]
        receipt["predictions"] = preds.tolist()
        if replay:
            if ref["predictions"] != receipt["predictions"]:
                raise ValueError("weights do not reproduce stored predictions")
        else:
            stem.with_suffix(".json").write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n"
            )
        if external is not None:
            query, condition = records(external)
            standardized = (query - center[:2]) / scale[:2]
            return predict(model, standardized, condition, seed) * scale[2] + center[2]
    return preds


def forecast_table(external=None):
    train, test = datasets()
    if external is not None:
        if set(external.columns) != set(test.columns) or not external.point.is_unique:
            raise ValueError("Expected one four-anchor row per external parent")
        test = external
    cohorts = []
    log_dose = np.log(DOSES)
    pchip = PchipInterpolator(
        log_dose[ANCHORS], test[[f"r{i}" for i in ANCHORS]].to_numpy(), axis=1
    )(log_dose[MISSING])
    for j, i in enumerate(MISSING):
        fraction = (log_dose[i] - log_dose[i - 1]) / (log_dose[i + 1] - log_dose[i - 1])
        out = test[["point", "scaffold"]].copy()
        lower = test[f"r{i - 1}"]
        upper = test[f"r{i + 1}"]
        out["index"] = i
        out["dose_uM"] = DOSES[i]
        out["lower"] = lower
        out["upper"] = upper
        out["linear"] = lower + (upper - lower) * fraction
        out["pchip"] = pchip[:, j]
        out["median"] = train[f"r{i}"].median()
        columns = [f"r{i - 1}", f"r{i + 1}"]
        x = train[columns].to_numpy()
        center = x.mean(axis=0)
        scale = x.std(axis=0)
        z = (x - center) / scale
        y = train[f"r{i}"].to_numpy()
        beta = np.linalg.solve(z.T @ z + np.eye(2), z.T @ (y - y.mean()))
        out["ridge"] = y.mean() + (test[columns].to_numpy() - center) / scale @ beta
        cohorts.append(out)
    result = pd.concat(cohorts, ignore_index=True)
    for variant in FORMULATION["variants"]:
        result[variant] = np.mean(
            [run(variant, s, True, external) for s in FORMULATION["seeds"]], axis=0
        )
    return result


def freeze():
    write(forecast_table(), ROOT / "forecasts.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "freeze"])
    p.add_argument("variant", nargs="?", choices=FORMULATION["variants"])
    p.add_argument("seed", nargs="?", type=int, choices=FORMULATION["seeds"])
    a = p.parse_args()
    if a.action == "freeze":
        freeze()
    elif a.variant is not None and a.seed is not None:
        run(a.variant, a.seed, False)
    else:
        p.error("fit requires a variant and seed")
