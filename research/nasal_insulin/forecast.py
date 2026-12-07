"""Predict the reserved combination mean from the external trial and three local arms."""

import argparse
import hashlib
import json
import math
import sys
from importlib.metadata import version

import numpy as np
from source import ROOT, save

ARMS = ("placebo", "insulin", "empa")


def features(values, se, sign):
    placebo, a, b = values[:3]
    a, b = sign * (a - placebo), sign * (b - placebo)
    scale = max(abs(a) + abs(b), se)
    if scale <= 0:
        raise ValueError("Missing contrast scale")
    return a, b, scale, int(a > 0 and b > 0)


def design(rows):
    x, y, labels = [], [], []
    for row in rows:
        vals = row["means"]
        sign = row["sign"]
        a, b, s, g = features(vals, row["placebo_se"], sign)
        y.append((sign * (vals[3] - vals[0]) - a - b) / s)
        x.append([1, (a + b) / s, abs(a - b) / s])
        labels.append(g)
    return np.array(x), np.array(y), np.array(labels)


def train(variant, seed, write):
    import torch

    sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
    from train import (
        ALZ_SPEC_SHA256,
        SPEC_FILE,
        ConditionalPGAN,
        NormalNoiseManipulator,
        TrainingSettings,
        check_pypi,
        seeded_cpu_rng,
    )

    spec = json.loads(SPEC_FILE.read_text())
    assert (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
        and version("particlegan") == spec["release"]
    )
    check_pypi(spec)
    source = ROOT / "development.json"
    _, y, group = design(json.loads(source.read_text()))
    assert min(np.bincount(group)) >= 2
    center, scale = y.mean(), y.std()
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    archive = {
        "source_hash": np.array(hashlib.sha256(source.read_bytes()).hexdigest()),
        "center": center,
        "scale": scale,
    }
    torch.set_num_threads(1)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            learning_rate=lr,
            recipe_name=spec["recipe"],
            settings=TrainingSettings(**spec["settings"], **config),
        )

        def capture(step):
            if step not in (750, 1500, spec["updates"]):
                return
            (noise,) = [
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            ]
            sigma = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                draws = np.stack(
                    [model.sample(i, 4096, seed=8003 + seed) for i in range(2)]
                )
            finally:
                noise.sigma = sigma
            assert np.isfinite(draws).all()
            archive[f"residual_{step}"] = center + scale * draws.mean(
                axis=(1, 2), dtype=np.float64
            )
            if step == spec["updates"]:
                archive["draws"] = draws

        model.fit(
            ((y - center) / scale)[:, None],
            group,
            spec["updates"],
            min_condition_rows=2,
            after_step=capture,
        )
        assert model.trainer.completed_steps == spec["updates"]
        for name, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for k, v in module.state_dict().items():
                archive[f"{name}.{k}"] = (
                    v.detach().cpu().numpy()
                    if torch.is_tensor(v)
                    else np.array(json.dumps(v, sort_keys=True))
                )
    path = ROOT / "weights" / f"{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **archive)
    else:
        with np.load(path, allow_pickle=False) as stored:
            assert set(stored.files) == set(archive) and all(
                np.array_equal(stored[k], v) for k, v in archive.items()
            )
    print(variant, seed, archive["residual_3000"], flush=True)


def simple(rows, vals, se, sign):
    x, y, group = design(rows)
    a, b, s, g = features(vals, se, sign)
    beta = np.linalg.solve(x.T @ x + np.diag([0, 1, 1]), x.T @ y)
    model = np.array([1, (a + b) / s, abs(a - b) / s]) @ beta
    return {
        "additive": a + b,
        "best_single": max(a, b),
        "placebo": 0.0,
        "mean_single": (a + b) / 2,
        "conditional_median": a + b + s * np.median(y[group == g]),
        "ridge": a + b + s * model,
    }


def freeze():
    source = ROOT / "development.json"
    rows = json.loads(source.read_text())
    available = json.loads((ROOT / "available.json").read_text())
    forecasts = {}
    for key, entry in available.items():
        arms = entry["arms"]
        vals = [arms[i]["mean"] for i in ARMS]
        se = arms["placebo"]["sd"] / math.sqrt(arms["placebo"]["n"])
        sign = entry["sign"]
        a, b, s, g = features(vals, se, sign)
        est = simple(rows, vals, se, sign)
        for variant in ("primary", "challenger"):
            for step in (750, 1500, 3000):
                predictions = []
                for seed in (22, 251):
                    with np.load(
                        ROOT / "weights" / f"{variant}-{seed}.npz", allow_pickle=False
                    ) as z:
                        assert (
                            str(z["source_hash"])
                            == hashlib.sha256(source.read_bytes()).hexdigest()
                        )
                        predictions.append(z[f"residual_{step}"][g])
                est[f"{variant}_{step}"] = a + b + s * np.mean(predictions)
        forecasts[key] = {name: vals[0] + sign * value for name, value in est.items()}
    return forecasts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("variant", choices=["primary", "challenger"])
    tr.add_argument("seed", type=int, choices=[22, 251])
    for sp in (tr, sub.add_parser("freeze")):
        sp.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.command == "train":
        train(args.variant, args.seed, args.write)
    else:
        save("forecasts.json", freeze(), args.write)
        print("Verified source-only combination forecasts")
