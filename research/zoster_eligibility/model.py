"""Estimate age-adjusted cutoff risks in Wales before examining English cohort values."""

import argparse
import hashlib
import json
import sys

import numpy as np
from wales import ROOT


def lines(weeks, risk, bandwidth):
    use = np.abs(weeks) < bandwidth
    x, y = weeks[use], risk[use]
    group = (x > 0).astype(int)
    coefs = []
    for i in (0, 1):
        xx = x[group == i]
        coefs.append(
            np.polyfit(xx, y[group == i], 1, w=np.sqrt(1 - np.abs(xx) / bandwidth))
        )
    coef = np.asarray(coefs)
    return y - coef[group, 0] * x, group, coef


def inputs():
    raw = np.genfromtxt(ROOT / "wales.csv", delimiter=",", names=True)
    return lines(raw["weeks"], raw["risk_percent"], 134.4)


def train(variant, seed, write):
    from importlib.metadata import version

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
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    torch.set_num_threads(1)
    y, group, coef = inputs()
    center, scale = y.mean(), y.std()
    archive = {
        "source_sha256": np.array(
            hashlib.sha256((ROOT / "wales.csv").read_bytes()).hexdigest()
        ),
        "age_coefficients": coef,
        "center": center,
        "scale": scale,
    }
    cfg = dict(spec["variants"][variant])
    lr = cfg.pop("lr")
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            2,
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **cfg),
        )

        def capture(step):
            if step not in (750, 1500, spec["updates"]):
                return
            (noise,) = [
                m
                for m in model.prior.modules()
                if isinstance(m, NormalNoiseManipulator)
            ]
            previous = noise.sigma
            noise.sigma = spec["draw_jitter"]
            try:
                draws = np.stack(
                    [model.sample(i, 4096, seed=8003 + seed) for i in (0, 1)]
                )
            finally:
                noise.sigma = previous
            archive[f"risk_{step}"] = draws.mean(axis=(1, 2)) * scale + center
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
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == set(archive)
            for k, v in archive.items():
                np.testing.assert_array_equal(saved[k], v)
    print(variant, seed, archive["risk_3000"], flush=True)


def forecast():
    _, group, coef = inputs()
    risks = {
        "empirical": coef[:, 1],
        "zero": np.repeat(coef[0, 1], 2),
        "published_wales": [coef[0, 1], coef[0, 1] - 1.3],
    }
    for variant in ("primary", "challenger"):
        pair = []
        for seed in (22, 251):
            with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as data:
                pair.append([data[f"risk_{s}"] for s in (750, 1500, 3000)])
        for step, values in zip((750, 1500, 3000), np.mean(pair, axis=0), strict=True):
            risks[f"{variant}_{step}"] = values
    return {
        "bins_by_side": np.bincount(group).tolist(),
        "slopes_pp_per_week": coef[:, 0].tolist(),
        "methods": {
            name: {
                "cutoff_risks": list(vals),
                "shift_pp": vals[1] - vals[0],
                "risk_ratio": vals[1] / vals[0],
            }
            for name, vals in risks.items()
        },
    }


def save(name, out, write):
    path = ROOT / name
    txt = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if write:
        path.write_text(txt)
    else:
        assert path.read_text() == txt, name


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("variant", choices=["primary", "challenger"])
    tr.add_argument("seed", type=int, choices=[22, 251])
    for parser in (tr, sub.add_parser("freeze")):
        parser.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.action == "train":
        train(a.variant, a.seed, a.write)
    else:
        save("forecasts.json", forecast(), a.write)
