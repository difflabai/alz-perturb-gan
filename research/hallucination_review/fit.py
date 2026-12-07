"""Fit symptom-conditioned relapse probabilities with optional whole-person holdout."""

import argparse
import csv
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    NormalNoiseManipulator,
    check_pypi,
    fit,
    readouts,
)


def run(fold, variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    if hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256:
        raise ValueError("ALZ reference formulation mismatch")
    if version("particlegan") != spec["release"]:
        raise ValueError("Installed release differs from ALZ")
    check_pypi(spec)
    with (ROOT / "development.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    totals = np.array([int(r["total"]) for r in rows])
    events = np.array([int(r["relapse"]) for r in rows])
    assert [(r["arm"], r["hallucinations"]) for r in rows] == [
        (arm, marker)
        for arm in ("continue", "withdraw")
        for marker in ("absent", "present")
    ]
    if fold != "full":
        group, outcome = divmod(int(fold), 2)
        totals[group] -= 1
        events[group] -= outcome
    assert ((events > 0) & (events < totals)).all()
    weights = {
        "source_sha256": np.array(
            hashlib.sha256((ROOT / "development.csv").read_bytes()).hexdigest()
        ),
    }

    def capture(step, model):
        if step not in (750, 1500, spec["updates"]):
            return
        weights[f"hard_{step}"], weights[f"soft_{step}"] = readouts(
            model, len(totals), seed, spec
        )
        if step != spec["updates"]:
            return
        for part, module in [
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ]:
            for key, value in module.state_dict().items():
                weights[f"{part}.{key}"] = (
                    value.detach().cpu().numpy().copy()
                    if torch.is_tensor(value)
                    else np.asarray(json.dumps(value, sort_keys=True))
                )
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        sigma = noise.sigma
        noise.sigma = spec["draw_jitter"]
        try:
            weights["draws"] = np.stack(
                [model.sample(i, 4096, seed=8003 + seed) for i in range(len(totals))]
            )
        finally:
            noise.sigma = sigma

    rates, _ = fit(
        spec,
        variant,
        seed,
        totals,
        events,
        after_step=capture,
    )
    assert np.array_equal(rates, (weights["draws"] > 0).mean(axis=(1, 2)))
    archive = ROOT / "weights" / f"{fold}-{variant}-{seed}.npz"
    if write:
        archive.parent.mkdir(exist_ok=True)
        np.savez_compressed(archive, **weights)
    else:
        with np.load(archive, allow_pickle=False) as saved:
            if set(weights) != set(saved.files) or any(
                not np.array_equal(v, saved[k]) for k, v in weights.items()
            ):
                raise ValueError(f"Refit differs at {archive.name}")
    print(variant, seed, rates.tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", choices=["full", *map(str, range(8))])
    p.add_argument("variant", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
