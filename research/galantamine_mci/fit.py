"""Fit or verify the shared ALZ binary trainer on GAL-INT-11 only."""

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


def run(variant, seed, write):
    spec = json.loads(SPEC_FILE.read_text())
    assert hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() == ALZ_SPEC_SHA256
    assert version("particlegan") == spec["release"]
    check_pypi(spec)
    source = ROOT / "development.csv"
    archive = {
        "source_sha256": np.array(hashlib.sha256(source.read_bytes()).hexdigest())
    }
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["arm"] for row in rows] == ["galantamine", "placebo"]
    totals = np.array([int(row["analyzed"]) for row in rows])
    events = np.array([int(row["documented"]) for row in rows])
    assert np.all((events >= 0) & (events <= totals) & (totals >= 2))

    def capture(step, model):
        if step not in (750, 1500, spec["updates"]):
            return
        hard, soft = readouts(model, len(totals), seed, spec)
        archive[f"probability_{step}"] = hard
        archive[f"continuous_{step}"] = soft
        if step != spec["updates"]:
            return
        (noise,) = [
            m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
        ]
        original = noise.sigma
        noise.sigma = spec["draw_jitter"]
        try:
            archive["draws"] = np.stack(
                [model.sample(i, 4096, seed=8003 + seed) for i in range(len(totals))]
            )
        finally:
            noise.sigma = original
        np.testing.assert_array_equal(hard, (archive["draws"] > 0).mean(axis=(1, 2)))
        for part, module in (
            ("generator", model.G),
            ("critic", model.D),
            ("prior", model.prior),
        ):
            for key, value in module.state_dict().items():
                archive[f"{part}.{key}"] = (
                    value.detach().cpu().numpy().copy()
                    if torch.is_tensor(value)
                    else np.array(json.dumps(value, sort_keys=True))
                )

    torch.set_num_threads(1)
    hard, _ = fit(spec, variant, seed, totals, events, after_step=capture)
    np.testing.assert_array_equal(hard, archive["probability_3000"])
    path = ROOT / "weights" / f"{variant}-{seed}.npz"
    if write:
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, **archive)
    else:
        with np.load(path, allow_pickle=False) as saved:
            assert set(saved.files) == set(archive)
            for key, value in archive.items():
                np.testing.assert_array_equal(value, saved[key], err_msg=key)
    print(variant, seed, hard.tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=["primary", "challenger"])
    p.add_argument("seed", type=int, choices=[22, 251])
    p.add_argument("--write", action="store_true")
    run(**vars(p.parse_args()))
