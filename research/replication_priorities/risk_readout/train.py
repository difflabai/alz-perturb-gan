"""Refit both ALZ settings on the source counts and verify their risk estimates."""

import argparse
import csv
import hashlib
import io
import json
import sys
from importlib.metadata import version
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from particlegan.priors import NormalNoiseManipulator

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from paper_watch.alztest.harness import (
    ConditionalPGAN,
    TrainingSettings,
    seeded_cpu_rng,
)

ROOT = Path(__file__).resolve().parent
SPEC_FILE = ROOT.parent / "inputs" / "formulation.json"
ALZ_SPEC_SHA256 = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"


def check_pypi(spec):
    """Compare the imported package with the current published PyPI wheel."""
    with urlopen("https://pypi.org/pypi/particlegan/json", timeout=20) as response:
        package = json.load(response)
    if package["info"]["version"] != spec["release"]:
        raise ValueError(f"PyPI now lists ParticleGAN {package['info']['version']}")
    wheel = next(
        (
            file
            for file in package["urls"]
            if file["packagetype"] == "bdist_wheel"
            and file["digests"]["sha256"] == spec["wheel_sha256"]
        ),
        None,
    )
    if wheel is None:
        raise ValueError("Reference wheel hash differs from the published release")
    with urlopen(wheel["url"], timeout=30) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != spec["wheel_sha256"]:
        raise ValueError("Downloaded ParticleGAN wheel differs from the ALZ reference")
    package_root = Path(find_spec("particlegan").origin).parent
    with ZipFile(BytesIO(payload)) as archive:
        published = {
            name
            for name in archive.namelist()
            if name.startswith("particlegan/") and name.endswith(".py")
        }
        local = {
            f"particlegan/{file.relative_to(package_root).as_posix()}"
            for file in package_root.rglob("*.py")
        }
        if not published or published != local:
            raise ValueError(
                "Installed ParticleGAN source inventory differs from the wheel"
            )
        for name in sorted(published):
            if (
                package_root / name.removeprefix("particlegan/")
            ).read_bytes() != archive.read(name):
                raise ValueError(
                    f"Installed ParticleGAN differs from the published wheel at {name}"
                )


def readouts(model, count, seed, spec):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    original = noise.sigma
    if original != spec["variants"]["primary"]["prior_sigma"]:
        raise ValueError("Unexpected training jitter")
    noise.sigma = spec["draw_jitter"]
    try:
        draws = np.asarray(
            [model.sample(i, 4096, seed=8003 + seed) for i in range(count)]
        )
    finally:
        noise.sigma = original
    if not np.isfinite(draws).all():
        raise ValueError("Nonfinite model output")
    return (draws > 0).mean(axis=(1, 2)), np.clip((draws + 1) / 2, 0, 1).mean(
        axis=(1, 2)
    )


def fit(spec, variant, seed, totals, events, *, after_step=None):
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**spec["settings"], **config)
    counts = np.column_stack((totals - events, events)).ravel()
    observations = np.repeat(np.tile([-1.0, 1.0], len(totals)), counts)[:, None]
    labels = np.repeat(np.arange(len(totals)), totals)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(totals),
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=settings,
        )
        model.fit(
            observations,
            labels,
            spec["updates"],
            min_condition_rows=2,
            after_step=(lambda step: after_step(step, model))
            if after_step is not None
            else None,
        )
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete fit")
        return readouts(model, len(totals), seed, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Replace the saved source predictions"
    )
    parser.add_argument(
        "--check-pypi", action="store_true", help="Verify the current wheel and exit"
    )
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256:
        raise ValueError(
            "The stored formulation differs from the reference ALZ formulation"
        )
    if version("particlegan") != spec["release"]:
        raise RuntimeError(f"Install ParticleGAN {spec['release']} before training")
    if args.check_pypi:
        check_pypi(spec)
        print(f"Verified ParticleGAN {spec['release']} against the latest PyPI wheel")
        return
    torch.set_num_threads(1)
    with (ROOT / "development.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    totals = np.asarray([int(r["total"]) for r in rows])
    events = np.asarray([int(r["events"]) for r in rows])
    keys = [(r["subgroup"], r["arm"]) for r in rows]
    if (
        len(set(keys)) != len(keys)
        or (totals < 2).any()
        or ((events < 0) | (events > totals)).any()
    ):
        raise ValueError("Invalid source groups or counts")
    with (ROOT / "reference.json").open() as stream:
        reference = json.load(stream)
    if (
        reference["source_sha256"]
        != hashlib.sha256((ROOT / "development.csv").read_bytes()).hexdigest()
    ):
        raise ValueError("Source counts differ from the training record")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["setting", "seed", "subgroup", "arm", "hard", "continuous"])
    for variant in spec["variants"]:
        for seed in spec["seeds"]:
            hard, soft = fit(spec, variant, seed, totals, events)
            if hard.tolist() != reference["forecasts"][f"{variant}-{seed}"]:
                raise ValueError(
                    f"Refit differs from archived forecast for {variant}, seed {seed}"
                )
            for (group, arm), h, s in zip(keys, hard, soft, strict=True):
                writer.writerow([variant, seed, group, arm, h, f"{s:.10f}"])
    output = ROOT / "draw_risks.csv"
    if args.write:
        output.write_text(buf.getvalue())
    elif output.read_text() != buf.getvalue():
        raise ValueError("Refitted risks differ from the saved results")
    print("Verified four source-only fits against the archived forecasts")


if __name__ == "__main__":
    main()
