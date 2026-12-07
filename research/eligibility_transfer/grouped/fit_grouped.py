"""Replay the binary trial model and fit distributions of 16-person event fractions."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from math import comb
from pathlib import Path

import numpy as np
import torch
from particlegan.priors import NormalNoiseManipulator

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
sys.path.insert(0, str(STUDY.parent / "replication_priorities" / "risk_readout"))
sys.path.insert(0, str(STUDY))
from evaluate import read_trial
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    TrainingSettings,
    check_pypi,
    fit,
    seeded_cpu_rng,
)

GROUP_SIZE = 16
DRAW_COUNT = 4096


def group_fractions(events, total):
    """Midpoint quantiles of the exact finite-population distribution."""
    if total < GROUP_SIZE or not 0 <= events <= total:
        raise ValueError("The source arm cannot supply groups of 16")
    support = np.arange(
        max(0, GROUP_SIZE - (total - events)), min(events, GROUP_SIZE) + 1
    )
    counts = [
        comb(events, int(j)) * comb(total - events, GROUP_SIZE - int(j))
        for j in support
    ]
    denominator = comb(total, GROUP_SIZE)
    if sum(counts) != denominator:
        raise ValueError("Incomplete hypergeometric support")
    cumulative = np.cumsum([w / denominator for w in counts])
    quantiles = (np.arange(DRAW_COUNT) + 0.5) / DRAW_COUNT
    fractions = support[np.searchsorted(cumulative, quantiles)] / GROUP_SIZE
    if abs(fractions.mean() - events / total) > 1 / DRAW_COUNT:
        raise ValueError("Grouped input loses the reported arm mean")
    return fractions


def measure(model, spec, seed):
    (noise,) = [
        m for m in model.prior.modules() if isinstance(m, NormalNoiseManipulator)
    ]
    original = noise.sigma
    if original != spec["variants"]["primary"]["prior_sigma"]:
        raise ValueError("Unexpected training jitter")
    noise.sigma = spec["draw_jitter"]
    try:
        raw = np.stack(
            [model.sample(i, DRAW_COUNT, seed=8003 + seed)[:, 0] for i in (0, 1)]
        )
    finally:
        noise.sigma = original
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite draws")
    events = raw > 0
    probabilities = (raw + 1) / 2
    clipped = np.clip(probabilities, 0, 1)
    return {
        "hard_hits": events.sum(axis=1).tolist(),
        "continuous_arm_means": clipped.mean(axis=1).tolist(),
        "outside_fraction": ((probabilities < 0) | (probabilities > 1))
        .mean(axis=1)
        .tolist(),
        "paired_raw_mean_absolute_change": float(
            np.abs(probabilities[1] - probabilities[0]).mean()
        ),
        "paired_raw_mean_signed_change": float(
            (probabilities[1] - probabilities[0]).mean()
        ),
        "paired_switched_class": int(np.count_nonzero(events[0] != events[1])),
    }


def grouped_fit(margins, spec, setting, seed):
    fractions = np.concatenate([group_fractions(events, n) for events, n in margins])
    labels = np.repeat([0, 1], DRAW_COUNT)
    config = spec["variants"][setting].copy()
    lr = config.pop("lr")
    settings = TrainingSettings(**spec["settings"], **config)
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1, 2, seed, recipe_name=spec["recipe"], learning_rate=lr, settings=settings
        )
        model.fit(
            (2 * fractions - 1)[:, None], labels, spec["updates"], min_condition_rows=2
        )
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete grouped fit")
        return measure(model, spec, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Unexpected formulation or release")
    check_pypi(spec)
    torch.set_num_threads(1)
    source = STUDY / "source.csv"
    margins = read_trial(source)
    events, totals = np.array(margins).T
    binary = {}

    def measure_binary(step, model):
        if step == spec["updates"]:
            binary.update(measure(model, spec, args.seed))

    hard, soft = fit(
        spec, args.setting, args.seed, totals, events, after_step=measure_binary
    )
    previous = json.loads((STUDY / f"{args.setting}-{args.seed}.json").read_text())
    hits = [previous["control_hits"], previous["intervention_hits"]]
    if not (
        binary["hard_hits"] == hits == (hard * DRAW_COUNT).tolist()
        and np.allclose(soft, binary["continuous_arm_means"], rtol=0, atol=1e-12)
    ):
        raise ValueError("Binary replay differs from the original")
    record = {
        "setting": args.setting,
        "seed": args.seed,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "formulation_sha256": ALZ_SPEC_SHA256,
        "group_size": GROUP_SIZE,
        "draw_count": DRAW_COUNT,
        "binary": binary,
        "grouped": grouped_fit(margins, spec, args.setting, args.seed),
    }
    path = ROOT / f"{args.setting}-{args.seed}.json"
    output = json.dumps(record, indent=2) + "\n"
    if args.write:
        path.write_text(output)
    elif path.read_text() != output:
        raise ValueError(f"Refit differs from {path.name}")
    print(path.name, record["grouped"]["continuous_arm_means"])


if __name__ == "__main__":
    main()
