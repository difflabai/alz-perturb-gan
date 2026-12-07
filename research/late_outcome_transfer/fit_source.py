"""Fit both outcome encodings from the earlier trial arms and archive threshold counts."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "replication_priorities" / "risk_readout"))
from train import (
    ALZ_SPEC_SHA256,
    SPEC_FILE,
    ConditionalPGAN,
    TrainingSettings,
    check_pypi,
    fit,
    readouts,
    seeded_cpu_rng,
)


def within_class_scores(events, total):
    """Assign one negative or positive midpoint per observed person, preserving events."""
    non_events = total - events
    if min(events, non_events) < 1:
        raise ValueError("Both outcome classes must be observed")
    negatives = -1 + (np.arange(non_events) + 0.5) / non_events
    positives = (np.arange(events) + 0.5) / events
    scores = np.concatenate((negatives, positives))
    if (scores > 0).sum() != events or len(scores) != total:
        raise ValueError("Encoding changes the trial margin")
    return scores


def spread_fit(spec, variant, seed, totals, events):
    scores = np.concatenate(
        [within_class_scores(e, n) for n, e in zip(totals, events, strict=True)]
    )
    arm = np.repeat(np.arange(len(totals)), totals)
    config = spec["variants"][variant].copy()
    lr = config.pop("lr")
    with seeded_cpu_rng(seed):
        model = ConditionalPGAN(
            1,
            len(totals),
            seed,
            recipe_name=spec["recipe"],
            learning_rate=lr,
            settings=TrainingSettings(**spec["settings"], **config),
        )
        model.fit(scores[:, None], arm, spec["updates"], min_condition_rows=2)
        if model.trainer.completed_steps != spec["updates"]:
            raise ValueError("Incomplete spread fit")
        return readouts(model, len(totals), seed, spec)


def run(encoding, variant, seed):
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("Unexpected wheel version or ALZ settings")
    check_pypi(spec)
    torch.set_num_threads(1)
    source = ROOT / "early.json"
    rows = json.loads(source.read_text())["arms"]
    names, events, totals = zip(*rows, strict=True)
    if len(set(names)) != len(names) or any(
        type(e) is not int or type(n) is not int or not 0 < e < n
        for e, n in zip(events, totals, strict=True)
    ):
        raise ValueError("Invalid source counts or arm labels")
    train = fit if encoding == "binary" else spread_fit
    hard, _ = train(spec, variant, seed, np.array(totals), np.array(events))
    counts = (hard * 4096).astype(int)
    if not np.array_equal(counts / 4096, hard):
        raise ValueError("Readout changed the number of model draws")
    return {
        "encoding": encoding,
        "variant": variant,
        "seed": seed,
        "release": spec["release"],
        "formulation_sha256": ALZ_SPEC_SHA256,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "draws": 4096,
        "hits": dict(zip(names, counts.tolist(), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoding", choices=("binary", "spread"))
    parser.add_argument("variant", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run(args.encoding, args.variant, args.seed)
    path = ROOT / "fits" / f"{args.encoding}-{args.variant}-{args.seed}.json"
    content = json.dumps(result, indent=2) + "\n"
    if args.write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Refit differs from {path.name}")
    print(path.name, result["hits"])
