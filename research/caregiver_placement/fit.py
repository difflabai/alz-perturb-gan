"""Run the published ALZ binary-outcome trainer on one caregiver study."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version

import numpy as np
import torch
from source import ARMS, ROOT, SOURCES, archive

sys.path.insert(0, str(ROOT.parent / "replication_priorities/risk_readout"))
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi, fit


def run(source, variant, seed):
    spec = json.loads(SPEC_FILE.read_text())
    if (
        hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256
        or version("particlegan") != spec["release"]
    ):
        raise ValueError("ParticleGAN release or ALZ formulation changed")
    check_pypi(spec)
    path = ROOT / "training" / f"{source}.json"
    data = json.loads(path.read_text())
    totals = np.array([data[a]["without_recorded_placement"] for a in ARMS])
    events = np.array([data[a]["died_before_placement"] for a in ARMS])
    if (totals < 2).any() or (events < 0).any() or (events > totals).any():
        raise ValueError("Invalid training histogram")
    hard, _ = fit(spec, variant, seed, totals, events)
    return {
        "source": source,
        "variant": variant,
        "seed": seed,
        "release": spec["release"],
        "formulation_sha256": ALZ_SPEC_SHA256,
        "training_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "draws_per_arm": 4096,
        "positive_draws": dict(
            zip(ARMS, (hard * 4096).astype(int).tolist(), strict=True)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("variant", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    archive(
        ROOT / "fits" / f"{args.source}-{args.variant}-{args.seed}.json",
        run(args.source, args.variant, args.seed),
        args.write,
    )
