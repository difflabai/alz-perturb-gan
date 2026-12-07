"""Fit one archived ALZ setting to the two published source margins."""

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
sys.path.insert(0, str(ROOT.parent / "replication_priorities" / "risk_readout"))
from train import ALZ_SPEC_SHA256, SPEC_FILE, check_pypi, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("primary", "challenger"))
    parser.add_argument("seed", type=int, choices=(22, 251))
    parser.add_argument("--write", action="store_true")
    options = parser.parse_args()
    spec = json.loads(SPEC_FILE.read_text())
    if hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest() != ALZ_SPEC_SHA256:
        raise ValueError("Unexpected formulation")
    if version("particlegan") != spec["release"]:
        raise ValueError("Installed release differs from the ALZ model specification")
    check_pypi(spec)
    with (ROOT / "source.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if [row["arm"] for row in rows] != ["control", "intervention"]:
        raise ValueError("Expected one control and one intervention arm")
    totals = np.array([int(row["participants"]) for row in rows])
    events = np.array([int(row["events"]) for row in rows])
    if (totals < 2).any() or ((events < 0) | (events > totals)).any():
        raise ValueError("Invalid event counts")
    torch.set_num_threads(1)
    hard, _ = fit(spec, options.setting, options.seed, totals, events)
    hits = (hard * 4096).astype(int)
    if not np.array_equal(hits / 4096, hard):
        raise ValueError("Unexpected number of binary draws")
    result = {
        "setting": options.setting,
        "seed": options.seed,
        "source_sha256": hashlib.sha256((ROOT / "source.csv").read_bytes()).hexdigest(),
        "draws_per_arm": 4096,
        "control_hits": int(hits[0]),
        "intervention_hits": int(hits[1]),
    }
    path = ROOT / f"{options.setting}-{options.seed}.json"
    output = json.dumps(result, indent=2) + "\n"
    if options.write:
        path.write_text(output)
    elif path.read_text() != output:
        raise ValueError(f"Refit differs from {path.name}")
    print(path.name, result["control_hits"], result["intervention_hits"])


if __name__ == "__main__":
    main()
