"""Verify the trial file and separate treatment labels from model-fitting inputs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / ".inputs"
sys.path.insert(0, str(ROOT.parent / "functional_transport"))
from prepare import fetch
from records import read_trial


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    sources = json.loads((ROOT.parent / "functional_transport/design.json").read_text())
    d = read_trial(fetch(sources[plan["source"]]))
    if d.index.has_duplicates or d.index.hasnans or d.arm.isna().any():
        raise ValueError("Missing participant identifier or trial assignment")
    if d.arm.value_counts().to_dict() != plan["available"]:
        raise ValueError("Arm sizes differ from the public file")
    d["key"] = [
        hashlib.sha256(f"trial-precision-v1/{i}".encode()).hexdigest() for i in d.index
    ]
    d = d.sort_values("key")
    d["fold"] = np.arange(len(d)) % 2
    INPUTS.mkdir(exist_ok=True)
    d[["key", "arm"]].to_csv(INPUTS / "labels.csv", index=False)
    d[["key", "fold", "baseline", "companion", "outcome"]].to_csv(
        INPUTS / "participants.csv", index=False, float_format="%.17g"
    )


if __name__ == "__main__":
    main()
