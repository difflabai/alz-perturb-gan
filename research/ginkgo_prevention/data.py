"""First recorded diagnosis in each annual interval, plus no record through interval five."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRIALS = ("gem", "guidage")
ARMS = ("placebo", "ginkgo")
LEVELS = np.linspace(-1, 1, 6)


def record(path, value, write):
    buf = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(buf)
    elif buf != path.read_text():
        raise ValueError(f"Stored result differs in {path.name}")


def source(trial):
    raw = (ROOT / "sources" / f"{trial}.json").read_bytes()
    data = json.loads(raw)
    if data["trial"] != trial or tuple(data["arms"]) != ARMS:
        raise ValueError("Unexpected trial or arm order")
    rows = []
    for arm in ARMS:
        group = data["arms"][arm]
        n = group["at_risk"][0]
        events = group["first_diagnoses"][:5]
        if len(events) != 5 or min(events) < 0 or sum(events) > n:
            raise ValueError("Invalid first diagnoses")
        rows.append([*events, n - sum(events)])
    return np.array(rows), hashlib.sha256(raw).hexdigest()
