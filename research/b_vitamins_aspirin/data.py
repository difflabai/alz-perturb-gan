"""Two-year clinical ratings in the development trial."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CONDITIONS = ("placebo", "vitamins")
ENDPOINTS = ("worsened", "improved")


def counts(endpoint):
    raw = (ROOT / "hong_kong.json").read_bytes()
    study = json.loads(raw)
    values = np.asarray(study["counts"])
    totals = np.asarray(study["rated"])
    if (study["arms"] != list(CONDITIONS) or values.shape != (2, 3)
            or values.dtype.kind not in "iu" or np.any(values < 0)
            or not np.array_equal(values.sum(axis=1), totals)):
        raise ValueError("Invalid development table")
    return totals, values[:, study["categories"].index(endpoint)], hashlib.sha256(raw).hexdigest()


def record(path, data, write):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
    elif path.read_text() != content:
        raise ValueError(f"Replay differs at {path.name}")
