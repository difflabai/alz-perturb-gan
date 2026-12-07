"""Serve the fixed fold assignments and keep held-out scores outside training."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def participants():
    with (ROOT / "paired.csv").open() as f:
        return [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)]


def training(fold):
    rows = [r for r in participants() if r["fold"] != fold]
    return (
        [r["row"] for r in rows],
        np.asarray([r["epi"] for r in rows]),
        np.asarray([r["drug"] - r["placebo"] for r in rows]),
    )


def record(name, data, write):
    path = ROOT / name
    if write:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    elif json.loads(path.read_text()) != data:
        raise ValueError(f"Replay differs at {name}")
