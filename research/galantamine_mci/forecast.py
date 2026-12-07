"""Freeze group forecasts before opening the second sponsor synopsis."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def freeze():
    source = ROOT / "development.csv"
    with source.open() as stream:
        rows = list(csv.DictReader(stream))
    arms = [r["arm"] for r in rows]
    assert arms == ["galantamine", "placebo"]
    n = np.array([int(r["analyzed"]) for r in rows])
    y = np.array([int(r["documented"]) for r in rows])
    risks = {"empirical": y / n, "pooled": np.repeat(y.sum() / n.sum(), len(n))}
    for variant in ("primary", "challenger"):
        curves = []
        for seed in (22, 251):
            with np.load(ROOT / "weights" / f"{variant}-{seed}.npz") as data:
                assert (
                    data["source_sha256"]
                    == hashlib.sha256(source.read_bytes()).hexdigest()
                )
                curves.append(
                    [data[f"probability_{step}"] for step in (750, 1500, 3000)]
                )
        for step, pair in zip((750, 1500, 3000), np.mean(curves, axis=0), strict=True):
            risks[f"{variant}_{step}"] = pair
    return {
        "arms": arms,
        "documented_conversion": {k: v.tolist() for k, v in risks.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    data = json.dumps(freeze(), indent=2, allow_nan=False) + "\n"
    path = ROOT / "forecasts.json"
    if p.parse_args().write:
        path.write_text(data)
    else:
        assert path.read_text() == data
