"""Split complete measurements by scaffold, keeping hidden outcomes out of fit inputs."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def reserved(scaffold):
    key = hashlib.sha256(("repeat-panel-v1/" + scaffold).encode()).digest()[:8]
    return int.from_bytes(key, "big") % 5 in (0, 1)


def prepare():
    all_pairs = pd.read_csv(ROOT / "pairs.csv").sort_values("point")
    if (
        not all_pairs.point.is_unique
        or all_pairs.scaffold.isna().any()
        or not np.isfinite(all_pairs[["proxy", "target"]]).all().all()
    ):
        raise ValueError("Incomplete paired chemical measurements")
    test = all_pairs.scaffold.map(reserved)
    if not test.any() or test.all():
        raise ValueError("Split must contain both roles")
    development = all_pairs[~test].assign(compound="pooled development compounds")
    held = all_pairs[test].copy()
    held["compound"] = held.point
    for name, rows, cols in [
        ("development", development, ["compound", "point", "proxy", "target"]),
        ("reserved_inputs", held, ["compound", "point", "proxy"]),
        ("reserved_outcomes", held, ["point", "target"]),
        (
            "split",
            all_pairs.assign(reserved=test),
            ["point", "name", "scaffold", "reserved"],
        ),
    ]:
        rows[cols].to_csv(ROOT / (name + ".csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    prepare()
